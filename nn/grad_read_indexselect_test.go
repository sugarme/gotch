package nn

import (
	"math"
	"runtime"
	"testing"

	"github.com/sugarme/gotch"
	"github.com/sugarme/gotch/ts"
)

// grad_read_indexselect_test.go — bisects the atg_grad SEGV (cnc 20260602aa /
// 20260612aa). A VarStore+Linear forward + backward + safe grad-read does NOT
// crash (cnc gradnorm_test). A GraphAttention forward (which adds index_select +
// scatter_add — the sparse gather/aggregate) crashes in atg_grad on the first
// grad read. This test isolates the difference: Linear + index_select +
// scatter_add + the SAME safe grad-read (KeepAlive, on-device sum-of-squares,
// one scalar pull). If it crashes here, the index_select/scatter_add backward +
// grad-read is the gotch trigger; if it stays clean, the crash is elsewhere in
// the GraphAttention path (e.g. the cnc test's own tensor lifetime).

// safeGradNormSq accumulates Σgrad² on-device, KeepAlive-ing every grad handle
// (never MustDrop a grad view), with one scalar CPU pull. The proven-safe reader
// (cnc gradnorm.go::gradGlobalNormSqTensor).
func safeGradNormSq(t *testing.T, vs *VarStore) (finite bool, normSq float64) {
	t.Helper()
	var accum *ts.Tensor
	for _, v := range vs.Variables() {
		grad := v.MustGrad(false)
		if !grad.MustDefined() {
			runtime.KeepAlive(grad)
			continue
		}
		g2 := grad.MustMul(grad, false)
		s := g2.MustSum(gotch.Float, true)
		if accum == nil {
			accum = s
		} else {
			next := accum.MustAdd(s, true)
			s.MustDrop()
			accum = next
		}
		runtime.KeepAlive(grad)
	}
	if accum == nil {
		return true, 0
	}
	cpu := accum.MustTo(gotch.CPU, true)
	v := cpu.Float64Values()[0]
	cpu.MustDrop()
	return !math.IsNaN(v) && !math.IsInf(v, 0), v
}

func TestGradRead_AfterIndexSelectScatterAdd(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	ts.MustGradSetEnabled(true)
	dev := gotch.CPU

	vs := NewVarStore(dev)
	lin := NewLinear(vs.Root(), 4, 4, DefaultLinearConfig())

	// NO optimizer / ZeroGrad — backward CREATES .grad rather than accumulating
	// into a pre-zeroed buffer. This mirrors the crashing cnc GraphAttention
	// test; if the SEGV reproduces here, reading a backward-created .grad (no
	// prior ZeroGrad) is the atg_grad trigger.

	// x: [T, 4]
	const T int64 = 6
	xData := []float32{0.5, -0.3, 0.8, 0.1, -0.6, 0.2, 0.9, -0.4, 0.3, 0.7, -0.1, 0.5, 0.2, -0.8, 0.6, 0.0, 0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.9, -0.6}
	x := ts.MustOfSlice(xData).MustView([]int64{T, 4}, true)
	defer x.MustDrop()

	h := lin.Forward(x) // [T, 4] — autograd-connected to lin.Ws/Bs

	// index_select: gather rows by a src index (the GraphAttention edge gather).
	idxData := []int64{0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5} // E=12 edges
	srcIdx := ts.MustOfSlice(idxData).MustView([]int64{int64(len(idxData))}, true)
	defer srcIdx.MustDrop()
	gathered := h.MustIndexSelect(0, srcIdx, false) // [E, 4]
	h.MustDrop()

	// scatter_add: aggregate gathered rows back into [T, 4] by a dst index.
	dstData := []int64{0, 1, 2, 3, 4, 5, 1, 3, 5, 0, 2, 4}
	dst := ts.MustOfSlice(dstData).MustView([]int64{int64(len(dstData)), 1}, true).
		MustExpand([]int64{int64(len(dstData)), 4}, true, false)
	out := ts.MustZeros([]int64{T, 4}, gotch.Float, dev)
	out.MustScatterAdd_(0, dst, gathered)
	dst.MustDrop()
	gathered.MustDrop()

	loss := out.MustMul(out, false).MustSum(gotch.Float, true)
	out.MustDrop()
	loss.MustBackward()
	loss.MustDrop()

	// The grad read that crashed in the GraphAttention path.
	finite, normSq := safeGradNormSq(t, vs)
	if !finite {
		t.Fatalf("non-finite grad norm^2 = %g", normSq)
	}
	if normSq <= 0 {
		t.Fatalf("grad norm^2 = %g, want > 0 (no gradient flowed through index_select/scatter_add?)", normSq)
	}
	t.Logf("index_select+scatter_add grad read OK: normSq=%.6g (no SEGV)", normSq)
}
