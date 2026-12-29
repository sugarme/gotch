package ts

import (
	"math"
	"os"
	"runtime"
	"strconv"
	"testing"

	"github.com/sugarme/gotch"
)

// grad_mps_scale_test.go — per-op backward-correctness census on MPS at
// production scale (cnc 20260706ac investigation). A fixed-weight-state model
// probe showed the encoder backward on MPS producing wrong-but-finite
// gradients (100x-8000x vs CPU truth) at large T, dependent on allocator
// state (correct/corrupt flips with pool layout; empty_cache between
// iterations flips it back). That test implicates the op set used by the
// sparse graph attention; THIS test isolates each op family in pure ts ops so
// the culprit(s) are pinned by measurement, not narrative. The corruption may
// live in MORE THAN ONE op (statistically compounding at scale), so every
// probe runs to completion and reports a rate — no stop-at-first-hit.
//
// Each probe builds the same values every iteration (reseeded ManualSeed), so
// every iteration is the same computation: grad-norm deviations across
// iterations or vs the CPU reference = backward wrongness. Rates, not
// pass/fail: the test SKIPs unless GRADSCALE=on (diagnostic, not CI).
//
//	GRADSCALE=on GRADSCALE_T=250000 GRADSCALE_N=8 make test-ts-specific TEST=TestGradScaleCensus_MPS
func TestGradScaleCensus_MPS(t *testing.T) {
	if os.Getenv("GRADSCALE") != "on" {
		t.Skip("diagnostic census — set GRADSCALE=on to run")
	}
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	MustGradSetEnabled(true)

	T := envInt64("GRADSCALE_T", 250_000)
	E := envInt64("GRADSCALE_E", 3*T)
	N := int(envInt64("GRADSCALE_N", 8))
	const D = 64
	const H = 4

	probes := []struct {
		name string
		run  func(dev gotch.Device, T, E int64) float64 // returns grad normSq of the leaf weight
	}{
		{"control_matmul_relu", func(dev gotch.Device, T, E int64) float64 { return probeControl(dev, T, D) }},
		{"index_select_bwd", func(dev gotch.Device, T, E int64) float64 { return probeIndexSelect(dev, T, E, D) }},
		{"scatter_add_bwd", func(dev gotch.Device, T, E int64) float64 { return probeScatterAdd(dev, T, E, D) }},
		{"index_reduce_amax", func(dev gotch.Device, T, E int64) float64 { return probeIndexReduce(dev, T, E, D) }},
		{"attention_composite", func(dev gotch.Device, T, E int64) float64 { return probeAttention(dev, T, E, D, H) }},
	}

	for _, p := range probes {
		// CPU reference twice — must agree with itself (harness validity).
		ref1 := p.run(gotch.CPU, T, E)
		ref2 := p.run(gotch.CPU, T, E)
		if relDiff(ref1, ref2) > 1e-4 {
			t.Errorf("%s: CPU reference unstable: %g vs %g — harness invalid for this probe", p.name, ref1, ref2)
			continue
		}
		bad := 0
		worst := 0.0
		for i := 0; i < N; i++ {
			g := p.run(gotch.MPSIfAvailable(), T, E)
			rd := relDiff(g, ref1)
			if rd > worst {
				worst = rd
			}
			if rd > 0.01 || math.IsNaN(g) || math.IsInf(g, 0) {
				bad++
				t.Logf("%s: iter %d MPS gradNormSq=%g vs CPU ref=%g (relErr %.3g)", p.name, i, g, ref1, rd)
			}
		}
		t.Logf("CENSUS %s: %d/%d MPS iterations deviate >1%% from CPU ref=%g (worst relErr %.3g)", p.name, bad, N, ref1, worst)
	}
}

func relDiff(a, b float64) float64 {
	if b == 0 {
		if a == 0 {
			return 0
		}
		return math.Inf(1)
	}
	return math.Abs(a-b) / math.Abs(b)
}

func envInt64(name string, def int64) int64 {
	if v := os.Getenv(name); v != "" {
		if p, err := strconv.ParseInt(v, 10, 64); err == nil && p > 0 {
			return p
		}
	}
	return def
}

// lcgIndices builds a deterministic pseudo-random index slice in [0, T) —
// scattered like real mesh adjacency, identical per (seed, e, T) (no
// Math.random / device RNG involvement). Named-var + drop-after transfer idiom.
func lcgIndices(seed uint64, e, T int64, dev gotch.Device) *Tensor {
	idx := make([]int64, e)
	state := seed
	for i := range idx {
		state = state*6364136223846793005 + 1442695040888963407
		idx[i] = int64(state % uint64(T))
	}
	cpu := MustOfSlice(idx)
	dev64 := cpu.MustToDevice(dev, gotch.Int64, false, false, false)
	cpu.MustDrop()
	return dev64
}

// leafWeight returns a [D, D] requires-grad leaf with values fixed by the seed
// (identical every call), plus the [T, D] constant input.
func leafWeight(dev gotch.Device, T, D int64) (w, x *Tensor) {
	ManualSeed(42)
	wCPU := MustRandn([]int64{D, D}, gotch.Float, gotch.CPU)
	w = wCPU.MustToDevice(dev, gotch.Float, false, false, false).MustSetRequiresGrad(true, true)
	wCPU.MustDrop()
	xCPU := MustRandn([]int64{T, D}, gotch.Float, gotch.CPU)
	x = xCPU.MustToDevice(dev, gotch.Float, false, false, false)
	xCPU.MustDrop()
	return w, x
}

// gradNormSq pulls the leaf's gradient sum-of-squares (one CPU sync), then
// releases the leaf + input.
func gradNormSq(w, x *Tensor) float64 {
	g := w.MustGrad(false)
	sq := g.MustMul(g, false)
	s := sq.MustSum(gotch.Float, true)
	cpu := s.MustTo(gotch.CPU, true)
	v := cpu.Float64Values()[0]
	cpu.MustDrop()
	runtime.KeepAlive(g)
	w.MustDrop()
	x.MustDrop()
	return v
}

func probeControl(dev gotch.Device, T, D int64) float64 {
	w, x := leafWeight(dev, T, D)
	h := x.MustMatmul(w, false)
	hr := h.MustRelu(true)
	loss := hr.MustMul(hr, false).MustSum(gotch.Float, true)
	hr.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	return gradNormSq(w, x)
}

func probeIndexSelect(dev gotch.Device, T, E, D int64) float64 {
	w, x := leafWeight(dev, T, D)
	idx := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	h := x.MustMatmul(w, false) // [T, D]
	g := h.MustIndexSelect(0, idx, true) // [E, D]; backward = index_add at T scale
	loss := g.MustMul(g, false).MustSum(gotch.Float, true)
	g.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	idx.MustDrop()
	return gradNormSq(w, x)
}

func probeScatterAdd(dev gotch.Device, T, E, D int64) float64 {
	w, x := leafWeight(dev, T, D)
	idx := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	h := x.MustMatmul(w, false)              // [T, D]
	rows := h.MustIndexSelect(0, idx, true)  // [E, D]
	idxExp := idx.MustUnsqueeze(-1, false).MustExpand([]int64{E, D}, true, false)
	sink := MustZeros([]int64{T, D}, gotch.Float, dev)
	sink.MustScatterAdd_(0, idxExp, rows) // in-place accumulate; backward = gather
	idxExp.MustDrop()
	rows.MustDrop()
	loss := sink.MustMul(sink, false).MustSum(gotch.Float, true)
	sink.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	idx.MustDrop()
	return gradNormSq(w, x)
}

func probeIndexReduce(dev gotch.Device, T, E, D int64) float64 {
	w, x := leafWeight(dev, T, D)
	idx := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	h := x.MustMatmul(w, false)             // [T, D]
	rows := h.MustIndexSelect(0, idx, false) // [E, D] (h kept for loss)
	// The production pattern: index_reduce(amax) into a -1e30-initialized buffer,
	// result DETACHED (perSourceMaxPerEdge) — its backward carries no grad, but
	// its presence + buffers interleave with the graph the backward walks.
	negCPU := MustOfSlice([]float32{-1e30})
	neg := negCPU.MustToDevice(dev, gotch.Float, false, false, false)
	negCPU.MustDrop()
	buf := MustZeros([]int64{T, D}, gotch.Float, dev).MustAdd(neg, true)
	neg.MustDrop()
	maxPerRow := buf.MustIndexReduce(0, idx, rows, "amax", true, true) // drops buf
	maxDet := maxPerRow.MustDetach(true)
	maxRows := maxDet.MustIndexSelect(0, idx, true) // [E, D]
	shifted := rows.MustSub(maxRows, true)          // drops rows
	maxRows.MustDrop()
	loss1 := shifted.MustMul(shifted, false).MustSum(gotch.Float, true)
	shifted.MustDrop()
	loss2 := h.MustMul(h, false).MustSum(gotch.Float, true)
	h.MustDrop()
	loss := loss1.MustAdd(loss2, true)
	loss2.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	idx.MustDrop()
	return gradNormSq(w, x)
}

// probeAttention mirrors xformer's GraphAttention.forwardSingle math at scale:
// Q/K/V projections from ONE leaf (the census target), per-edge scores,
// index_reduce(amax) max-subtraction (detached), clamp, exp, scatter_add
// denominator, div, weighted-V scatter_add, sum-of-squares loss.
func probeAttention(dev gotch.Device, T, E, D, H int64) float64 {
	Dh := D / H
	w, x := leafWeight(dev, T, D)
	src := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	dst := lcgIndices(0xD1B54A32D192ED03, E, T, dev) // distinct seed → src≠dst (real edge shape)

	q := x.MustMatmul(w, false).MustView([]int64{T, H, Dh}, true)
	k := x.MustMatmul(w, false).MustView([]int64{T, H, Dh}, true)
	v := x.MustMatmul(w, false).MustView([]int64{T, H, Dh}, true)

	qsrc := q.MustIndexSelect(0, src, true)
	kdst := k.MustIndexSelect(0, dst, true)
	vdst := v.MustIndexSelect(0, dst, true)

	qk := qsrc.MustMul(kdst, true)
	kdst.MustDrop()
	scores := qk.MustSumDimIntlist([]int64{-1}, false, gotch.Float, true) // [E, H]
	scores = scores.MustMulScalar(FloatScalar(1.0/math.Sqrt(float64(Dh))), true)

	negCPU := MustOfSlice([]float32{-1e30})
	neg := negCPU.MustToDevice(dev, gotch.Float, false, false, false)
	negCPU.MustDrop()
	buf := MustZeros([]int64{T, H}, gotch.Float, dev).MustAdd(neg, true)
	neg.MustDrop()
	maxPerSrc := buf.MustIndexReduce(0, src, scores, "amax", true, true)
	maxEdge := maxPerSrc.MustIndexSelect(0, src, true).MustDetach(true)
	scores = scores.MustSub(maxEdge, true)
	maxEdge.MustDrop()
	scores = scores.MustClamp(FloatScalar(-60), FloatScalar(60), true)

	srcIdx2D := src.MustUnsqueeze(-1, false).MustExpand([]int64{E, H}, true, false)
	expS := scores.MustExp(true)
	den := MustZeros([]int64{T, H}, gotch.Float, dev)
	den.MustScatterAdd_(0, srcIdx2D, expS)
	denEdge := den.MustIndexSelect(0, src, true)
	weights := expS.MustDiv(denEdge, true)
	denEdge.MustDrop()
	srcIdx2D.MustDrop()

	wExp := weights.MustUnsqueeze(-1, true)
	weighted := vdst.MustMul(wExp, true)
	wExp.MustDrop()
	out := MustZeros([]int64{T, H, Dh}, gotch.Float, dev)
	srcIdx3D := src.MustUnsqueeze(-1, false).MustUnsqueeze(-1, true).MustExpand([]int64{E, H, Dh}, true, false)
	out.MustScatterAdd_(0, srcIdx3D, weighted)
	srcIdx3D.MustDrop()
	weighted.MustDrop()

	loss := out.MustMul(out, false).MustSum(gotch.Float, true)
	out.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	src.MustDrop()
	dst.MustDrop()
	return gradNormSq(w, x)
}
