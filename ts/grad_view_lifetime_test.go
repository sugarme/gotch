package ts

import (
	"math"
	"runtime"
	"testing"
	"time"

	"github.com/sugarme/gotch"
)

// grad_view_lifetime_test.go — direct mechanism probes for the Grad() shared-
// storage lifetime hazard (cnc task 20260612aa / 20260602aa investigation).
//
// Grad() (tensor-generated.go) wraps atg_grad's result with a freeCTensor
// finalizer that calls AtFree (tensor.go:169). atg_grad returns a tensor that
// aliases the PARAMETER's .grad storage. The open question these tests settle
// empirically: does releasing that alias — via MustDrop (deterministic) or via
// the GC finalizer (timing-dependent) — free the SHARED .grad storage the
// parameter still owns? If so, a subsequent read of the parameter's grad is
// corrupted or SEGVs (the GRADSKIP / SIGSEGV manifestations). If Grad() returns
// an owning copy whose release is a refcount decref, the re-read is identical.
//
// Each test is one datapoint that narrows the problem space — NOT a presumed
// outcome.

// gradLeafSumSq builds x on dev, runs y = sum(x*x), backward → x.grad = 2x.
// Returns the leaf x (caller MustDrop's it). want = the expected grad values.
func gradLeafSumSq(t *testing.T, dev gotch.Device, data []float32) (x *Tensor, want []float64) {
	t.Helper()
	MustGradSetEnabled(true)
	x = MustOfSlice(data).
		MustToDevice(dev, gotch.Float, false, false, false).
		MustSetRequiresGrad(true, true)
	sq := x.MustMul(x, false)
	y := sq.MustSum(gotch.Float, true) // drops sq
	y.MustBackward()
	y.MustDrop()
	want = make([]float64, len(data))
	for i, d := range data {
		want[i] = 2 * float64(d)
	}
	return x, want
}

// gradVals pulls a grad tensor to CPU float64 (del=false: never frees the source).
func gradVals(g *Tensor) []float64 {
	cpu := g.MustTo(gotch.CPU, false)
	vals := cpu.Float64Values()
	cpu.MustDrop()
	return vals
}

func assertGradVals(t *testing.T, where string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d want %d", where, len(got), len(want))
	}
	for i := range want {
		if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
			t.Fatalf("%s: got[%d]=%g NON-FINITE — shared .grad storage corrupted", where, i, got[i])
		}
		if math.Abs(got[i]-want[i]) > 1e-4 {
			t.Fatalf("%s: got[%d]=%g want %g — shared .grad storage corrupted (wrong value)", where, i, got[i], want[i])
		}
	}
}

// TestGradView_DropDoesNotCorruptSharedGrad (T1, deterministic): read the grad
// via a Grad() view, release it through the SAME AtFree path the GC finalizer
// uses, then re-read the parameter's grad. Corruption ⇒ Grad() is a non-owning
// view whose release frees shared storage.
func TestGradView_DropDoesNotCorruptSharedGrad(t *testing.T) {
	checkGradViewDrop(t, gotch.CPU)
}

func TestGradView_DropDoesNotCorruptSharedGrad_MPS(t *testing.T) {
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	checkGradViewDrop(t, gotch.MPSIfAvailable())
}

func checkGradViewDrop(t *testing.T, dev gotch.Device) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	x, want := gradLeafSumSq(t, dev, []float32{2, 3, 5})
	defer x.MustDrop()

	g1 := x.MustGrad(false)
	assertGradVals(t, "first read (device="+dev.Name+")", gradVals(g1), want)

	// Release the view via freeCTensor → AtFree (identical to the finalizer).
	g1.MustDrop()

	// Re-read the SAME parameter's grad — must be intact.
	g2 := x.MustGrad(false)
	got := gradVals(g2)
	g2.MustDrop()
	assertGradVals(t, "re-read after view drop (device="+dev.Name+")", got, want)
	t.Logf("device=%v: grad intact after Grad()-view drop (%v)", dev, got)
}

// TestGradView_FinalizerDoesNotCorruptSharedGrad (T1, GC-timing variant): same
// as above but releases the view through the actual GC finalizer (set nil +
// CleanUp) rather than an explicit MustDrop, matching how the per-step grad-read
// path leaks the view to GC in production.
func TestGradView_FinalizerDoesNotCorruptSharedGrad(t *testing.T) {
	checkGradViewFinalizer(t, gotch.CPU)
}

func TestGradView_FinalizerDoesNotCorruptSharedGrad_MPS(t *testing.T) {
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	checkGradViewFinalizer(t, gotch.MPSIfAvailable())
}

func checkGradViewFinalizer(t *testing.T, dev gotch.Device) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	x, want := gradLeafSumSq(t, dev, []float32{2, 3, 5})
	defer x.MustDrop()

	// Read via a view, then abandon the Go reference so its finalizer is what
	// releases the C tensor.
	func() {
		g1 := x.MustGrad(false)
		assertGradVals(t, "first read (finalizer path)", gradVals(g1), want)
		runtime.KeepAlive(g1)
	}() // g1 out of scope here

	CleanUp() // double runtime.GC() + sleep → finalizers run
	time.Sleep(50 * time.Millisecond)

	g2 := x.MustGrad(false)
	got := gradVals(g2)
	g2.MustDrop()
	assertGradVals(t, "re-read after finalizer (device="+dev.Name+")", got, want)
	t.Logf("device=%v: grad intact after Grad()-view finalizer (%v)", dev, got)
}

// TestGradView_RepeatedReadSoak (T4, pressure variant): read the parameter grad
// via fresh Grad() views N times, abandoning each to GC under allocator churn.
// The grad never changes (no backward in the loop), so every read must match.
// Any drift = a finalizer freed the shared .grad. Measures a RATE rather than
// asserting a presumed outcome.
func TestGradView_RepeatedReadSoak(t *testing.T) {
	checkGradViewSoak(t, gotch.CPU, 200)
}

func TestGradView_RepeatedReadSoak_MPS(t *testing.T) {
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	checkGradViewSoak(t, gotch.MPSIfAvailable(), 500)
}

func checkGradViewSoak(t *testing.T, dev gotch.Device, n int) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	x, want := gradLeafSumSq(t, dev, []float32{2, 3, 5, -4, 1.5})
	defer x.MustDrop()

	corruptions := 0
	for i := 0; i < n; i++ {
		// churn the allocator to drive the lifetime window
		for k := 0; k < 8; k++ {
			tmp := MustZeros([]int64{64, 64}, gotch.Float, dev)
			tmp.MustDrop()
		}
		if i%32 == 0 {
			runtime.GC()
		}
		g := x.MustGrad(false)
		got := gradVals(g)
		g.MustDrop()
		for j := range want {
			if math.IsNaN(got[j]) || math.IsInf(got[j], 0) || math.Abs(got[j]-want[j]) > 1e-4 {
				corruptions++
				t.Logf("iter %d: grad[%d]=%g want %g — corrupted read", i, j, got[j], want[j])
				break
			}
		}
	}
	t.Logf("SOAK device=%v: %d/%d corrupted grad-reads under churn", dev, corruptions, n)
	if corruptions != 0 {
		t.Fatalf("device=%v: %d/%d grad-reads corrupted — Grad()-view release freed shared .grad (20260612aa root)", dev, corruptions, n)
	}
}
