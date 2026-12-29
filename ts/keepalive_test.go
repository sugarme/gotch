package ts

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
	"weak"

	"github.com/sugarme/gotch"
	lib "github.com/sugarme/gotch/libtch"
)

// A wrapper passes C the handle inside a Go owner (a Tensor or a Scalar). The
// owner's finalizer frees the C object, so the wrapper has to keep the owner
// reachable until the C call has returned. Each test here hands a wrapper the
// only reference to one owner, forces collections while the call runs, and
// fails when the collector gives the owner up before the call is over.

const (
	keepAliveCalls = 5
	// Add's calls lose their owner less often than the others', so its test
	// needs more of them to be red every time without the fix.
	keepAliveAddCalls = 8
	// One call can be miscounted only when the wrapper's Go code after the C
	// call takes longer than half of the whole call, so one is not enough.
	keepAliveLost = 2
)

// holdFinalizers keeps every finalizer from running until release is called:
// one goroutine runs them all, and it is made to wait in one. An owner that is
// given up during a call is then not freed under C, so the test reports the
// loss where it would often crash.
func holdFinalizers() (release func()) {
	held, over := make(chan struct{}), make(chan struct{})
	blocker := new([64]byte)
	runtime.SetFinalizer(blocker, func(*[64]byte) {
		close(held)
		<-over
	})
	blocker = nil
	for {
		runtime.GC()
		select {
		case <-held:
			return func() { close(over) }
		case <-time.After(time.Millisecond):
		}
	}
}

// lostDuring runs call on a fresh owner while another goroutine collects. It
// reports how long the call took and when the owner was seen to be given up,
// 0 if it was not.
func lostDuring[T any](build func() *T, call func(*T) error) (length, lostAt time.Duration, err error) {
	defer holdFinalizers()()
	owner := build()
	ref := weak.Make(owner)

	var inFlight, over atomic.Bool
	var start time.Time
	ready, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		close(ready)
		for !over.Load() {
			// Collect and read in turn: a read during a collection's mark
			// phase would itself keep the owner alive.
			runtime.GC()
			if ref.Value() == nil && inFlight.Load() {
				lostAt = time.Since(start)
				return
			}
		}
	}()
	<-ready

	start = time.Now()
	inFlight.Store(true)
	err = call(owner)
	inFlight.Store(false)
	length = time.Since(start)
	over.Store(true)
	<-done
	return length, lostAt, err
}

// requireKept fails when the owner is given up in the first half of the call in
// keepAliveLost of the calls. An owner may rightly go between the C
// call's end and the wrapper's return, which the second half allows for.
func requireKept[T any](t *testing.T, calls int, build func() *T, call func(*T) error) {
	t.Helper()
	lost := 0
	for i := 0; i < calls; i++ {
		length, lostAt, err := lostDuring(build, call)
		if err != nil {
			t.Fatalf("call %d: %v", i, err)
		}
		t.Logf("call %d: ms %.3f lost at %.3f", i, length.Seconds()*1e3, lostAt.Seconds()*1e3)
		if lostAt > 0 && lostAt < length/2 {
			lost++
		}
	}
	if lost >= keepAliveLost {
		t.Errorf("the collector gave the owner up during %d of %d calls", lost, calls)
	}
}

// requireSeen is the control for requireKept: call does not keep its owner, and
// the loss has to be seen. Without it the other tests would also pass if the
// collector's behaviour changed and lostDuring could no longer see a loss.
func requireSeen[T any](t *testing.T, build func() *T, call func(*T) error) {
	t.Helper()
	const tries = 20
	lost := 0
	for i := 0; i < tries && lost < keepAliveLost; i++ {
		length, lostAt, err := lostDuring(build, call)
		if err != nil {
			t.Fatalf("call %d: %v", i, err)
		}
		t.Logf("call %d: ms %.3f lost at %.3f", i, length.Seconds()*1e3, lostAt.Seconds()*1e3)
		if lostAt > 0 && lostAt < length/2 {
			lost++
		}
	}
	if lost < keepAliveLost {
		t.Errorf("an owner that nothing keeps was seen to be given up in %d of %d calls, want %d", lost, tries, keepAliveLost)
	}
}

// lockThread pins the test to its thread: libtorch's error slot is per thread.
func lockThread(t *testing.T) {
	t.Helper()
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
}

// repeated is a tensor of n rows that all share one row of two values. A long
// call then needs no memory for its inputs, and it is long because libtorch
// cannot join the rows into one fast loop.
func repeated(t *testing.T, v float64, n int64, dtype gotch.DType) *Tensor {
	t.Helper()
	x := MustOfSlice([]float64{v, v}).MustTotype(dtype, true).MustExpand([]int64{n, 2}, false, true)
	t.Cleanup(x.MustDrop)
	return x
}

// handleOn builds owners that are further handles on x's data.
func handleOn(x *Tensor) func() *Tensor {
	return func() *Tensor { return x.MustShallowClone() }
}

func drop(x *Tensor, err error) error {
	if err == nil {
		x.MustDrop()
	}
	return err
}

// Fill_ and Add run on every core, and a collection can then wait 10 ms or more
// for a processor. Their sizes make a call last about 40 ms on an idle machine.
// The other calls run on one thread, and last about 15 ms.

func TestKeepAlive_Scalar(t *testing.T) {
	lockThread(t)
	x := repeated(t, 0, 96<<20, gotch.Uint8)
	requireKept(t, keepAliveCalls,
		func() *Scalar { return IntScalar(1) },
		func(v *Scalar) error { return x.Fill_(v) })
}

func TestKeepAlive_ArgumentTensor(t *testing.T) {
	lockThread(t)
	x := repeated(t, 1, 24<<20, gotch.BFloat16)
	requireKept(t, keepAliveAddCalls, handleOn(repeated(t, 2, 24<<20, gotch.BFloat16)),
		func(other *Tensor) error { return drop(x.Add(other, false)) })
}

func TestKeepAlive_Receiver(t *testing.T) {
	lockThread(t)
	x := MustZeros([]int64{384 << 10}, gotch.Float, gotch.CPU)
	defer x.MustDrop()
	requireKept(t, keepAliveCalls, handleOn(x),
		func(x *Tensor) error { return drop(x.Logcumsumexp(0, false)) })
}

func TestKeepAlive_OptionalTensor(t *testing.T) {
	lockThread(t)
	x := MustZeros([]int64{4 << 20}, gotch.Int64, gotch.CPU)
	defer x.MustDrop()
	weights := MustOnes([]int64{4 << 20}, gotch.Double, gotch.CPU)
	defer weights.MustDrop()
	requireKept(t, keepAliveCalls, handleOn(weights),
		func(weights *Tensor) error { return drop(x.Bincount(weights, 0, false)) })
}

// longList is a long list of small tensors, which libtorch copies on one
// thread, with last at its end.
func longList(t *testing.T) func(last *Tensor) []*Tensor {
	t.Helper()
	x := repeated(t, 1, 8<<10, gotch.Uint8)
	return func(last *Tensor) []*Tensor {
		list := make([]*Tensor, 3000)
		for i := range list {
			list[i] = x
		}
		list[len(list)-1] = last
		return list
	}
}

func TestKeepAlive_TensorList(t *testing.T) {
	lockThread(t)
	list := longList(t)
	requireKept(t, keepAliveCalls, handleOn(repeated(t, 2, 8<<10, gotch.Uint8)),
		func(last *Tensor) error { return drop(Cat(list(last), 0)) })
}

// The caller keeps the list here, so the loss that the other tests look for
// must not be seen: keeping a slice keeps the tensors in it.
func TestKeepAlive_CallerKeepsList(t *testing.T) {
	lockThread(t)
	list := longList(t)
	requireKept(t, keepAliveCalls, handleOn(repeated(t, 2, 8<<10, gotch.Uint8)),
		func(last *Tensor) error {
			tensors := list(last)
			err := drop(Cat(tensors, 0))
			runtime.KeepAlive(tensors)
			return err
		})
}

// copyPair is a matrix and a transposed one to copy into it, which libtorch does
// on one thread.
func copyPair(t *testing.T) (dst, src *Tensor) {
	t.Helper()
	const n = 5 << 10
	dst = MustZeros([]int64{n, n}, gotch.Uint8, gotch.CPU)
	t.Cleanup(dst.MustDrop)
	src = MustZeros([]int64{n, n}, gotch.Uint8, gotch.CPU).MustT(true)
	t.Cleanup(src.MustDrop)
	return dst, src
}

func TestKeepAlive_LossIsSeen(t *testing.T) {
	lockThread(t)
	dst, src := copyPair(t)
	requireSeen(t, handleOn(src),
		func(src *Tensor) error {
			lib.AtCopy_(dst.ctensor, src.ctensor)
			return TorchErr()
		})
}

func TestKeepAlive_HandWrittenCall(t *testing.T) {
	lockThread(t)
	dst, src := copyPair(t)
	requireKept(t, keepAliveCalls, handleOn(src),
		func(src *Tensor) error {
			dst.Copy_(src)
			return nil
		})
}
