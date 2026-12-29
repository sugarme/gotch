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

// ---------------------------------------------------------------------------
// E10 build-up ladder (cnc 20260706ac): the model-side bisection certified a
// minimal corrupting path (single-level encoder: InitPhi → bias MLPs → pre-norm
// φ residual → GraphAttention residual → PMA → decoder at T=234k) while the
// E8 attention composite above is clean. These probes ADD the missing
// increments one at a time; the first corrupting increment pins the structure.
// Loss flows ONLY through the PMA path when withPMA (matching the aux-off
// model, where the encoder's gradient arrives exclusively via the K=16 pooled
// summary).
//
//	GRADSCALE=on GRADSCALE_LADDER=on make test-ts-specific TEST=TestGradScaleLadder_MPS
// ---------------------------------------------------------------------------

func probeStack(dev gotch.Device, T, E, D, H int64, withBias, withLN, withPhi, withPMA bool) float64 {
	Dh := D / H
	K := int64(16)
	ManualSeed(42)
	mk := func(shape []int64) *Tensor {
		c := MustRandn(shape, gotch.Float, gotch.CPU)
		d := c.MustToDevice(dev, gotch.Float, false, false, false).MustSetRequiresGrad(true, true)
		c.MustDrop()
		return d
	}
	cnst := func(shape []int64) *Tensor {
		c := MustRandn(shape, gotch.Float, gotch.CPU)
		d := c.MustToDevice(dev, gotch.Float, false, false, false)
		c.MustDrop()
		return d
	}
	leaves := []*Tensor{}
	lf := func(shape []int64) *Tensor { t := mk(shape); leaves = append(leaves, t); return t }

	x := cnst([]int64{T, 16})
	wi1 := lf([]int64{16, 2 * D})
	wi2 := lf([]int64{2 * D, D})
	h1 := x.MustMatmul(wi1, false)
	h1r := h1.MustRelu(true)
	cur := h1r.MustMatmul(wi2, true) // [T, D]

	src := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	dst := lcgIndices(0xD1B54A32D192ED03, E, T, dev)
	// self-loops appended exactly as forwardSingle does
	loops := MustArange(IntScalar(T), gotch.Int64, dev)
	srcAll := MustCat([]*Tensor{src, loops}, 0)
	dstAll := MustCat([]*Tensor{dst, loops}, 0)
	loops.MustDrop()
	src.MustDrop()
	dst.MustDrop()
	EA := E + T

	var biasFull *Tensor
	if withBias {
		aff := cnst([]int64{E, 6})
		wb1 := lf([]int64{6, 8})
		wb2 := lf([]int64{8, H})
		b1 := aff.MustMatmul(wb1, true)
		b1r := b1.MustRelu(true)
		bias := b1r.MustMatmul(wb2, true) // [E, H]
		zeros := MustZeros([]int64{T, H}, gotch.Float, dev)
		biasFull = MustCat([]*Tensor{bias, zeros}, 0) // [EA, H] — the self-loop zero-pad cat
		bias.MustDrop()
		zeros.MustDrop()
	}

	lnW := func() (*Tensor, *Tensor) {
		w := lf([]int64{D})
		b := lf([]int64{D})
		return w, b
	}

	if withPhi {
		var pin *Tensor
		if withLN {
			w, b := lnW()
			pin = MustLayerNorm(cur, []int64{D}, w, b, 1e-5, false)
		} else {
			pin = cur.MustShallowClone()
		}
		wp1 := lf([]int64{D, 2 * D})
		wp2 := lf([]int64{2 * D, D})
		p1 := pin.MustMatmul(wp1, true)
		p1r := p1.MustRelu(true)
		p := p1r.MustMatmul(wp2, true)
		next := cur.MustAdd(p, false)
		cur.MustDrop()
		p.MustDrop()
		cur = next
	}

	var attnIn *Tensor
	if withLN {
		w, b := lnW()
		attnIn = MustLayerNorm(cur, []int64{D}, w, b, 1e-5, false)
	} else {
		attnIn = cur.MustShallowClone()
	}
	wq := lf([]int64{D, D})
	wk := lf([]int64{D, D})
	wv := lf([]int64{D, D})
	wo := lf([]int64{D, D})
	q := attnIn.MustMatmul(wq, false).MustView([]int64{T, H, Dh}, true)
	k := attnIn.MustMatmul(wk, false).MustView([]int64{T, H, Dh}, true)
	v := attnIn.MustMatmul(wv, false).MustView([]int64{T, H, Dh}, true)
	attnIn.MustDrop()

	qsrc := q.MustIndexSelect(0, srcAll, true)
	kdst := k.MustIndexSelect(0, dstAll, true)
	vdst := v.MustIndexSelect(0, dstAll, true)
	qk := qsrc.MustMul(kdst, true)
	kdst.MustDrop()
	scores := qk.MustSumDimIntlist([]int64{-1}, false, gotch.Float, true)
	scores = scores.MustMulScalar(FloatScalar(1.0/math.Sqrt(float64(Dh))), true)
	if biasFull != nil {
		scores = scores.MustAdd(biasFull, true)
		biasFull.MustDrop()
	}
	negCPU := MustOfSlice([]float32{-1e30})
	neg := negCPU.MustToDevice(dev, gotch.Float, false, false, false)
	negCPU.MustDrop()
	buf := MustZeros([]int64{T, H}, gotch.Float, dev).MustAdd(neg, true)
	neg.MustDrop()
	maxPerSrc := buf.MustIndexReduce(0, srcAll, scores, "amax", true, true)
	maxEdge := maxPerSrc.MustIndexSelect(0, srcAll, true).MustDetach(true)
	scores = scores.MustSub(maxEdge, true)
	maxEdge.MustDrop()
	scores = scores.MustClamp(FloatScalar(-60), FloatScalar(60), true)
	srcIdx2D := srcAll.MustUnsqueeze(-1, false).MustExpand([]int64{EA, H}, true, false)
	expS := scores.MustExp(true)
	den := MustZeros([]int64{T, H}, gotch.Float, dev)
	den.MustScatterAdd_(0, srcIdx2D, expS)
	denEdge := den.MustIndexSelect(0, srcAll, true)
	weights := expS.MustDiv(denEdge, true)
	denEdge.MustDrop()
	srcIdx2D.MustDrop()
	wExp := weights.MustUnsqueeze(-1, true)
	weighted := vdst.MustMul(wExp, true)
	wExp.MustDrop()
	pooled := MustZeros([]int64{T, H, Dh}, gotch.Float, dev)
	srcIdx3D := srcAll.MustUnsqueeze(-1, false).MustUnsqueeze(-1, true).MustExpand([]int64{EA, H, Dh}, true, false)
	pooled.MustScatterAdd_(0, srcIdx3D, weighted)
	srcIdx3D.MustDrop()
	weighted.MustDrop()
	srcAll.MustDrop()
	dstAll.MustDrop()
	mixedFlat := pooled.MustView([]int64{T, D}, true)
	mixed := mixedFlat.MustMatmul(wo, true) // Wo projection (forwardSingle final)
	attnOut := cur.MustAdd(mixed, false)    // residual
	cur.MustDrop()
	mixed.MustDrop()
	cur = attnOut

	var loss *Tensor
	if withPMA {
		// gradient reaches the encoder ONLY through the K-query pooled summary
		qbank := lf([]int64{K, D})
		sc := qbank.MustMatmul(cur.MustTranspose(0, 1, false), false) // [K, T]
		sc2 := sc.MustMulScalar(FloatScalar(1.0/math.Sqrt(float64(D))), true)
		sm := sc2.MustSoftmax(-1, gotch.Float, true)
		summary := sm.MustMatmul(cur, true) // [K, D]
		cur.MustDrop()
		loss = summary.MustMul(summary, false).MustSum(gotch.Float, true)
		summary.MustDrop()
	} else {
		loss = cur.MustMul(cur, false).MustSum(gotch.Float, true)
		cur.MustDrop()
	}
	loss.MustBackward()
	loss.MustDrop()
	x.MustDrop()

	var total float64
	for _, w := range leaves {
		g := w.MustGrad(false)
		if g.MustDefined() {
			sq := g.MustMul(g, false)
			s := sq.MustSum(gotch.Float, true)
			cpu := s.MustTo(gotch.CPU, true)
			total += cpu.Float64Values()[0]
			cpu.MustDrop()
		}
		runtime.KeepAlive(g)
		w.MustDrop()
	}
	return total
}

func TestGradScaleLadder_MPS(t *testing.T) {
	if os.Getenv("GRADSCALE") != "on" {
		t.Skip("diagnostic ladder — set GRADSCALE=on to run")
	}
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	MustGradSetEnabled(true)

	T := envInt64("GRADSCALE_T", 250_000)
	E := envInt64("GRADSCALE_E", 3*T)
	N := int(envInt64("GRADSCALE_N", 6))
	const D = 64
	const H = 4

	steps := []struct {
		name                             string
		withBias, withLN, withPhi, withPMA bool
	}{
		{"f0_attn_selfloops_wo", false, false, false, false},
		{"f1_plus_biasMLP", true, false, false, false},
		{"f2_plus_LN_residual", true, true, false, false},
		{"f3_plus_phi", true, true, true, false},
		{"f4_plus_PMA_losspath", true, true, true, true},
	}
	for _, s := range steps {
		ref1 := probeStack(gotch.CPU, T, E, D, H, s.withBias, s.withLN, s.withPhi, s.withPMA)
		ref2 := probeStack(gotch.CPU, T, E, D, H, s.withBias, s.withLN, s.withPhi, s.withPMA)
		if relDiff(ref1, ref2) > 1e-4 {
			t.Errorf("%s: CPU reference unstable: %g vs %g", s.name, ref1, ref2)
			continue
		}
		bad := 0
		worst := 0.0
		for i := 0; i < N; i++ {
			g := probeStack(gotch.MPSIfAvailable(), T, E, D, H, s.withBias, s.withLN, s.withPhi, s.withPMA)
			rd := relDiff(g, ref1)
			if rd > worst {
				worst = rd
			}
			if rd > 0.01 || math.IsNaN(g) || math.IsInf(g, 0) {
				bad++
				t.Logf("%s: iter %d MPS=%g vs CPU=%g (relErr %.3g)", s.name, i, g, ref1, rd)
			}
		}
		t.Logf("LADDER %s: %d/%d deviate >1%% (CPU ref=%g, worst relErr %.3g)", s.name, bad, N, ref1, worst)
	}
}

// ---------------------------------------------------------------------------
// E10b: f0 corrupts where the E8 composite is clean. The delta is only:
// (a) self-loop MustCat on the index tensors, (b) Wo matmul after the scatter,
// (c) separate Q/K/V/Wo leaves. These micro-variants add exactly ONE delta each
// to the clean composite. Token values are scaled down (×0.05) so magnitudes
// stay sane (the f-ladder's 1e26 exp values could confound order-sensitivity
// with corruption; the clean baseline re-runs here at the tamed scale).
//
//	GRADSCALE=on make test-ts-specific TEST=TestGradScaleF0Bisect_MPS
// ---------------------------------------------------------------------------

func probeAttnVariant(dev gotch.Device, T, E, D, H int64, selfLoops, withWo, sepLeaves bool) float64 {
	Dh := D / H
	ManualSeed(42)
	leaves := []*Tensor{}
	mk := func(shape []int64) *Tensor {
		c := MustRandn(shape, gotch.Float, gotch.CPU)
		d := c.MustToDevice(dev, gotch.Float, false, false, false).MustSetRequiresGrad(true, true)
		c.MustDrop()
		leaves = append(leaves, d)
		return d
	}
	xCPU := MustRandn([]int64{T, D}, gotch.Float, gotch.CPU)
	xs := xCPU.MustMulScalar(FloatScalar(0.05), true) // tamed magnitudes
	x := xs.MustToDevice(dev, gotch.Float, false, false, false)
	xs.MustDrop()

	wq := mk([]int64{D, D})
	wk, wv := wq, wq
	var wo *Tensor
	if sepLeaves {
		wk = mk([]int64{D, D})
		wv = mk([]int64{D, D})
	}
	if withWo {
		wo = mk([]int64{D, D})
	}

	src := lcgIndices(0x9E3779B97F4A7C15, E, T, dev)
	dst := lcgIndices(0xD1B54A32D192ED03, E, T, dev)
	EA := E
	if selfLoops {
		loops := MustArange(IntScalar(T), gotch.Int64, dev)
		srcAll := MustCat([]*Tensor{src, loops}, 0)
		dstAll := MustCat([]*Tensor{dst, loops}, 0)
		loops.MustDrop()
		src.MustDrop()
		dst.MustDrop()
		src, dst = srcAll, dstAll
		EA = E + T
	}

	q := x.MustMatmul(wq, false).MustView([]int64{T, H, Dh}, true)
	k := x.MustMatmul(wk, false).MustView([]int64{T, H, Dh}, true)
	v := x.MustMatmul(wv, false).MustView([]int64{T, H, Dh}, true)
	qsrc := q.MustIndexSelect(0, src, true)
	kdst := k.MustIndexSelect(0, dst, true)
	vdst := v.MustIndexSelect(0, dst, true)
	qk := qsrc.MustMul(kdst, true)
	kdst.MustDrop()
	scores := qk.MustSumDimIntlist([]int64{-1}, false, gotch.Float, true)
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
	srcIdx2D := src.MustUnsqueeze(-1, false).MustExpand([]int64{EA, H}, true, false)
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
	srcIdx3D := src.MustUnsqueeze(-1, false).MustUnsqueeze(-1, true).MustExpand([]int64{EA, H, Dh}, true, false)
	out.MustScatterAdd_(0, srcIdx3D, weighted)
	srcIdx3D.MustDrop()
	weighted.MustDrop()
	src.MustDrop()
	dst.MustDrop()

	var final *Tensor
	if withWo {
		flat := out.MustView([]int64{T, D}, true)
		final = flat.MustMatmul(wo, true)
	} else {
		final = out.MustView([]int64{T, D}, true)
	}
	loss := final.MustMul(final, false).MustSum(gotch.Float, true)
	final.MustDrop()
	loss.MustBackward()
	loss.MustDrop()
	x.MustDrop()

	var total float64
	for _, w := range leaves {
		g := w.MustGrad(false)
		if g.MustDefined() {
			sq := g.MustMul(g, false)
			s := sq.MustSum(gotch.Float, true)
			cpu := s.MustTo(gotch.CPU, true)
			total += cpu.Float64Values()[0]
			cpu.MustDrop()
		}
		runtime.KeepAlive(g)
		w.MustDrop()
	}
	return total
}

func TestGradScaleF0Bisect_MPS(t *testing.T) {
	if os.Getenv("GRADSCALE") != "on" {
		t.Skip("diagnostic — set GRADSCALE=on to run")
	}
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	MustGradSetEnabled(true)

	T := envInt64("GRADSCALE_T", 250_000)
	E := envInt64("GRADSCALE_E", 3*T)
	N := int(envInt64("GRADSCALE_N", 6))
	const D = 64
	const H = 4

	steps := []struct {
		name                         string
		selfLoops, withWo, sepLeaves bool
	}{
		{"g0_baseline_tamed", false, false, false},
		{"g1_selfloop_cat_only", true, false, false},
		{"g2_wo_only", false, true, false},
		{"g3_sep_leaves_only", false, false, true},
		{"g4_all_three", true, true, true},
	}
	for _, s := range steps {
		ref1 := probeAttnVariant(gotch.CPU, T, E, D, H, s.selfLoops, s.withWo, s.sepLeaves)
		ref2 := probeAttnVariant(gotch.CPU, T, E, D, H, s.selfLoops, s.withWo, s.sepLeaves)
		if relDiff(ref1, ref2) > 1e-4 {
			t.Errorf("%s: CPU reference unstable: %g vs %g", s.name, ref1, ref2)
			continue
		}
		bad := 0
		worst := 0.0
		for i := 0; i < N; i++ {
			g := probeAttnVariant(gotch.MPSIfAvailable(), T, E, D, H, s.selfLoops, s.withWo, s.sepLeaves)
			rd := relDiff(g, ref1)
			if rd > worst {
				worst = rd
			}
			if rd > 0.01 || math.IsNaN(g) || math.IsInf(g, 0) {
				bad++
				t.Logf("%s: iter %d MPS=%g vs CPU=%g (relErr %.3g)", s.name, i, g, ref1, rd)
			}
		}
		t.Logf("F0BISECT %s: %d/%d deviate >1%% (CPU ref=%g, worst relErr %.3g)", s.name, bad, N, ref1, worst)
	}
}
