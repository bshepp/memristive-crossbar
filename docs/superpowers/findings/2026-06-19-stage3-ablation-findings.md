# Findings — Stage 3: Non-ideality ablation + periphery-neuron row (Verdict #2)

**Date:** 2026-06-19
**Scope:** Stage 3 of `02-memristive-crossbar` — the device-non-ideality budget (which non-ideality binds
parity-3 and where its cliff is), the phi-vs-periphery-neuron head-to-head, and a Jacobian-polish
representability ceiling. Builds on Stage 2 (Verdict #1 = PASS). Stage 4 (coupled-learning/eqprop) is
future work.
**Artifact:** `ablation_parity3.json` (committed). Reproduce with `python ablation.py`
(`run_ablation(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10))`; the per-gate sweeps vary one
`DeviceConfig` gate at a time from the default device, others held at default).

This document keeps **Observed** and **Interpretation** strictly separate (portfolio convention). Every
result carries the same audit as Stage 2 — **half co-located**: array activations (physics) + off-array
CPU error sign + physical-pulse increment (`error_site=off_array_cpu`, `increment_site=physical_pulse`).

---

## Observed

### Per-gate severity sweeps (monolithic net, default device, one gate varied; cell = `frac_pass` at SNR≥3 | `sep_mean`)

Each sweep starts at the gate's ideal/default value (left) and moves toward harsh (right). The default
device point in every sweep is `sep_mean ≈ 0.083, frac_pass = 1.00` (the Verdict-#1 device at 300 epochs).

| gate (ideal→harsh) | sweep of `frac_pass` | first foreclosure (frac<0.5) | `sep_mean` at default → harsh |
|---|---|---|---|
| `n_levels` (0=continuous → 4) | 1.0, **0.0**, 0.0, 0.0, 0.0, 0.0 | **64 levels** (the first non-continuous point) | +0.083 → −0.158 |
| `drift` (0 → 0.1) | 1.0, 1.0, **0.3**, 0.0, 0.0, 0.0 | **0.005** | +0.083 → −0.019 |
| `sigma_read` (0 → 0.2) | 1.0, 1.0, 0.7, **0.0**, 0.0, 0.0 | **0.05** (frac=0.7 at 0.02) | +0.083 → −0.119 |
| `a` read-nonlin (0.4 → 0.0) | 1.0, 1.0, **0.0**, 0.0, 0.0 | **a=0.1** (needs a≥0.2) | +0.083 → −0.016 |
| `nonlin` ν (0 → 8) | 1.0, 1.0, 1.0, **0.0**, 0.0 | **ν=4** | +0.083 → −0.015 (and +0.30 at ν=0) |
| `asym` (1.0 → 0.1) | 1.0, 1.0, 1.0, 1.0, **0.0** | **0.1** | +0.083 → +0.004 |
| `onoff` g_max/g_min (100 → 1.1) | 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, **0.0** | **1.1** (only the extreme) | +0.083 → −0.001 |
| `sigma_write` (0 → 0.4) | 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 | **never** | +0.083 → +0.131 (peaks +0.153 at 0.2) |

### Leave-one-out subtractive table (near-cliff hard baseline, 10 seeds)

Hard baseline `DeviceConfig(nonlin=3, asym=0.4, n_levels=16, sigma_write=0.05, sigma_read=0.025,
drift=0.002)`; remove one non-ideality (return it to ideal):

| condition | `sep_mean` | `frac_pass` |
|---|---|---|
| full device (hard) | −0.0333 | 0.00 |
| − n_levels | **−0.0211** (largest recovery) | 0.00 |
| − sigma_read | −0.0301 | 0.00 |
| − asym | −0.0328 | 0.00 |
| − drift | −0.0333 | 0.00 |
| − sigma_write | −0.0349 | 0.00 |
| − nonlin | −0.0357 | 0.00 |

### phi vs periphery neuron (Q-B; cell = `frac_pass` | `sep_mean`)

| `a` | monolithic | tiled periphery |
|---|---|---|
| 0.4 | **1.00** / +0.083 | 0.00 / −0.681 |
| 0.2 | **1.00** / +0.071 | 0.00 / −0.467 |
| 0.1 | 0.00 / −0.029 | 0.00 / −0.449 |
| 0.05 | 0.00 / −0.030 | 0.00 / −0.407 |
| 0.0 | 0.00 / −0.016 | 0.00 / −0.345 |

(Independently, the Task-4 mechanics smoke established that the tiled net at `a=0` on an **IDEAL** device
*is* representationally able to separate parity-3 — best `separation` 1.39 over 5 seeds — but only ~2 of
5 seeds reach positive separation.)

### Representability ceiling and ionic comparison

| quantity | value |
|---|---|
| Jacobian-polish representability ceiling (L-BFGS, 80 params) | **0.4001** |
| (Stage-2 DE ceiling, under-converged, for reference) | 0.0492 |
| ionic `device_ablation.json` — full-device `frac_solved` | 0.575 |
| ionic binding non-ideality (largest `frac_solved` drop on removal) | **noise** (0.575 → 0.40) |

Mechanics independently verified by the test suite (40 tests passing): tiled forward matches hand
calculation; tiled analytic gradient matches central finite differences (rtol 1e-4); the generalized
Manhattan step moves tiled weights opposite the gradient sign; `jacobian_ceiling ≥ in-situ` on a small
net; gate toggles/sweep shapes/`load_ionic` graceful-miss all hold.

---

## Interpretation

**Headline (Verdict #2): the binding device non-ideality for in-situ parity-3 learning is conductance
QUANTIZATION, followed by retention drift and read noise.** Quantization is in a class of its own: moving
from continuous conductance to even **64 discrete levels** over the [0.1, 10] range collapses the trained
separation from +0.083 to −0.020 (reliable PASS → foreclosure). No other non-ideality forecloses so close
to its ideal value. Drift binds next (foreclosure by ~0.005 decay/epoch), then read noise (~0.02–0.05 of
span). The remaining gates are comparatively benign: update asymmetry is tolerated to ~0.3, dynamic range
all the way down to an on/off ratio of ~2, and **write noise never binds — it mildly *helps*** (separation
peaks at +0.153 at σ_write=0.2), behaving like a stochastic dither that loosens the coarse-pulse rule from
its dithering optimum. **The hardware target this baseline identifies is conductance resolution
(many-level / near-analog programming) and retention**, not dynamic range or write precision.

**Mechanistic caveat on quantization (a hypothesis, not asserted).** The binding is quantization *under
this rule's fixed-amplitude pulse* (`dG0 = 0.05` normalized ≈ 0.50 absolute per pulse, vs a 64-level grid
step of ≈0.157). The coarse pulse already overshoots the grid, so near the optimum the sign rule cannot
make sub-grid corrections and dithers across levels. Whether a finer or adaptive pulse would let the rule
tolerate quantization is **not** answered here and is the natural Stage-3.x follow-up. What is established:
*with the hardware-friendly fixed-pulse Manhattan rule*, quantization is the budget-dominating constraint.

**The device's own read-nonlinearity is necessary AND sufficient — and the periphery neuron is not a free
lunch for this rule (Q-B).** The monolithic net forecloses for `a ≤ 0.1` and passes 100% for `a ≥ 0.2`, so
the memristor's even read curvature alone suffices to separate parity-3 once it is strong enough (a≥0.2);
it does not need an explicit activation. The tiled periphery-neuron net is *representationally* more
powerful — it removes the a=0 wall (it can separate parity-3 with Ohmic devices because the `tanh` neuron
carries the nonlinearity; Task-4 smoke) — but under the **same** half-co-located Manhattan sign rule it
trains **unreliably**: `frac_pass = 0` at every `a` on the default device, and only ~40% of seeds even on
an ideal device, with large-magnitude negative mean separation driven by its big output scale (which also
makes it read-noise-sensitive). **The comparison used matched, not per-net-tuned, hyperparameters** (same
`target=0.3`, same `dG0`); a per-net-tuned tiled learner might do better, and that is a fair caveat. But
the honest conclusion stands: for THIS hardware-friendly rule, the simpler monolithic device-nonlinearity
route is the **more robust in-situ learner**, which is exactly the calibrated-baseline claim 02 set out to
make. The periphery neuron buys representability, not learnability, here.

**The representability ceiling is now self-consistent.** The Jacobian-polish ceiling (L-BFGS on the same
MSE objective the rule descends, exact output-Jacobian gradient) returns **0.40** — comfortably above every
in-situ result, as a true upper bound must be. This retires the Stage-2 DE-ceiling anomaly (0.049, *below*
the in-situ result — a logically impossible "ceiling" caused by DE under-convergence on the 80-parameter
space). Parity-3 is amply representable on this topology (≥0.40); the in-situ rule realizes a fraction of
that (0.08–0.32 depending on device), so a learnability gap exists but the rule clearly succeeds in the
friendly regime. Stage 3 thus closes the Stage-2 ceiling caveat as promised.

**Head-to-head with the ionic cell: different non-idealities bind (qualitative).** The ionic
`device_ablation.json` cell was **noise-bound** (removing noise dropped `frac_solved` most, 0.575→0.40);
the memristive crossbar is **quantization-bound**. So the two co-located substrates have *different*
budget-dominating constraints — the ionic cell most wants lower noise, the crossbar most wants finer
conductance resolution. **Metric caveat:** the ionic cells are exact-classification `frac_solved` over 40
seeds; ours are SNR≥3-gated `frac_pass` over 10 seeds — the comparison is qualitative (which constraint
binds, cliff shape), not a number match.

**Methodological notes.** (1) `final_mean` (final-state separation, new in Stage 3) tracks `sep_mean`
(best-so-far) closely on every sweep *except* high write noise (σ_write=0.4: best 0.131 but final 0.064),
confirming the coarse-pulse dither mostly retains its best weights — the one place it does not is exactly
where write noise is largest, as expected. (2) The leave-one-out subtractive table is a **weak-signal
corroboration, not the headline**: because the non-idealities compound and the cliff is sharp, every
leave-one-out row stays foreclosed; the one informative signal is that *removing quantization recovers the
most* (−0.033→−0.021), agreeing with the sweeps. The per-gate sweeps, not the leave-one-out table, are the
budget result. (3) Sweep baseline used `n_epochs=300` (vs Verdict #1's 400), so absolute separations run
slightly below the 0.126 headline; the cliff structure is the point.

---

## Verdict #2 (recorded, not asserted)

- **Binding non-ideality:** conductance **quantization** (forecloses at ≤64 levels *with the default
  pulse*), then **retention drift** (~0.005) and **read noise** (~0.05). Benign: write noise (helps),
  dynamic range (to ratio ~2), asymmetry (to ~0.3). **Refined by Stage 3.x**
  (`2026-06-19-stage3x-quantization-pulse-findings.md`): the 64-level foreclosure is a *fixed-pulse*
  mismatch (snap-back), recoverable by sizing the pulse to the grid step (a 2× pulse tolerates 64 levels);
  the genuine resolution wall is coarser, at **≤16 levels (~4-bit)**, which no pulse rescues.
- **Device-nonlinearity sufficiency:** the read curvature alone suffices at **a ≥ 0.2**; the explicit
  periphery neuron adds representability but **not** in-situ learnability under this rule.
- **Representability ceiling:** 0.40 (self-consistent; DE caveat retired).
- **vs ionic:** crossbar is quantization-bound, ionic cell was noise-bound (qualitative).
- **Audit:** unchanged — half co-located.

## What this licenses next

- **Stage 3.x (cheap follow-up) — DONE** (`2026-06-19-stage3x-quantization-pulse-findings.md`): the
  64-level foreclosure is a fixed-pulse/grid-step mismatch (snap-back), recoverable by a larger pulse;
  ≤16 levels is a genuine resolution wall. "Finer pulse helps quantization" was refuted — escaping the
  grid needs a *larger* pulse, not a finer one. Next cheap step: re-run the level threshold at a more
  linear update (ν→0) to test whether it pushes the wall coarser.
- **Stage 4 (coupled-learning / eqprop):** the fully-local rule (no off-array error sign) — the
  fully-co-located variant that brackets this half-co-located baseline. The periphery-neuron net and its
  analytic gradient built here are reusable for an eqprop-style local rule.
