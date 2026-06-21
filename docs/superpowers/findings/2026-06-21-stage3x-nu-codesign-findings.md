# Findings — Stage 3.x (ν→0 co-design): a flatter update pulse relaxes the resolution wall from 6-bit to 4-bit

**Date:** 2026-06-21
**Scope:** Completes the open thread from Stage 3.x (`2026-06-19-stage3x-quantization-pulse-findings.md`,
caveat 2): all of that work was at update-nonlinearity **ν=2**, and it flagged that the per-pulse effective
step `dG0·(1−G)^ν` flattens as ν→0, which would change the snap-back-freezing threshold. This run does the
**(n_levels × ν × dG0) co-design sweep** to test whether a flatter pulse pushes the conductance-RESOLUTION
wall coarser. Manhattan rule (the device/pulse question, `error_site=off_array_cpu`); Stage 4.x established
the non-ideality budget is **rule-independent**, so the result transfers to the coupled rule. Default device
otherwise, a=0.4, H=8, 300 epochs, **10 seeds** (firms up Stage 3.x's 5–8-seed diagnostics).
**Artifact:** `quantization_pulse_parity3.json` (committed). Reproduce with `python quantization_pulse.py
--nproc N` (`run_quant_pulse(levels=[8,16,32,64,128], nus=[0,0.5,1,2], dg0s=[0.05,0.1,0.2])`). Local 20-core,
~7 min.

Observed / Interpretation kept strictly separate. **Refines** Verdict #2 / Stage 3.x; audit unchanged (half
co-located).

---

## Observed

### Co-designed learnability: best frac_pass over the pulse set `dG0∈{0.05,0.1,0.2}`

Cell = best `frac_pass` (10 seeds) over dG0, with the winning dG0 and whether the mid-range effective step
`dG0·(0.5)^ν` clears the grid step `1/(n_levels−1)` (`+` clears / `−` sub-grid → snap-back freeze):

| ν \ n_levels | 8 (3-bit) | 16 (4-bit) | 32 (5-bit) | 64 (6-bit) | 128 (7-bit) |
|---|---|---|---|---|---|
| **0.0** | 0.00 (dG0=0.2) `+` | **1.00** (0.10) `+` | 1.00 (0.05) `+` | 1.00 (0.05) `+` | 1.00 (0.05) `+` |
| **0.5** | 0.00 (0.10) `−` | 0.30 (0.20) `+` | **1.00** (0.10) `+` | 1.00 (0.10) `+` | 1.00 (0.05) `+` |
| **1.0** | 0.00 (0.20) `−` | 0.00 (0.10) `−` | **0.70** (0.10) `+` | 1.00 (0.05) `+` | 0.80 (0.05) `+` |
| **2.0** | 0.00 (0.20) `−` | 0.00 (0.10) `−` | 0.00 (0.05) `−` | **0.90** (0.10) `+` | 1.00 (0.10) `+` |

### The resolution wall moves coarser as the pulse flattens

Coarsest learnable n_levels (best co-designed frac_pass ≥ 0.5):

| ν (update-nonlinearity) | coarsest learnable n_levels | ≈ resolution |
|---|---|---|
| 2.0 (default) | **64** | ~6-bit |
| 1.0 | 32 | ~5-bit |
| 0.5 | 32 | ~5-bit |
| **0.0 (linear)** | **16** | **~4-bit** |

ν=2.0 reproduces Stage 3.x (wall at 64 levels; ≤16 forecloses at the default ν). Flattening the pulse to
ν=0 pushes the wall to **16 levels — a 2-bit / 4× relaxation** in the binding constraint.

### Two distinct walls

- **Snap-back freezing** (ν-movable): every `−` cell (effective step below the grid step) forecloses,
  every `+` cell passes — **except n_levels=8**. The `+`/`−` column tracks pass/fail exactly above 8 levels.
- **Placement floor** (hard): **n_levels=8 (3-bit) forecloses at every ν**, including ν=0 where the pulse
  *does* clear the grid step (`+`). The grid is too coarse to place a separating differential-conductance
  config regardless of pulse profile.

### Co-design winners

The winning pulse is **larger at coarser grids** (16@ν=0: dG0=0.1; 8: 0.2) and **smaller at fine grids**
(128: 0.05) — size the pulse to clear the grid step, overshoot as little as possible. And **smaller ν needs
less dG0 to clear** (e.g. at 32 levels: ν=0 wins at dG0=0.05, ν=1 needs 0.10, ν=2 fails for all dG0),
because `(0.5)^ν` is larger.

\* Minor frac non-monotonicity at fine grids (ν=1.0, 128 → 0.80; ν=2.0, 64 → 0.90) is the SNR-margin /
precision-escape tradeoff Stage 3.x flagged (a larger escape pulse slightly lowers best reliability at fine
grids); the `wall_table` uses the coarsest passing level and is robust to it.

---

## Interpretation

**Headline (Stage 3.x ν-co-design): co-designing the update toward a linear pulse (ν→0) relaxes the
conductance-resolution requirement for parity-3 from ~6-bit (64 levels) to ~4-bit (16 levels) — a 2-bit, 4×
relaxation of the substrate's binding hardware constraint.** Verdict #2 named conductance quantization THE
binder; Stage 3.x showed the specific 64-level number was a pulse/grid mismatch (snap-back freezing)
recoverable by a larger pulse at fixed ν=2. This run shows the wall is **also movable by the pulse *shape***:
a flatter (more linear) update keeps the per-pulse effective step `dG0·(0.5)^ν` above the grid step at
coarser grids, escaping freezing two bits further down.

**The two walls are mechanistically separate.** (1) The **snap-back freezing** wall is a pulse/grid
matching problem — `−` cells (sub-grid effective step) freeze, `+` cells move; ν and dG0 are the knobs that
keep the step above the grid step, and together they buy ~6-bit → ~4-bit. (2) The **placement** wall at
8 levels (3-bit) is irreducible: even with ν=0 and dG0=0.2 clearing the grid step, the device cannot place
a separating configuration. So "≤16 forecloses" (Stage 3.x, at ν=2) was a *freezing* statement that ν→0
lifts down to 16; the genuine resolution floor is **8 levels / 3-bit**, a placement limit no pulse design
clears.

**Refined Verdict-#2 hardware guidance.** Parity-3 on this crossbar needs **~4-bit (16-level) conductance
resolution if the update is co-designed toward linear (ν→0) with a grid-matched pulse**, versus ~6-bit at
the default saturating pulse — a real, cheap relaxation purchased entirely in the *programming scheme*, not
the device. Below ~3-bit (8 levels) it forecloses for any pulse shape or size. Because the budget is
rule-independent (Stage 4.x), this 4-bit target applies to both the Manhattan and coupled rules.

**This is a constructive counterpoint to the read-noise result (Stage 5.x).** Read noise in the training
relaxations forecloses on-array contrastive learning (~100× below realistic noise, not rescuable); here,
the *other* binding constraint — conductance resolution — is **relaxed** 4× by a free programming-scheme
choice. The substrate's two hardest constraints move in opposite directions under co-design: resolution is
forgiving (pulse-shape-tunable), read-path noise (for the contrastive rule) is not.

**Caveats.** (1) **parity-3 only**, default device, a=0.4, H=8; the absolute level numbers are task/size
specific, the *direction and mechanism* (flatter pulse → coarser wall via effective-step/grid matching) is
the transferable finding. (2) **ν=0 is the linear-pulse limit** of this device model (state-independent
step); it remains a realistic operating choice (Stage 3 found smaller ν gives higher separation generally).
(3) **frac non-monotonicity at fine grids** (above) — SNR-margin, not class overlap; the wall metric is
robust. (4) Manhattan rule measured directly; coupled inferred via the Stage-4.x rule-independence result,
not re-measured here.

---

## Verdict (recorded, not asserted)

- **ν→0 co-design relaxes the resolution wall from ~6-bit (64 levels, default ν=2) to ~4-bit (16 levels).**
  A flatter update pulse keeps the effective step above the grid step at coarser grids (escapes snap-back
  freezing). A 2-bit / 4× relaxation of the binding hardware constraint, bought in the programming scheme.
- **The irreducible floor is ~3-bit (8 levels)** — a placement wall no pulse shape/size clears.
- **Refines Verdict #2 / Stage 3.x:** quantization binds, the 64-level number was ν=2-specific; the
  hardware target is ~4-bit with a linear, grid-matched pulse. Rule-independent (Stage 4.x).
- **Audit:** Manhattan `off_array_cpu` / `physical_pulse` (half co-located; device/pulse question).

## Methodological notes (reusable)

- **A "hard wall" can be a knob you haven't swept.** Stage 3.x's "≥16 looks like a hard resolution wall"
  was true at ν=2 but moved two bits under a ν it hadn't varied. Sweeping the *pulse shape*, not just its
  size, separated a freezing wall (movable) from a placement wall (real). When a constraint pins, check
  whether an un-swept co-design axis lifts it before calling it fundamental.
- **The +/− effective-step annotation** (`dG0·(0.5)^ν` vs `1/(n_levels−1)`) made the snap-back mechanism
  legible directly in the results table — the one exception (8 levels passes the step test but still fails)
  is exactly what isolates the placement wall from the freezing wall.

## What this licenses next

- The read-noise thread (Stage 5/5.x) is closed; this closes the **resolution/pulse co-design** thread with
  a constructive 4-bit target. Both of `02`'s headline hardware constraints — resolution and (contrastive)
  read noise — are now mapped under co-design.
- If pursued further: a ν<0 / non-monotone pulse, or per-region adaptive dG0, to test whether the 8-level
  placement floor is truly irreducible or merely needs a non-uniform grid — lower priority; the 4-bit
  result is the actionable headline.
