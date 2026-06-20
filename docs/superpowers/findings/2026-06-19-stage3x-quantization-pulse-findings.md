# Findings — Stage 3.x: disentangling quantization from the fixed programming pulse

**Date:** 2026-06-19
**Scope:** A focused follow-up to Stage 3 / Verdict #2, which found conductance **quantization** to be the
binding device non-ideality ("even 64 levels forecloses parity-3"). Stage 3 flagged a confound: that result
used a *fixed* programming pulse `dG0 = 0.05` (normalized G), and quantization interacts with pulse size
through the grid step `1/(n_levels−1)`. This note asks: **is the 64-level foreclosure a fundamental
quantization wall, or an artifact of the default pulse being mismatched to the grid?**
**Status:** exploratory diagnostic (3 sweeps, 5–8 seeds, monolithic net, default device otherwise, a=0.4,
H=8). NOT a 10-seed verdict run. Reproduction commands are embedded below; no driver/test was added.
This document keeps **Observed** and **Interpretation** separate. It **refines** the Stage-3 findings
(`2026-06-18-stage3-ablation-findings.md`); the audit is unchanged (half co-located).

---

## Observed

Cells are `frac_pass` (seeds with SNR≥3) `/ sep_mean`. Default device except the swept fields; `dG0` is the
per-pulse step in normalized conductance (G∈[0,1]) units; grid step `= 1/(n_levels−1)`.

### Exp 1 — 2D `n_levels × dG0` sweep (300 epochs, 5 seeds)
| n_levels (step_G) | dG0=0.01 | dG0=0.02 | dG0=0.05 (default) | dG0=0.1 | dG0=0.2 |
|---|---|---|---|---|---|
| 0 (continuous) | 0.00/−0.008 | 0.00/+0.019 | **1.00**/+0.074 | 0.80/+0.136 | 0.60/+0.098 |
| 64 (0.0159) | 0.00/−0.016 | 0.00/−0.017 | 0.00/−0.019 | **1.00**/+0.020 | 0.40/+0.041 |
| 16 (0.0667) | 0.00/−0.024 | 0.00/−0.028 | 0.00/−0.032 | 0.00/−0.024 | 0.00/−0.030 |
| 8 (0.1429) | 0.00/−0.049 | 0.00/−0.062 | 0.00/−0.069 | 0.00/−0.052 | 0.00/−0.038 |

### Exp 2 — budget-matched (epochs ∝ 1/dG0, so equal total conductance traversal; 5 seeds)
| n_levels | dG0=0.01 / 1500ep | dG0=0.02 / 750ep | dG0=0.05 / 300ep | dG0=0.1 / 150ep |
|---|---|---|---|---|
| 0 (continuous) | 0.20/+0.050 | **1.00**/+0.067 | **1.00**/+0.074 | 0.80/+0.076 |
| 64 | 0.00/−0.016 | 0.00/−0.017 | 0.00/−0.019 | 0.20/+0.012 |
| 16 | 0.00/−0.024 | 0.00/−0.028 | 0.00/−0.032 | 0.00/−0.025 |

### Exp 3 — finer grids at the default vs 2× pulse (400 epochs, 8 seeds)
| n_levels (step_G) | dG0=0.05 (default) | dG0=0.10 |
|---|---|---|
| 256 (0.0039) | **1.00**/+0.083 | 0.88/+0.167 |
| 128 (0.0079) | 0.00/+0.007 | **1.00**/+0.146 |
| 64 (0.0159) | 0.00/−0.022 | 0.88/+0.017 |

### Reproduction
The three runs are standalone uses of the committed harness (no new code):
```
python -u -c "from memristor import DeviceConfig; import crossbar as cb, manhattan as mh, task; \
X,y=task.parity3_data(); m=cb.build_full_diff(8); phi,dphi=cb.make_read_nonlinearity(0.4); \
print(mh._sweep(DeviceConfig(n_levels=64,dG0=0.10),m,X,y,phi,dphi,1.5,400,range(8)))"
```
(vary `n_levels`, `dG0`, and the epoch count per the tables above.)

---

## Interpretation

**Headline: Verdict #2's "quantization binds even at 64 levels" is, for fine grids, a fixed-PULSE
artifact — not a fundamental quantization wall.** With the default pulse `dG0=0.05`, parity-3 tolerates
conductance grids down to ~256 levels and forecloses at 128/64 (Exp 3); doubling the pulse to `dG0=0.1`
extends tolerance down to 64 levels (frac 1.00 at 300 ep, Exp 1; 0.88 at 400 ep, Exp 3). So the specific
64-level foreclosure recorded in Stage 3 was the default pulse being **mismatched to the grid**, recoverable
by sizing the pulse to the grid step.

**Mechanism — snap-back freezing.** `apply_pulse` moves the (normalized) conductance by
`dG = dG0·(1−G)^ν` (ν = update-nonlinearity = 2 by default) and then snaps to the nearest of `n_levels`
grid points. When the effective increment falls below ~half the grid step, the snapped value rounds back to
the *same* level and the weight is frozen. The default pulse's mid-range effective increment is
`0.05·(1−0.5)² ≈ 0.0125`, which exceeds the 256-level step (0.0039) — tolerated — but is below the 64-level
step (0.0159) — frozen. The 2× pulse (`≈0.025`) clears the 64-level step. The observed thresholds match this
within the coarseness of the estimate (128 sits near the boundary: default-pulse `frac_pass=0` but
`sep_mean` still slightly positive at +0.007, i.e. an SNR-limited near-miss rather than class overlap).

**The "finer pulse = better precision under quantization" idea is REFUTED.** Small pulses (`dG0` 0.01–0.02)
recover quantization at *no* grid and *no* epoch budget: budget-matched to 750–1500 epochs they still
foreclose at 64 levels (Exp 2), because a sub-grid-step pulse snaps back and never moves. (They are also
slow on the continuous device — `dG0=0.01` only reaches `frac_pass=0.20` even at 1500 epochs.) Escaping
quantization requires a *larger* pulse to clear the grid, not a finer one — the opposite of the naive
precision intuition.

**The genuine resolution wall is coarser: ≤16 levels (≈4-bit).** Across every pulse size tested (0.01–0.2)
and at 64 levels' worth of epochs, 16- and 8-level devices never separate parity-3 (Exp 1, Exp 2). Here the
grid is too coarse to place the differential conductances precisely enough regardless of how the pulse is
tuned — this is a real conductance-resolution constraint, not a pulse-matching one.

**Refined Verdict-#2 hardware guidance.** Parity-3 on this crossbar needs roughly **6-bit (~64-level)
conductance resolution paired with a programming pulse sized to the grid step** (escape ≳ one step,
overshoot as little as possible); below **~4-bit (≤16 levels)** it forecloses for any pulse. So Stage 3's
"quantization is THE binding non-ideality" stands at the *coarse* end (≤16 levels is a wall) but is
**refined at the fine end**: the 64-level foreclosure was a pulse/grid mismatch, recoverable by pulse
tuning — it is a *co-design* constraint (pulse × levels × update-nonlinearity), not levels alone.

**Caveats.** (1) **Precision/escape tradeoff:** a larger pulse escapes the grid but slightly lowers best
reliability at fine grids (256 levels: `frac_pass` 1.00 at dG0=0.05 vs 0.88 at dG0=0.1 — though `sep_mean`
is *higher*, 0.083→0.167, so the failures are SNR-margin, not overlap). (2) **ν-dependence:** all of this
is at update-nonlinearity ν=2; the effective increment `dG0·(1−G)^ν` flattens as ν→0 (a more linear
update, which Stage 3 found gives higher separation), which would change the snap-back threshold — an
untested further interaction. (3) Small seed counts (5–8) and SNR-gated `frac_pass`: several "fail" cells
carry small positive `sep_mean` (AMBIGUOUS, SNR<3), not class overlap. These are exploratory diagnostics.

## What this licenses next
- If pursued, **productionize** as a small `quantization_pulse.py` driver (house pattern: `main()` → table
  + JSON) with a mechanics test, and a 10-seed run to firm up the ~64-level / ~16-level thresholds.
- Re-run the level threshold at a **more linear update (ν→0)** to test whether a flatter pulse profile
  pushes the resolution wall coarser (better) — a cheap co-design sweep.
