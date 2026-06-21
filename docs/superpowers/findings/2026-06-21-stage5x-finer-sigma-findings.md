# Findings — Stage 5.x: Finer-σ resolution of the read-noise divergence (β-rescue confirmed; foreclosed in practice)

**Date:** 2026-06-21
**Scope:** Direct follow-up to Stage 5 (`2026-06-21-stage5-readnoise-amplification-findings.md`). Stage 5
found the coupled rule forecloses at ≥10× lower **training** read noise than Manhattan, but its σ grid
floored at 0.01 — so it could **not** resolve (a) where the coupled cliff actually sits, (b) whether the
pre-registered β-rescue mechanism (cliff ∝ β) holds, or (c) whether the coupled tolerance is even reachable
by a real device. This run uses a **log-spaced σ grid from 0 to 1e-2** (down to 1e-5) and an **extended β
grid to 1.0** to answer all three.
**Artifact:** `readnoise_fine_parity3.json` (committed). Reproduce with
`python readnoise.py --sigmas 0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2 --betas 0.05,0.1,0.2,0.5,1.0 --nproc N`
(default `DeviceConfig`, H=8, a=0.4, 300 epochs, 10 seeds). Run locally (20 cores, ~10 min).

Observed / Interpretation kept strictly separate. Audit unchanged: Manhattan `off_array_cpu` (one read),
coupled `on_array_local` (two reads); `physical_pulse` both.

---

## Observed

### Manhattan passes across the *entire* fine grid; the coupled cliff is ~1e-5, ~10⁴× lower

At default β=0.1, frac_pass over the fine σ grid (10 seeds):

| train_sigma | 0 | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | cliff |
|---|---|---|---|---|---|---|---|---|---|
| **Manhattan** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.10** (none in grid; from Stage 5) |
| **coupled (sign)** | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **1e-5** |
| **coupled (magnitude)** | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **3e-5** |

Manhattan tolerates the whole fine grid (and forecloses only at 0.10, per Stage 5). Coupled-sign forecloses
at **1e-5** at default β. **True divergence at default β ≈ 1e-5 / 0.10 = ~10⁴×** — the Stage 5 "10×" was a
grid-floor artifact (both rules looked equal-ish only because the grid stopped at 0.01).

### Effect A (β-rescue): the coupled cliff TRACKS β — pre-registered mechanism confirmed

coupled-**sign** frac_pass grid (rows=β, cols=train_sigma):

| β \ σ | 0 | 1e-5 | 3e-5 | 1e-4 | 3e-4 | ≥1e-3 | cliff (first foreclosure) |
|---|---|---|---|---|---|---|---|
| 0.05 | 1.00 | 0.00 | — | — | — | 0.00 | 1e-5 |
| 0.10 | 1.00 | 0.00 | — | — | — | 0.00 | 1e-5 |
| 0.20 | 1.00 | **1.00** | 0.00 | — | — | 0.00 | 3e-5 |
| 0.50 | 1.00 | 1.00 | **1.00** | 0.00 | — | 0.00 | 1e-4 |
| 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | — | 0.00 | 1e-4 |

Read-noise **tolerance rises monotonically with β** (last σ that passes: 0 at β≤0.1 → 1e-5 at β=0.2 → 3e-5
at β≥0.5), then **saturates** at β≥0.5 (β=0.5 and β=1.0 have the same cliff). A stronger nudge lifts the
contrastive signal above the read noise, exactly as the β/σ sign-SNR argument predicted; the saturation is
consistent with finite-β bias capping the rescue (β=1.0 clean separation ≈ 0.099 already dips slightly
below β=0.5's ≈ 0.107).

### Effect B (magnitude): ~3× more read-noise robust than sign — NOT null

coupled-**magnitude** first-foreclosure cliff vs β, against sign:

| β | sign cliff | magnitude cliff |
|---|---|---|
| 0.05 | 1e-5 | 1e-5 |
| 0.10 | 1e-5 | **3e-5** |
| 0.20 | 3e-5 | 3e-5 |
| 0.50 | 1e-4 | 1e-4 |
| 1.00 | 1e-4 | **3e-4** |

Magnitude is equal-or-better at every β and ~3× better at β=0.1 and β=1.0. **Best case overall: β=1.0 +
magnitude tolerates up to 1e-4** (cliff 3e-4). Stage 5's "magnitude is null for robustness" was a
grid-floor artifact — at fine resolution the mean-normalized magnitude pulse averages read noise better
than the hard sign threshold.

### The best-case coupled tolerance is ~100× below realistic device read noise

| quantity | value (fraction of conductance span) |
|---|---|
| **best-case coupled tolerance** (β=1.0, magnitude, last σ passed) | **~1e-4** |
| coupled tolerance at default β=0.1 (sign) | ~0 (passes only at exactly σ=0; forecloses by 1e-5) |
| Manhattan tolerance | ≥1e-2 (whole fine grid) up to ~5e-2 (cliff 0.10, Stage 5) |
| **realistic device read noise** (`cfg.sigma_read`, VTEAM-anchored default) | **1e-2** |

The best coupled tolerance (~1e-4) sits **~100× below** the project's calibrated realistic read noise
(1e-2). Manhattan tolerates ≥1e-2 with room to spare.

---

## Interpretation

**Headline (Stage 5.x): the read-noise divergence is both *mechanistically understood* and *practically
disqualifying* for on-array contrastive learning on this substrate.** The finer grid resolves all three
open questions from Stage 5:

1. **The β-rescue (Effect A) is real — pre-registered mechanism confirmed.** The coupled cliff tracks β
   (tolerance ∝ β up to saturation), vindicating the β·grad/σ sign-SNR argument that the coarse grid could
   not test. The physics of the divergence is now understood: a stronger nudge raises the contrastive
   signal relative to the (β-independent) read-noise difference of two independent reads, until finite-β
   bias caps the gain around β=0.5.
2. **Magnitude (Effect B) helps — not null.** The mean-normalized magnitude pulse is ~3× more read-noise
   robust than the sign pulse, because it uses the full contrastive magnitude (averaging over noise) rather
   than a hard threshold. Stage 5's "null" was a floor artifact.
3. **But the knobs are quantitatively hopeless.** The true divergence at default β is **~10⁴×** (not the
   floor-limited 10× Stage 5 reported), and even the *best* configuration (β=1.0 + magnitude) tolerates
   only ~1e-4 training read noise — **~100× below realistic device read noise (1e-2).** The β and magnitude
   knobs move the cliff ~3–30×; the gap to physical read noise is ~100×. **On-array contrastive learning is
   foreclosed in practice on this substrate under realistic read noise.**

**Why read-averaging cannot save it.** The obvious mitigation — average K reads per relaxation to cut noise
∝ 1/√K — needs √K ≈ 100 to close the ~100× gap, i.e. **K ≈ 10⁴ reads per relaxation per step**. With two
relaxations per step and hundreds of epochs, that is energy-prohibitive by orders of magnitude. Read
averaging shifts the gap by a square-root factor against a 100× deficit; it does not close it.

**This sharpens Verdict #4 from "costly" to "practically foreclosed," and it does not overturn Verdicts
#3 / 4.x.** The half→full co-location flip remains free across the entire **clean-training** non-ideality
budget. What Stage 5.x establishes is that the flip's one cost — read noise in the training relaxations —
is not a tunable inconvenience but a ~100× wall under realistic read noise. The mechanisms behind it (β,
magnitude) are understood and real, and they are not nearly enough.

**Hardware consequence (decisive).** A coupled-learning (eqprop) chip on this substrate would need read
noise **~100× quieter** than a realistic device during *every* free/nudged relaxation of training — a
demanding, almost certainly impractical requirement, not narrowable by nudge strength, pulse magnitude, or
affordable read averaging. The Manhattan (off-array gradient-sign) route is robust at realistic read noise
because its update never subtracts two physical reads. **For an on-array contrastive learner, the read-path
noise budget during training is the binding constraint — and on this substrate it is not met.**

**Caveats.**
1. **parity-3 only**, default device, `a=0.4`. The ~100× gap is specific to this substrate's calibrated
   read noise (`cfg.sigma_read=0.01`); a fundamentally quieter read path would change the arithmetic, but
   the 1% value is the project's VTEAM-anchored realistic figure used in every prior verdict.
2. **The β-rescue saturates by β=0.5** (finite-β bias); pushing β further trades SNR gain for gradient-fidelity
   loss and does not extend the tolerance. β=1.0 still learns cleanly (sep ≈ 0.099), so the saturation is a
   real plateau, not a training failure.
3. **Best-so-far separation**, eval held at the clean-eval convention; only *training* noise varies.
4. **`train_sigma` is one read-noise model** (additive, span-scaled, one independent draw per relaxation).
   The conclusion is robust to the exact model only insofar as a contrastive difference of two physical
   reads is fundamentally noise-amplifying — which is the mechanism, not a modeling artifact.

---

## Verdict (recorded, not asserted)

- **Effect A (β-rescue): CONFIRMED.** The coupled cliff tracks β (tolerance ∝ β, saturating ~β=0.5) — the
  pre-registered sign-SNR mechanism that Stage 5's grid could not resolve.
- **Effect B (magnitude): CONFIRMED helpful (~3×).** Not null; the magnitude pulse averages read noise
  better than the sign pulse.
- **Practical verdict: on-array contrastive learning is FORECLOSED in practice on this substrate.** True
  divergence at default β ≈ 10⁴×; best-case coupled tolerance (~1e-4) is ~100× below realistic read noise
  (1e-2); read averaging cannot close the gap (needs K~10⁴ reads/relaxation). This sharpens Verdict #4 from
  "costly under noisy training" to "foreclosed under realistic training read noise."
- **Audit:** Manhattan `off_array_cpu` (one read, robust) / coupled `on_array_local` (two reads, ~100×
  too fragile); `physical_pulse` both.

## Methodological notes (reusable)

- **A grid floor can hide BOTH a mechanism and its magnitude.** Stage 5 reported "10× divergence, β-rescue
  unresolved, magnitude null" — all three were floor artifacts of a σ grid that stopped at 0.01. The finer
  grid revealed the true divergence (~10⁴×), confirmed the β-rescue, and confirmed magnitude robustness.
  When a cliff pins to the grid edge, *every* derived comparison at that edge is suspect, not just the cliff
  value. Resolve the grid before drawing mechanism conclusions.
- **`--sigmas` / `--betas` CLI flags** were added to `readnoise.py` (the Stage-5 code review had flagged
  their absence) so this and future custom sweeps are reproducible from a single command — no new driver.
- **Local 20-core run** (~10 min) was simpler than the EC2 round-trip for one exploratory sweep; OMP pinned
  to 1 thread/worker to avoid BLAS oversubscription under the process pool.

## What this licenses next

- This **closes the on-array-contrastive-learning thread on this substrate** at a decisive negative
  practical verdict: mechanistically understood, practically foreclosed by ~100× under realistic read noise,
  not rescuable by β / magnitude / affordable read averaging.
- The remaining open portfolio thread is the **Stage-3.x ν→0 pulse co-design sweep** (orthogonal to read
  noise). The read-noise question is now answered end-to-end (clean-training budget: flip is free;
  noisy-training: flip is foreclosed at realistic read noise).
