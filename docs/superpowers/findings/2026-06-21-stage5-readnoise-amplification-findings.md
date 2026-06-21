# Findings — Stage 5: Read-noise amplification under noisy training relaxations (the audit's first divergence)

**Date:** 2026-06-21
**Scope:** Stage 5 of `02-memristive-crossbar` — the first study to **depart from the clean-training
convention** of Verdicts #1–#3. Read noise is injected into the **training** relaxations themselves (a new
default-off `train_sigma`), for both rules, and the head-to-head asks the pre-registered question: **does
the fully co-located coupled rule bind on read noise *sooner* than the half co-located Manhattan rule when
the noise corrupts the update computation?**
**Artifact:** `readnoise_parity3.json` (committed). Reproduce with `python readnoise.py --nproc N`
(`run_readnoise(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1)`, default `DeviceConfig`).
Production run on AWS EC2 (`infra/`, on-demand c6i.8xlarge, 32 vCPU, ~5 min wall-clock incl. boot).

This document keeps **Observed** and **Interpretation** strictly separate (portfolio convention). Each row
carries its audit: Manhattan `error_site=off_array_cpu` (the error sign is an off-array gradient computed
from **one** physical read); coupled `error_site=on_array_local` (the update is a local contrastive
difference of **two** independent physical relaxations); `increment_site=physical_pulse` for both. The
pulse scheme is held at **sign** for the head-to-head so the comparison isolates *who computes the update*,
not pulse magnitude.

> **Follow-up (resolved):** this run's σ grid floored at 0.01, leaving the coupled cliff, the β-rescue
> mechanism, and the practicality question unresolved (see Interpretation §β and §licenses). **Stage 5.x**
> (`2026-06-21-stage5x-finer-sigma-findings.md`) resolves all three with a log grid down to 1e-5: the
> β-rescue and magnitude-robustness are **confirmed** (the "10×" and "magnitude null" below are grid-floor
> artifacts — the true divergence at default β is ~10⁴×), but the best-case coupled tolerance (~1e-4) is
> **~100× below realistic device read noise**, so on-array contrastive learning is **foreclosed in
> practice** on this substrate. Read the numbers below as Stage 5's coarse-grid view, sharpened by 5.x.

---

## Observed

### Clean-training anchor reproduces Verdict #3 (built-in consistency check)

At `train_sigma=0` (clean training — the convention of all prior verdicts), default `β=0.1`:

| rule | sep_mean (train_sigma=0) | frac_pass | Verdict #3 value |
|---|---|---|---|
| Manhattan (sign) | **0.083** | 1.00 | 0.083 |
| coupled (sign) | **0.092** | 1.00 | 0.092 |

Both reproduce Verdict #3 to the digit — the new noisy-training path is byte-identical to the clean rules
at `train_sigma=0` (the default-off anchor), confirmed here on the production numbers, not just in tests.

### Head-to-head: the coupled rule forecloses at 1/10th the training read noise Manhattan tolerates

First-foreclosure cliff (frac_pass < 0.5) in `train_sigma`, default `β=0.1`, 10 seeds:

| train_sigma | 0.0 | 0.01 | 0.02 | 0.05 | 0.10 | 0.20 | **cliff** |
|---|---|---|---|---|---|---|---|
| **Manhattan** frac_pass | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | **0.10** |
| **Manhattan** sep_mean | 0.083 | 0.109 | 0.106 | 0.070 | −0.019 | −0.023 | |
| **coupled (sign)** frac_pass | 1.00 | **0.00** | 0.00 | 0.00 | 0.00 | 0.00 | **0.01** |
| **coupled (sign)** sep_mean | 0.092 | **−0.007** | −0.007 | −0.007 | −0.007 | −0.008 | |

**Headline ratio coupled/Manhattan cliff = 0.01 / 0.10 = 0.1 — the coupled rule forecloses at ~10× lower
training read noise.** The coupled curve is a **hard wall**: it passes (1.00) only at exactly zero training
noise and collapses to the read-noise floor (sep ≈ −0.007, frac 0.00) at the *first* nonzero point
(σ=0.01 = 1% of the conductance span). Manhattan degrades gracefully and even *improves* slightly at small
training noise (0.083 → 0.109 at σ=0.01) before foreclosing at σ=0.10.

### Effect A (the β mechanism) is NOT resolved — the coupled cliff is flat at the grid floor for every β

Coupled-sign first-foreclosure `train_sigma` as a function of β:

| β | 0.02 | 0.05 | 0.10 | 0.20 | 0.50 |
|---|---|---|---|---|---|
| coupled-sign cliff | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |

The cliff is **0.01 (the finest nonzero σ in the grid) for all β**, including β=0.5. The **sub-threshold**
`sep_mean` shows no β trend either: at every σ ≥ 0.01 and every β, sep ≈ −0.007 to −0.008 (flat, at the
floor). The only β dependence is at *clean* training (σ=0), where a stronger nudge gives a better-separated
solution: sep_mean rises 0.083 (β=0.02) → 0.108 (β=0.5). Under any training noise, β provides **zero**
rescue within the tested range.

### Effect B: magnitude and sign foreclose identically; magnitude only helps clean training

| train_sigma | 0.0 | 0.01 | 0.02 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|---|---|
| coupled **sign** sep_mean | 0.092 | −0.007 | −0.007 | −0.007 | −0.007 | −0.008 |
| coupled **magnitude** sep_mean | **0.185** | −0.008 | −0.008 | −0.008 | −0.007 | −0.008 |
| sign / magnitude frac_pass | 1.00/1.00 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

The mean-normalized magnitude pulse **doubles the clean-training separation** (0.185 vs 0.092 at σ=0 —
magnitude information sharpens the learned solution) but forecloses at the **same** σ=0.01 cliff as the sign
pulse. The literal σ/β magnitude amplification is not separately visible: the sign-level foreclosure already
dominates, so both pulse forms hit the same hard wall.

\* All rows are best-so-far separation; eval is held at the clean-eval convention (`cfg.sigma_read=0.01`,
64 reads), so the *only* variable that moves across the sweep is the training read noise.

---

## Interpretation

**Headline (Stage 5): the half→full co-location flip is FREE under clean training but NOT under noisy
training — this is the first divergence in the whole audit.** Verdicts #1–#4 (incl. Stage 4.x) showed that
*who computes the update* — an off-array Jacobian sign (`off_array_cpu`) vs an on-array contrastive
co-content difference (`on_array_local`) — moves no cliff across the entire device non-ideality budget,
because all of that budget was measured under **clean training relaxations**. The moment read noise enters
the relaxations that compute the update, the two rules **diverge sharply**: Manhattan tolerates ~10× more
training read noise than the coupled rule (cliff 0.10 vs 0.01). Co-location is **not** free here.

**Mechanism: the contrastive *difference of two independent physical reads* is the culprit, not β.** The
Manhattan update takes the **sign of a full-magnitude gradient** computed off-array from **one** physical
read — a robust quantity; read noise must be comparable to the whole gradient to flip its sign, so the rule
even benefits from a little training noise (the same dither effect write noise gave in Stage 3/4.x). The
coupled update takes the **sign of `s(dVⁿ) − s(dVᶠ)`** — a difference of two nearly-equal quantities from
**two independent** noisy relaxations. Subtracting two large, nearly-equal noisy reads is catastrophically
noise-sensitive: at σ=0.01 the read-noise component of the per-edge difference already swamps the clean
contrastive signal, flipping the per-edge sign and destroying learning. This is **intrinsic to needing two
physical measurements** — it is the price of computing the error on-array by contrast rather than off-array
by model.

**On the pre-registered β prediction (honesty).** Stage 5 pre-registered that the coupled cliff would
*track β* (the sign-SNR ∝ β·grad/σ argument: a stronger nudge lifts the clean contrastive signal above the
read noise). **This was not observed.** The cliff is flat at the grid floor (0.01) for every β from 0.02 to
0.5, and the sub-threshold separation shows no β trend. Two readings are consistent with the data: (a) the
read-noise-induced difference at σ=0.01 is so large that even a 5×-stronger nudge cannot lift the per-edge
sign out of it — i.e. the β-rescue is real in principle but swamped in this regime; or (b) any β-dependent
cliff lives *below* σ=0.01, where this grid cannot resolve it. **The divergence (the headline) is robustly
confirmed; the specific β mechanism is unresolved** and needs a finer σ sweep (σ ≪ 0.01) to separate (a)
from (b). Reported as a partial confirmation: the *direction* of the pre-registered effect (coupled binds
sooner) is strongly confirmed; its *predicted β-scaling* is not.

**On Effect B (magnitude).** The magnitude-pulse variant doubles the **clean-training** separation (it uses
gradient-magnitude information the sign pulse discards) but does nothing for **noise tolerance** — it
forecloses at the identical σ=0.01 wall. So the σ/β magnitude amplification a-priori concern is moot here:
the sign-level contrastive foreclosure dominates before any magnitude amplification could matter. Magnitude
buys a sharper clean solution, not robustness.

**This refines Verdict #3 / Stage 4.x, it does not overturn them.** The flip remains free across the whole
**clean-training** non-ideality budget (Stage 4.x stands). Stage 5 adds the boundary: free under clean
training, **costly under noisy training**. The audit's two axes are now jointly mapped *including* the
training-noise axis — and the training-noise axis is the one place the co-location choice is decisive.

**Hardware consequence.** A coupled-learning (eqprop) chip and a Manhattan chip want the **same** device
improvements for the clean-training budget (Stage 4.x), but a coupled-learning chip additionally demands
**low-noise read during the free/nudged relaxations** to a degree the Manhattan chip does not — its update
is a contrast of two reads, so read noise in the relaxations is ~10× more damaging. For an on-array
contrastive learner, read-path noise during training is a first-class design constraint, not a
learned-config-robustness afterthought (which is all it was under the clean-training convention).

**Caveats.**
1. **parity-3 only**, default device, `a=0.4`, sign pulse for the head-to-head. The comparison isolates
   *who computes the update*; it does not vary the task or device.
2. **The two-read asymmetry is intrinsic and intended** (coupled reads twice per step, Manhattan once). It
   is faithful physics — eqprop *needs* two measurements — and is precisely why the coupled rule is more
   read-noise-fragile. It is not a thumb on the scale; it is the finding's mechanism.
3. **The β mechanism is unresolved** (above): the cliff sits at the grid floor for all β. The headline
   divergence does not depend on the β question; the β-scaling prediction specifically is not confirmed.
4. **`train_sigma` is a single read-noise model** (additive, span-scaled, one independent draw per physical
   relaxation), mirroring `read_conductance`. A correlated or per-iteration noise model could differ.
5. **Eval held at clean-convention** throughout; this study changes *training* noise only. The σ=0 column
   is the Verdict-#3 anchor and reproduces it.

---

## Verdict (recorded, not asserted)

- **CONFIRMED (divergence): the fully co-located coupled rule binds on training read noise ~10× sooner than
  the half co-located Manhattan rule** (cliff 0.01 vs 0.10 at default β). This is the **first divergence in
  the audit** — the one place where *who computes the update* is decisive. The half→full co-location flip is
  **free under clean training (Verdict #3 / Stage 4.x) but costly under noisy training.**
- **Mechanism:** the on-array update is a **difference of two independent physical reads**, which is
  catastrophically read-noise-sensitive; the off-array update is the **sign of one full-magnitude gradient**,
  which is read-noise-robust (and even mildly dither-helped).
- **Pre-registered β-scaling (Effect A): NOT confirmed** — coupled cliff flat at the grid floor (0.01) for
  all β∈[0.02,0.5]; mechanism unresolved (needs σ ≪ 0.01).
- **Magnitude pulse (Effect B):** doubles clean-training separation, identical noise-tolerance cliff — null
  for robustness.
- **Audit:** Manhattan `off_array_cpu` (one read) / coupled `on_array_local` (two reads); `physical_pulse` both.

## Methodological notes (reusable)

- **Built-in consistency anchor held on production numbers:** the `train_sigma=0` column reproduced Verdict
  #3 (coupled 0.092, Manhattan 0.083) to the digit — a free guard that the noisy-training path is genuinely
  default-off (the clean modules `manhattan.py`/`coupled.py` were never edited; `readnoise.py` composes
  them, and the reproduction is enforced bit-for-bit by tests).
- **A coarse cliff metric can hide a mechanism.** The frac_pass cliff confirmed the divergence cleanly but
  could not resolve the β question because the foreclosure is total at the grid's finest nonzero σ. When a
  cliff pins to the grid floor, the grid — not the rule — is the limiting factor; report it as unresolved,
  not as "β-independent."
- **Infra reuse:** the Stage-4.x EC2 house pattern re-pointed at `readnoise.py` in one task (MODULES +
  `nproc --all` preserved; the regression guard caught nothing because the gotcha was already fixed). On-demand
  c6i.8xlarge ran the 66-unit grid in ~2 min compute (~5 min incl. boot/deps), ~$0.05; self-terminated clean.

## What this licenses next

- **The finer-σ sweep (σ ≪ 0.01) to resolve the β mechanism** — the immediate follow-up. Does the coupled
  cliff scale with β below 1% read noise (confirming the sign-SNR argument), or is the contrastive double-read
  a hard wall independent of β? This separates "β-rescuable" from "fundamentally fragile."
- **Read-noise-robust contrastive variants:** averaging multiple reads per relaxation (trading energy for
  SNR), or a single-read estimator of the contrastive quantity, to see whether the 10× penalty is reducible
  — the design question this divergence raises for on-array contrastive learners.
- The Stage-3.x ν→0 pulse co-design sweep remains the other standing follow-up (orthogonal to this thread).
