# Findings — Stage 4.x: Coupled-column non-ideality ablation (does the local rule bind differently?)

**Date:** 2026-06-20
**Scope:** Stage 4.x of `02-memristive-crossbar` — a **head-to-head per-gate non-ideality ablation** of the
**fully co-located** coupled-learning (equilibrium-propagation) rule against the **half co-located**
Manhattan rule on parity-3. This is the intersection of Verdict #2 (the device-non-ideality budget; binder =
conductance quantization) and Verdict #3 (the audit bracket; the fully-local rule learns parity-3 at the
default device). The pre-registered question: **does on-array learning bind on a *different* non-ideality —
or sooner — than the off-array baseline?**
**Artifact:** `coupled_ablation_parity3.json` (committed). Reproduce with
`python coupled_ablation.py --nproc N` (`run_ablation(H=8, a_base=0.4, V_drive=1.5, n_epochs=300,
seeds=range(10), beta=0.1)`, default `DeviceConfig`). Production run executed on AWS EC2 (`infra/`).

This document keeps **Observed** and **Interpretation** strictly separate (portfolio convention). Each row
carries its audit: Manhattan `error_site=off_array_cpu`, coupled `error_site=on_array_local`;
`increment_site=physical_pulse` for both.

---

## Observed

### Per-gate first-foreclosure cliff (frac_pass < 0.5), Manhattan vs coupled

Matched conditions: `H=8`, default device, `a_base=0.4`, `n_epochs=300`, 10 seeds, `β=0.1`. Each axis is
swept one gate at a time from the default device (the `a` axis additionally rebuilds the coupled rule's
co-content `s_fn` to track the swept `a`).

| axis (ideal→harsh) | Manhattan cliff | coupled cliff | same binder? |
|---|---|---|---|
| `n_levels` (quantization) | **64** | **64** | ✅ |
| `drift` | 0.005 | 0.01 | ⚠️ one step (see below) |
| `sigma_read` (eval-only*) | 0.05 | 0.05 | ✅ |
| `a` (read-nonlinearity) | 0.1 | 0.1 | ✅ |
| `nonlin` ν | 4 | 4 | ✅ |
| `asym` | 0.1 | 0.1 | ✅ |
| `onoff` g_max/g_min | 1.1 | 1.1 | ✅ |
| `sigma_write` | never | never | ✅ |

**7 of 8 axes have identical cliffs.** The Manhattan column reproduces the Stage-3 cliffs
(`ablation_parity3.json`) exactly — the built-in consistency check.

### The one differing axis — `drift` — is a single-point threshold straddle

| drift | 0.0 | 0.001 | 0.005 | 0.01 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|
| Manhattan `frac_pass` | 1.00 | 1.00 | **0.30** | 0.00 | 0.00 | 0.00 |
| coupled `frac_pass` | 1.00 | 1.00 | **0.50** | 0.00 | 0.00 | 0.00 |

At `drift=0.005` both rules are mid-transition (3/10 vs 5/10 seeds passing); they straddle the 0.5 cutoff,
so the cliff metric reports 0.005 (Manhattan) vs 0.01 (coupled). **Both fully foreclose (0.00) by `drift=0.01`.**

### Quantization is the dominant binder for BOTH (leave-one-out at the calibrated-hard baseline)

Hard baseline `DeviceConfig(nonlin=3, asym=0.4, n_levels=16, sigma_write=0.05, sigma_read=0.025,
drift=0.002)`; remove one non-ideality (return to ideal); `sep_mean` (all rows `frac_pass=0.00`):

| condition | Manhattan `sep_mean` | coupled `sep_mean` |
|---|---|---|
| full device (hard) | −0.0333 | −0.0333 |
| − **n_levels** | **−0.0211** (largest recovery) | **−0.0208** (largest recovery) |
| − sigma_read | −0.0301 | −0.0301 |
| − asym | −0.0328 | −0.0328 |
| − drift | −0.0333 | −0.0333 |
| − sigma_write | −0.0349 | −0.0349 |
| − nonlin | −0.0357 | −0.0363 |

Removing quantization recovers the most for **both** rules, by the same margin; every other row matches to
≤0.001.

### Benign / helpful axes match

- **Write noise helps both:** `sep_mean` rises with `σ_write`, peaking ≈0.15 at `σ=0.2` (Manhattan 0.153,
  coupled 0.148), then easing at 0.4 — the same stochastic-dither benefit for both rules.
- **Default-device point:** both PASS — Manhattan `sep_mean=0.083` (`frac_pass=1.00`), coupled
  `sep_mean=0.092` (`frac_pass=1.00`), the same ~0.09-vs-0.08 margin recorded in Verdict #3.

\* `sigma_read` is **evaluation-only** for both rules (it enters `evaluate_separation`, not the
free/nudged relaxations), so that axis compares the read-noise robustness of each rule's *learned
configuration*, not corruption of the training signal (spec §2.3).

---

## Interpretation

**Headline (Stage 4.x): the device-non-ideality budget is a property of the SUBSTRATE, not the learning
rule.** The fully-local coupled rule and the half-co-located Manhattan rule bind on the **same** non-ideality
— conductance **quantization** (foreclosure at ≤64 levels) — at the **same cliff**, with the **same**
secondary binders (drift ~0.005–0.01, read noise ~0.05), the **same** benign axes (write noise helps,
dynamic range tolerated to ratio ~2, update asymmetry to ~0.3), and the **same** read-nonlinearity
sufficiency threshold (`a ≥ 0.2`, i.e. foreclosure at `a=0.1`). Seven of eight cliffs are identical; the
eighth (drift) differs by a single sweep step that is a **threshold straddle within seed noise** (3/10 vs
5/10 seeds at `drift=0.005`; both fully foreclosed by 0.01). The leave-one-out table independently
corroborates: removing quantization recovers the most for both rules, by the same margin.

**This strengthens Verdict #3.** Verdict #3 showed the half→full co-location flip is free *on the default
device*. Stage 4.x shows it is free *across the entire non-ideality budget*: who computes the update
(`off_array_cpu` Jacobian sign vs `on_array_local` co-content difference) does not move any cliff. The
local contrastive rule — two physical relaxations, no CPU gradient — is **not** more fragile to any device
non-ideality than the rule that computes the error off-array. If anything it sits a hair more robust
everywhere (the same ~0.092-vs-0.083 separation margin), but that margin is within seed and best-so-far
selection noise and should **not** be read as "coupled is more robust." The honest claim is **the budgets
are the same.**

**Hardware consequence.** The Stage-2/3 hardware target — conductance **resolution** (many-level /
near-analog programming), then **retention** — is the binding constraint *regardless of whether the weight
update is computed on-array or off-array*. A coupled-learning chip and a Manhattan chip on this substrate
want the **same** device improvements. The audit framing predicted this is possible but did not require it;
the measurement confirms it on parity-3.

**On the `sigma_read` match (honesty per §2.3).** Both rules foreclose at `σ_read=0.05`. Because read noise
is eval-only here, this says the two rules learn configurations of **comparable read-noise robustness** —
not that read noise corrupts the on-array training signal equally. The a-priori concern that a contrastive
difference of two physical reads would amplify read noise (∝ σ/β) is **untested here** and remains future
work: it would require injecting read noise into the free/nudged relaxations themselves (a change to the
clean-training convention shared by Verdicts #1–#3), which this study deliberately did not make.

**Caveats.**
1. **parity-3 only**, default sign-pulse for both rules (the comparison isolates *who computes the update*,
   not the pulse scheme — both discard update magnitude identically).
2. **The drift cliff difference is a metric artifact**, not a finding. Reported transparently because the
   cliff table flags it; the underlying `frac_pass` curves are the truth and they agree.
3. **`σ_read` is eval-only** (above) — that one axis is a learned-config-robustness comparison, not a
   training-signal comparison.
4. **β untuned** (0.1), best-so-far separation (final-state tracks it, as in Verdict #3).
5. The leave-one-out is weak-signal (all rows foreclosed, as in Stage 3); the per-gate sweeps, not the
   subtractive table, are the headline — and they agree between rules.

---

## Verdict (recorded, not asserted)

- **The non-ideality budget is rule-independent on this substrate.** Conductance **quantization** binds both
  the half-co-located Manhattan rule and the fully-co-located coupled rule at ≤64 levels; all other cliffs
  match (drift ~0.005–0.01, read noise ~0.05, `a≥0.2`; write noise benign/helpful for both). 7/8 axes
  identical; the 8th is a single-point threshold straddle within seed noise.
- **The half→full co-location flip (Verdict #3) is free across the whole budget, not just the default
  device.** `off_array_cpu` → `on_array_local` moves no cliff.
- **Audit:** Manhattan `off_array_cpu` / coupled `on_array_local`; `physical_pulse` both.

## Methodological notes (reusable)

- **Harness consistency check built in:** running both rules fresh in one driver let the Manhattan column
  reproduce `ablation_parity3.json` exactly — a free guard that the harness did not drift between Stage 3
  and here.
- **AWS infra gotcha (candidate for the `00` commons):** GNU `nproc` **honors `OMP_NUM_THREADS`**. The house
  userdata sets `OMP_NUM_THREADS=1` (one BLAS thread per worker) *before* `--nproc $(nproc)`, so bare
  `nproc` returns **1** and the sweep runs serially. Use **`nproc --all`** (installed CPUs, ignores
  `OMP_NUM_THREADS`). This is latent in siblings 03/04/05 — their longer (6 h) watchdogs hide it; our 1 h
  watchdog made it fatal. Fixed in `infra/userdata.sh` with a regression guard in `tests/test_infra.py`.
- **Spot capacity:** `c6i.8xlarge` spot was unavailable (`instance-terminated-no-capacity`) in us-east-1 at
  run time; the run completed on `--on-demand` (~120 s wall-clock at 32 vCPU, ~$0.45).

## What this licenses next

- The audit axis (Verdicts #1/#3) and the budget axis (Verdict #2) are now **jointly mapped**: same budget,
  either co-location. The remaining open thread is the **read-noise-amplification** hypothesis under *noisy
  training relaxations* (above) — the one place the two rules could still diverge — which needs a deliberate
  departure from the clean-training convention.
- The Stage-3.x ν→0 pulse co-design sweep remains the other deferred follow-up.
