# Stage 5 — Read-noise amplification under noisy training relaxations (design spec)

**Date:** 2026-06-21
**Status:** design (pre-registered)
**Project:** `02-memristive-crossbar`
**Depends on:** Verdict #1 (Manhattan PASS), Verdict #2 (binder = quantization), Verdict #3 (coupled =
Manhattan on the default device), Stage 4.x (budget is rule-independent across the clean-training budget).

---

## 1. The open question (pre-registered)

Every prior verdict shares one convention: **training relaxations are clean** — read noise (`cfg.sigma_read`)
enters only `evaluate_separation`, never the forward/free/nudged solves that compute the weight update.
The Stage-4.x findings flagged the single place the two rules could still diverge:

> The a-priori concern that a contrastive difference of two physical reads would amplify read noise
> (∝ σ/β) is **untested here** and remains future work: it would require injecting read noise into the
> free/nudged relaxations themselves (a change to the clean-training convention).

This stage makes exactly that change, **for both rules**, and asks:

**Does the fully co-located coupled rule become more fragile to read noise than the half-co-located
Manhattan rule when the noise corrupts the training relaxations — and if so, is the β mechanism the cause?**

This is the highest-information experiment left in `02`: it is the one test in the whole audit that could
produce a **divergence** (a place where who-computes-the-update is *not* free) rather than another match.
Outcome is **recorded, not asserted**; both outcomes (CONFIRMED / REFUTED) are real results, pre-registered
in §6.

**Audit (unchanged):** Manhattan `error_site=off_array_cpu`; coupled `error_site=on_array_local`;
`increment_site=physical_pulse` for both.

---

## 2. What changes, and what is deliberately held fixed

- **New knob `train_sigma` (default 0.0).** The read noise injected into the *training* relaxations,
  scaled by the conductance span exactly like `read_conductance`. At `train_sigma=0` the training path is
  byte-identical to the clean rules, so **every prior result reproduces** (built-in consistency anchor;
  see §4.6 and the test plan).
- **Eval is held identical** to all prior verdicts: `evaluate_separation` uses `cfg` (`sigma_read=0.01`,
  64 reads, PASS at SNR ≥ 3). The eval floor is therefore **constant across the whole sweep** — the only
  variable that moves is `train_sigma`. This isolates "read noise in the *update*" from "read noise in the
  *measurement of the learned config*" (which Stage 3/4.x already mapped, eval-only).
- **The two-read asymmetry is preserved, not corrected.** The coupled rule performs **two independent
  physical relaxations** per step (free + nudged), so it draws **two independent noisy reads**. The
  Manhattan rule performs **one forward read** per step, so it draws **one**. This is genuine device
  physics (eqprop needs two measurements; the sign rule needs one) and is part of the hypothesis, not a
  rigged disadvantage. Stated explicitly so it is not mistaken for a bug.
- **Read noise corrupts the measurement, not the state.** Each step reads `g_read = g + train_sigma·span·η`
  (η ~ N(0,1), clipped to bounds) for the *solve*, but the programming pulse is applied to the **true** `g`.
  Read noise is a measurement uncertainty; it does not change the stored conductance.
- **The pulse scheme is held at sign for the head-to-head** (both rules), so the comparison isolates
  read-noise-in-training rather than pulse magnitude. The magnitude-pulse variant (Effect B, §3) is a
  *separate, coupled-only mechanism probe*, clearly partitioned in the findings.

---

## 3. The two effects we isolate

### Effect A — sign-SNR degradation (sign pulse, both rules)

Both rules ultimately apply a **sign pulse**: Manhattan uses `sign(grad)`; `coupled_step` uses
`sign(dg)` where `dg = _SIGMA · Σ(sⁿ − sᶠ)/β`. Because the sign discards positive multipliers, the literal
`1/β` magnitude factor is **invisible** to the sign-pulse update. The surviving mechanism is different and
*does* favor the hypothesis:

- The **clean** contrastive signal per edge scales with the nudge: `Δs_clean ≈ β · (∂-like gradient term)`
  (small-β linear response — the regime where `Δs/β → −∂E/∂g`).
- The **read noise** on `Δs = s(dVⁿ) − s(dVᶠ)` comes from **two independent** noisy reads, so it is
  ~σ-scale **independent of β**.
- Therefore the per-edge **sign SNR ∝ β·grad / σ** for coupled, versus **∝ grad / σ** for Manhattan
  (one read, no β factor).

**Prediction:** coupled's first-foreclosure cliff in `train_sigma` sits at roughly **β-times-lower** σ than
Manhattan's, and the coupled cliff **moves with β** (smaller β → lower cliff). Tested by the head-to-head
σ sweep at default β, plus the coupled σ×β grid.

### Effect B — literal σ/β magnitude amplification (magnitude pulse, coupled only)

A **variable-amplitude** pulse `Δg ∝ (sⁿ − sᶠ)/β` makes the `1/β` real. To prevent the confound "magnitude
rule just takes bigger steps," the per-edge magnitudes are **mean-normalized with a 3× cap**:

```
mag_i = clip( |dg_i| / mean_j|dg_j| , 0, 3 )      # mean step == sign rule's step; only the shape differs
```

so the magnitude rule's *average* programmed step equals the sign rule's; only the per-edge *distribution*
of step sizes carries the extra magnitude information. This isolates "magnitude information vs sign
information" from "larger learning rate." No learning rate to tune. Exercised on a coupled-only σ
(and σ×β) sweep; compared head-to-head against the sign-pulse coupled rule.

---

## 4. Architecture

### 4.1 New module `readnoise.py`

Composes existing, verified primitives. **`manhattan.py` and `coupled.py` are NOT edited** (the clean-training
convention modules stay byte-identical — this is itself the strongest statement that the new path is
default-off). Imports: `from manhattan import init_conductances, evaluate_separation, monolithic_grad`;
`from coupled import free_voltages, nudged_solve, _SIGMA`; `from memristor import apply_pulse, apply_drift,
DeviceConfig`; `from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent, forward`;
`from task import parity3_data, separation, verdict`.

### 4.2 `noisy_read(g, sigma, cfg, rng)`

```
g_read = g + sigma·span·rng.normal(size=g.shape)   # span = g_max - g_min
return clip(g_read, g_min, g_max)
```

A read-noise draw with an **explicit** σ (the training σ), independent of `cfg.sigma_read` (the eval σ), so
the two noise channels never alias. `sigma<=0` returns a clean copy.

### 4.3 `manhattan_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target, train_sigma)`

One physical read for the off-array gradient; sign pulse on the **true** `g`:

```
g_meas = noisy_read(g, train_sigma, cfg, rng)         # one forward read (the physical activation)
grad   = monolithic_grad(topo, g_meas, X, y, phi, dphi, V_drive, target)
sign   = np.sign(grad)
# pot = sign<0, dep = sign>0; apply_pulse(g[pot], +1, cfg, rng), apply_pulse(g[dep], -1, cfg, rng)
audit  = {"rule":"manhattan_sign", "error_site":"off_array_cpu", "increment_site":"physical_pulse"}
```

(Matches `manhattan.manhattan_step` exactly when `train_sigma=0`.)

### 4.4 `coupled_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta, target, train_sigma, mode)`

Two **independent** physical reads (free + nudged); `mode ∈ {"sign","magnitude"}`:

```
g_free  = noisy_read(g, train_sigma, cfg, rng)        # read #1
g_nudge = noisy_read(g, train_sigma, cfg, rng)        # read #2 (independent)
Vf = free_voltages(topo, g_free,  X, phi, dphi, V_drive)
Vn = nudged_solve (topo, g_nudge, X, y, phi, dphi, V_drive, beta, target, Vf=Vf)   # err uses noisy Vf
dg = zeros(n_params)
for (a,b,idx) in topo.param_edges:
    dg[idx] = _SIGMA * sum( s_fn(Vn[:,a]-Vn[:,b]) - s_fn(Vf[:,a]-Vf[:,b]) ) / beta
s = np.sign(dg)
if mode == "sign":
    apply_pulse(g[pot], +1, cfg, rng);   apply_pulse(g[dep], -1, cfg, rng)
elif mode == "magnitude":
    mag = clip(|dg| / mean(|dg|), 0, 3)                # mean-normalized, cap 3 (§3 Effect B)
    apply_pulse(g[pot], +1, cfg, rng, scale=mag[pot]); apply_pulse(g[dep], -1, cfg, rng, scale=mag[dep])
audit = {"rule":"coupled_learning"+("_mag" if mode=="magnitude" else ""),
         "error_site":"on_array_local", "increment_site":"physical_pulse"}
```

Notes: the solve over `g_free`/`g_nudge` (noisy) but the pulse hits the **true** `g`. `mean(|dg|)` guards a
zero denominator (fall back to all-ones scale if the mean is ~0). At `train_sigma=0` and `mode="sign"`,
this reproduces `coupled.coupled_step` exactly.

### 4.5 `apply_pulse` gains a backward-compatible `scale=1.0` (the only edit to a verified module)

In `memristor.py`:

```
def apply_pulse(g, sign, cfg, rng, scale=1.0):
    ...
    dG = cfg.dG0 * scale * (1.0 - G)**cfg.nonlin     # potentiation
    dG = -cfg.dG0 * scale * cfg.asym * G**cfg.nonlin # depression
    # write noise term UNCHANGED: sigma_write·dG0·normal  (amplitude-independent pulse jitter — stated choice)
    ...
```

`scale` is a scalar or a per-element array broadcast over `g`. **`scale=1.0` reproduces today's behavior
bit-for-bit** (guarded by a reproduction test). Write noise is deliberately **not** scaled by `scale`
(cycle-to-cycle write jitter is a property of issuing a pulse, not of its amplitude) — a modeling choice
recorded here so it is not mistaken for an oversight.

### 4.6 `train_manhattan_noisy` / `train_coupled_noisy`

Mirror `manhattan.train` / `coupled.train_coupled` (full-batch, best-so-far + final-state separation,
drift + clip each epoch) but call the `*_step_noisy` functions. **Eval is unchanged**: `evaluate_separation`
with `cfg` (clean-eval convention). Result keys mirror the existing trains so the sweep treats all rows
uniformly. At `train_sigma=0` they reproduce the clean trains' numbers (anchor).

### 4.7 Pure-unit parallel pattern (Windows-spawn-safe, bit-identical to serial)

As in `coupled_ablation.py`: each unit is a pure function of **primitives only** (picklable), rebuilds
`topo`/`X,y`/`phi`/`s_fn`/`cfg` from those primitives, owns a constant-seed eval RNG, and dispatches on
`(rule, mode)`. `multiprocessing.Pool(nproc).map` reproduces serial numbers bit-for-bit; a test asserts
`nproc=2 == nproc=1`.

### 4.8 `run_readnoise(...)` and the work-list

```
run_readnoise(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3,
              sigmas=DEFAULT_SIGMAS, betas=DEFAULT_BETAS, nproc=1) -> dict
```

Builds one flat work-list of pure units:

1. **Head-to-head** — for each σ in `sigmas`: `{manhattan, sign}` and `{coupled, sign}` at default β.
2. **Coupled σ×β grid** — for each (σ, β) in `sigmas × betas`: `{coupled, sign}`.
3. **Magnitude probe** — for each σ in `sigmas` (at default β): `{coupled, magnitude}`; plus the σ×β grid
   for `{coupled, magnitude}` (Effect B under varying β).

Reassembles into `{"H","a","n_epochs","n_seeds","beta","sigmas","betas",
"head_to_head":{rule:[rows]}, "grid":{mode:[[rows]]}, "magnitude":{...}, "audit":{...}}`. Each row is
`{"train_sigma","beta","mode","sep_mean","sep_per_seed","frac_pass","final_mean","audit"}`.

### 4.9 Tables

- `cliff_table(result)` → first-foreclosure (frac_pass < 0.5) `train_sigma` for `{manhattan-sign,
  coupled-sign, coupled-magnitude}` at default β, with the **ratio** coupled/Manhattan (the headline number;
  ≈1 → REFUTED, ≪1 → CONFIRMED).
- `beta_scaling_table(result)` → coupled-sign cliff `train_sigma` as a function of β (Effect A: does the
  cliff track β?).
- `mode_table(result)` → coupled sign vs magnitude cliff at default β across σ (Effect B).

### 4.10 `main(argv=None)` / CLI

`--nproc`, `--out` (default `readnoise_parity3.json`), `--epochs`, `--seeds`, `--quick`
(`_QUICK = {sigmas:[0.0,0.1], betas:[0.05,0.1]}`, a few seeds — a smoke that exercises all three blocks).

---

## 5. Parameters (defaults)

`H=8, a_base=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3`, default `DeviceConfig`.
`DEFAULT_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]` (training read-noise fraction of span).
`DEFAULT_BETAS  = [0.02, 0.05, 0.1, 0.2, 0.5]`.

---

## 6. Pre-registered outcomes

| Observed pattern | Verdict | Meaning |
|---|---|---|
| coupled-sign cliff **< Manhattan cliff** AND coupled cliff **tracks β** (smaller β → lower cliff) | **CONFIRMED** | On-array learning *is* more read-noise-fragile, by the β/σ sign-SNR mechanism. **First divergence in the audit** — co-location is *not* free under noisy training. |
| cliffs **match** AND coupled cliff **β-flat** | **REFUTED** | Budget stays rule-independent even under noisy training; Verdict #3's "flip is free" extends here. |
| magnitude-pulse coupled **worse than** sign-pulse coupled, worsening as β→0 | corroborates Effect B | The literal σ/β magnitude amplification is real and is what the sign pulse was masking. |
| magnitude ≈ sign | Effect B null | Magnitude information adds nothing on parity-3; the sign pulse loses nothing here. |

All four rows are reportable. The headline is the head-to-head cliff ratio + the β-tracking of the coupled
cliff.

---

## 7. Compute

Reuse the Stage-4.x `infra/` house pattern (spot/on-demand EC2, `numpy+scipy`, 30 s S3 log streamer, watchdog,
self-terminate). Changes: `userdata.sh` runs `python3 readnoise.py --nproc $(nproc --all) --out
readnoise_parity3.json` (keep `nproc --all` — the OMP gotcha); `launch_study.py` `MODULES` adds `readnoise.py`
and keeps the existing import closure (`coupled.py, manhattan.py, ceilings.py, crossbar.py, solver.py,
jacobian.py, memristor.py, task.py, periphery.py`); S3 out key → `readnoise_parity3.json`. Grid is ≈ the
Stage-4.x size (~120 s at 32 vCPU, ~$0.45). Smoke `--quick` locally first.

---

## 8. Deliverables

- `readnoise.py` (driver + rule variants + tables + CLI)
- `tests/test_readnoise.py`
- one edit: `memristor.apply_pulse(scale=1.0)` (+ reproduction test in `tests/test_memristor.py`)
- `infra/userdata.sh` + `infra/launch_study.py` updates (+ `tests/test_infra.py` guard for the new script/out)
- `readnoise_parity3.json` (the recorded artifact)
- `docs/superpowers/findings/2026-06-21-stage5-readnoise-amplification-findings.md` (Observed/Interpretation split)
- `CLAUDE.md` status update

---

## 9. Caveats / out of scope

1. **parity-3 only**, default device, `a=0.4`, β grid centered on the Verdict-#3 default 0.1.
2. **The two-read asymmetry is intrinsic** (coupled reads twice, Manhattan once) — it is a faithful part of
   the physics, but it means the comparison bundles "two noisy reads vs one" with "contrastive vs sign." The
   β-tracking of the coupled cliff is what attributes the effect to the β mechanism specifically.
3. **Magnitude pulse is mean-normalized** (cap 3×), so it is a *controlled* magnitude probe, not literal
   eqprop hardware (which would use a tuned learning rate). Stated as a mechanism demonstration only.
4. **Eval stays clean-convention** (`cfg.sigma_read`); this study changes *training* noise only.
5. **β untuned** beyond the grid; best-so-far separation (final-state tracks it, as in all prior stages).
6. No new device physics — `train_sigma` reuses the `read_conductance` span-scaling; `scale` reuses the
   `apply_pulse` non-idealities.

---

## 10. Errata watch

Two spec errata were found mid-build in Stage 4 (the nudge must be a current-injection differential pair;
the local quantity is the co-content, not the power). This stage reuses those corrected primitives verbatim
(`nudged_solve`, `make_cocontent`), so no new derivation is introduced — the only new physics is the two
noisy-read draws and the mean-normalized magnitude pulse, both elementary. Any discrepancy found in build is
recorded here and the code is the source of truth.
