# Stage 4.x — Coupled-column non-ideality ablation (design spec)

**Date:** 2026-06-20
**Status:** Design — approved, pending spec review.
**Builds on:** Verdict #2 (`ablation.py`, Stage-3 non-ideality budget; binding non-ideality = conductance
quantization) and Verdict #3 (`coupled.py`, the fully co-located coupled-learning / eqprop rule).
**Deliverable:** a head-to-head per-gate ablation of the **fully-local coupled rule** against the
**half-co-located Manhattan rule**, plus the first AWS infra in this repo to run it at scale.

---

## 1. Motivation and the pre-registered question

Verdict #2 established that for the **half co-located** Manhattan rule (`error_site=off_array_cpu`), the
device non-ideality that binds parity-3 learning is **conductance quantization** (foreclosure at ≤16
levels per Stage-3.x), then retention drift and read noise; write noise is benign/helpful.

Verdict #3 established that the **fully co-located** coupled rule (`error_site=on_array_local`; the update
is a local per-edge co-content difference of a free and a current-injection-nudged relaxation, no CPU
gradient) learns parity-3 at `frac_pass=1.00` on the **default device**, matching Manhattan.

Stage 4 deliberately deferred the question this spec addresses:

> **Pre-registered question.** Does the fully-local coupled rule bind on the *same* non-ideality as
> Manhattan (conductance quantization, at the same cliff) — or does deriving the weight update from a
> *small contrastive difference of two physical relaxations* shift **which** non-ideality binds and
> **where**?

This is the scientifically richest follow-up because it is exactly where Verdicts #2 and #3 intersect:
the audit axis (who computes the update) crossed with the non-ideality budget (which device limit binds).
A finding either way is publishable as *recorded, not asserted*:
- **Same binder, same cliff** → the co-location flip is "free" not just on the default device but across
  the whole budget; the binding constraint is a property of the *substrate*, not the *rule*.
- **Different binder, or earlier cliff** → co-located learning carries a distinct hardware cost; the
  local contrastive signal is more fragile to some specific non-ideality. That cost is the headline.

### 1.1 A priori expectation (stated, not assumed)

The coupled update is `Δg ∝ (1/β)·Σ[ s(ΔVᴺ) − s(ΔVᶠ) ]`, a difference of two co-contents from relaxations
that differ by `O(β)`. Any non-ideality that corrupts the **programming** of `g` (quantization, write
noise, asymmetry, programming-nonlinearity, drift) acts on the *same* device path as Manhattan — both
rules call `apply_pulse`/`apply_drift` identically — so a priori the *programming* non-idealities
(quantization included) are expected to bind **similarly**. The honest expectation is therefore "quantization
still binds, plausibly at a similar cliff." The experiment exists to confirm or refute that, and to surface
any axis where the contrastive rule diverges. We do **not** pre-commit to a direction.

---

## 2. Scope, and one honest limitation

### 2.1 In scope
The **full 8-axis** Stage-3 sweep set, run for **both** rules at matched conditions, plus the leave-one-out
subtractive table at the Stage-3 calibrated-hard baseline. Both columns run **fresh** in one driver (the
Manhattan column is expected to reproduce `ablation_parity3.json` — a built-in consistency check).

### 2.2 Out of scope (and why)
- **`phi_vs_neuron` and `jacobian_ceiling`** (Stage-3-specific): the tiled-net learnability question and the
  representability ceiling are already answered (Verdict #2); not re-run here.
- **Noisy training relaxations.** The "contrastive difference amplifies read noise ∝ σ_read/β" mechanism
  would require injecting read noise into the *free and nudged relaxations themselves*. Today both rules
  train on **clean** reads (read noise enters only at evaluation). Changing that would re-open the
  clean-training convention for *both* Verdicts #1–#3 and is a larger, separate study. **Noted as future
  work; explicitly not done here.**

### 2.3 The one axis that is not a like-for-like training comparison
Of the 8 axes, **seven enter the training dynamics** for both rules (quantization, asymmetry, write noise,
drift, programming-nonlinearity `ν`, on/off ratio, and `a` — all via `apply_pulse`/`apply_drift` or the
forward solve). **`sigma_read` is evaluation-only** — it enters `evaluate_separation` (noisy readout),
not the relaxations. So on the `sigma_read` axis the head-to-head compares the **read-noise robustness of
each rule's learned conductance configuration**, not corruption of the training signal. This is a real and
fair comparison, but it is a *different kind* of comparison than the other seven axes. **The findings doc
must state this explicitly and must not narrate a "read noise binds the coupled rule differently" story
from this axis.**

---

## 3. Architecture

### 3.1 New module `coupled_ablation.py`

House pattern (small module, functions return numbers/arrays, `main()` prints a table + dumps JSON), with
a headless CLI (mirrors the infra-enabled siblings `04/sweep.py`, `05/headline_study.py`). **`ablation.py`
is imported, never edited** — it is the Verdict #2 artifact.

Reused from `ablation.py` (rule-agnostic, unchanged):
- `apply_axis(axis, value, base_cfg, a_base)` → `(cfg, phi, dphi)`.
- `_GATES`, `_DEFAULT_SWEEPS`, `_DEFAULT_HARD`, `_ONOFF_FLOOR`.

Reused from `manhattan.py`:
- `_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, ...)` — the Manhattan per-config evaluator;
  returns `{sep_mean, sep_per_seed, final_mean, frac_pass, audit}`.

Reused from `coupled.py`:
- `train_coupled`, `make_cocontent`, `evaluate_separation` (via manhattan), `verdict` (via task).

**New functions:**

```
_coupled_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn, beta=0.1, target=0.3)
    # Coupled-rule analogue of manhattan._sweep. SAME return keys
    # {sep_mean, sep_per_seed, final_mean, frac_pass, audit}. Fresh internal RNG (constant seed)
    # so the call is a pure function of its inputs (determinism + safe parallelism).
    # Internally: for s in seeds: res = train_coupled(..., seed=s, s_fn=s_fn, beta=beta);
    #             sep, floor = evaluate_separation(...); count verdict==PASS.

_unit_result(rule, axis, value, H, a_base, V_drive, n_epochs, seeds, beta, target, base_cfg_kw)
    # THE PARALLEL UNIT. Pure function of PRIMITIVES ONLY (picklable; Windows-spawn-safe).
    # Rebuilds topo=build_full_diff(H), X,y=parity3_data(), base_cfg=DeviceConfig(**base_cfg_kw),
    # then (cfg, phi, dphi) = apply_axis(axis, value, base_cfg, a_base).
    # s_fn: on axis=='a' -> make_cocontent(value); else make_cocontent(a_base).
    # Dispatch: rule=='manhattan' -> _sweep(...); rule=='coupled' -> _coupled_sweep(..., s_fn, beta).
    # Returns {"rule","axis","value", **sweep_result}.

run_ablation(H=8, a_base=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1,
             sweep_specs=None, hard_cfg=None, nproc=1)
    # Build the flat work-list: for rule in (manhattan, coupled): for axis,vals in sweep_specs:
    #     for v in vals: unit(rule, axis, v). PLUS the subtractive leave-one-out rows for both rules.
    # Execute: nproc==1 -> serial map; nproc>1 -> multiprocessing.Pool(nproc).map (bit-identical).
    # Reassemble into nested {sweeps:{manhattan:{axis:[rows]}, coupled:{...}}, subtractive:{...}}.
    # Attach per-rule audit records. Return the full result dict (recorded, not asserted).

cliff_table(result)        # derive per-axis first-foreclosure (frac_pass<0.5) for each rule + a
                           # "same binder?" boolean. Pure post-processing of the result dict.

main()                     # argparse: --nproc, --out (default coupled_ablation_parity3.json),
                           # --quick (few axes/seeds/epochs for a fast local smoke), --epochs, --seeds.
                           # Print the cliff-comparison + subtractive tables; dump JSON.
```

### 3.2 The subtractive table for both rules

The Stage-3 `subtractive_table` calls `manhattan._sweep` directly (Manhattan-hardcoded). Rather than edit
it, `coupled_ablation.py` builds its leave-one-out rows from the same `_unit_result` machinery: the
"hard baseline" and each "hard − gate" config are expressed as `base_cfg_kw` dicts and run through
`_unit_result` with a sentinel `axis` that means "use base_cfg as-is" (e.g. `axis='_identity'`,
`apply_axis` extended is NOT needed — the unit handles `_identity` by skipping `apply_axis` and using
`base_cfg` directly with `phi,dphi=make_read_nonlinearity(a_base)`). This keeps `ablation.py` untouched and
keeps every run on the one pure-unit code path.

### 3.3 Data flow

```
parity3_data ─┐
build_full_diff(H) ─┤
              ▼
   [flat work-list of pure units] ──Pool(nproc)──▶ [unit results]
              │                                          │
   apply_axis / make_cocontent                  _sweep / _coupled_sweep
   (per unit, from primitives)                  (train / train_coupled → evaluate_separation → verdict)
              │                                          │
              └───────────── reassemble ────────────────┘
                                  ▼
              {sweeps, subtractive, audit}  →  cliff_table  →  print + dump JSON
```

### 3.4 Determinism and parallelism contract

- Each unit constructs a **fresh** `np.random.default_rng(<constant>)` inside `_sweep`/`_coupled_sweep`
  (as the existing `_sweep` already does with `12345`). No RNG state crosses units. Therefore
  `Pool.map` over the work-list returns **the same numbers as a serial run**, in any order. The
  reassembly is by `(rule, axis, value)` key, not by completion order.
- The unit takes **primitives only** (`rule, axis, value, H, a_base, V_drive, n_epochs, tuple(seeds),
  beta, target, base_cfg_kw`). No `topo`, no callables, no `DeviceConfig` instance crosses the process
  boundary → picklable under Windows `spawn`. The worker is a **top-level** function. `main()` is guarded
  by `if __name__ == "__main__":`.
- `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` on the instance (userdata) so BLAS threads do
  not oversubscribe the process pool. (Locally, optional.)

---

## 4. AWS infrastructure (`infra/`)

First AWS infra in `02`. **Ported from the 05-chemical-reaction-network house pattern** (numpy+scipy +
live S3 streamer + cleanup trap + watchdog), which itself ports from 03/self-assembly. Shared resources are
reused **by user authorization** (verified accessible from this account, <account-id>):

| resource | value |
|---|---|
| AMI | `resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64` |
| key pair | `3body-compute2` (debug SSH only; workflow is fire-and-forget) |
| security group | `sg-01db2d9932427a00a` |
| IAM instance profile | `3body-profile` (grants the instance S3 access) |
| S3 bucket | `3body-compute-290318` |
| **prefix (new, ours)** | **`memristive-crossbar`** |
| instance type | `c6i.8xlarge` (32 vCPU, compute-optimized; CPU-bound numpy/scipy) |
| market | spot (default), `--on-demand` available |

### 4.1 `infra/launch_study.py`
Adapted from `05/infra/launch_study.py`. `--upload` syncs the curated `MODULES` flat to
`s3://3body-compute-290318/memristive-crossbar/code/`; `--dry-run` prints the plan and calls no AWS;
default launches one spot instance with base64 user-data, `Name` tag
`memristive-crossbar-coupled-column-ablation`, `--instance-initiated-shutdown-behavior terminate`. Prints
the instance id + watch/result commands.

`MODULES` (the full import chain — verified by a test):
```
coupled_ablation.py, coupled.py, ablation.py, manhattan.py, ceilings.py,
crossbar.py, solver.py, jacobian.py, memristor.py, task.py, periphery.py
```

### 4.2 `infra/userdata.sh`
Adapted from `05/infra/userdata.sh`:
- `exec > /var/log/cc-ablation.log 2>&1`; `set -x`.
- hard watchdog `( sleep 3600; shutdown -h now ) &` (the job finishes in minutes on 32 cores; 1 h is margin).
- `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.
- `cleanup()` trap on EXIT: upload partial `coupled_ablation_parity3.json` (if any) + the log to
  `s3://…/memristive-crossbar/out/`, then `shutdown -h now`.
- 30 s background streamer: copy the log (+ partial JSON if present) to S3 for live observability.
- `dnf install -y python3-pip`; `pip3 install numpy scipy`.
- pull `s3://…/memristive-crossbar/code/` → `/opt/ccab`; run
  `python3 coupled_ablation.py --nproc $(nproc) --out coupled_ablation_parity3.json`; upload result.

### 4.3 `tests/test_infra.py`
Mirror `04/tests/test_infra.py` (no AWS calls in tests):
- `MODULES` all exist on disk **and** cover the import chain (no module the driver imports is missing).
- `PREFIX == "memristive-crossbar"`.
- `launch_study.py --dry-run` exits 0, prints `DRY RUN`, makes no network call.
- `userdata.sh` installs `scipy`, sets `OMP_NUM_THREADS`, runs `coupled_ablation.py`, names
  `coupled_ablation_parity3.json`, contains the self-terminate (`shutdown -h now`) + watchdog.

---

## 5. Test plan (mechanics + low-bar smoke; outcomes recorded, not asserted)

`tests/test_coupled_ablation.py`:
1. **`_coupled_sweep` shape** — returns the same keys as `manhattan._sweep`
   (`sep_mean, sep_per_seed, final_mean, frac_pass, audit`); `audit.error_site == "on_array_local"`.
2. **`a`-axis rebuilds the co-content** — a unit on `axis='a'` at `value=0.2` uses `make_cocontent(0.2)`,
   not `make_cocontent(0.4)`; assert the coupled update / sweep differs from holding `s_fn` fixed (i.e. the
   co-content tracks the physics). Cheap: compare one `coupled_update` direction at the two `s_fn`.
3. **Determinism** — `_unit_result(...)` called twice returns identical numbers; `nproc=2` `run_ablation`
   on a tiny `sweep_specs` equals the `nproc=1` result (bit-identical parallelism).
4. **`apply_axis` purity** — running a unit does not mutate the caller's `base_cfg` / `DeviceConfig`.
5. **`_identity` subtractive unit** — a unit with `axis='_identity'` runs the `base_cfg` device as-is
   (used by the leave-one-out rows).
6. **`cliff_table`** — on a synthetic result dict with a known foreclosure, returns the right
   first-foreclosure value per rule and the correct `same_binder` boolean.
7. **`--quick` smoke** — `main()` in quick mode (few axes, 2 seeds, few epochs) runs end to end, writes a
   JSON with both rules present and the expected nested keys. **Low bar**: assert structure and that the
   default-device point is computed for both rules; do **not** assert any PASS/FORECLOSE verdict.

The Stage-3-style **outcome** (cliff comparison, the binding non-ideality per rule) is **measured and
dumped**, never asserted (portfolio convention; foreclosure is a valid result).

---

## 6. Workflow

1. Build + TDD locally (TDD per task; `python -m pytest` from project root).
2. `python coupled_ablation.py --quick` — fast local end-to-end smoke (seconds–minutes).
3. `python infra/launch_study.py --dry-run`, then `--upload`, then launch spot.
4. Watch `s3://3body-compute-290318/memristive-crossbar/out/run.log`; instance self-terminates.
5. `aws s3 cp s3://…/out/coupled_ablation_parity3.json .` into the repo root; commit the artifact.
6. Write `docs/superpowers/findings/2026-06-20-stage4x-coupled-column-ablation-findings.md`
   (Observed / Interpretation strictly separate; restate the §2.3 `sigma_read` caveat; every result carries
   its audit record).

---

## 7. File manifest

| file | status | purpose |
|---|---|---|
| `coupled_ablation.py` | new | both-rules ablation driver, parallel units, CLI |
| `tests/test_coupled_ablation.py` | new | mechanics + `--quick` smoke |
| `infra/launch_study.py` | new | spot launcher (`--upload`/`--dry-run`/`--on-demand`) |
| `infra/userdata.sh` | new | instance bootstrap: deps, run, stream, self-terminate |
| `tests/test_infra.py` | new | infra static checks (no AWS calls) |
| `coupled_ablation_parity3.json` | new (run artifact) | the recorded result |
| `ablation.py`, `coupled.py`, `manhattan.py`, … | **unchanged** | imported, not edited |

---

## 8. Verdict framing (recorded, not asserted)

The driver and findings will state, per axis:
- Manhattan first-foreclosure value vs coupled first-foreclosure value.
- Whether the **binding** non-ideality (the one that forecloses closest to ideal) is the **same** rule-to-rule.
- The audit record on every row: Manhattan `error_site=off_array_cpu`, coupled `error_site=on_array_local`;
  `increment_site=physical_pulse` for both.

No PASS/FORECLOSE is forced. If the coupled rule binds identically to Manhattan, that is the finding
("the budget is a substrate property, not a rule property"); if it diverges, the divergence is the finding.

---

## 9. Risks / mitigations

- **Windows-spawn pickling** — mitigated by primitives-only units + top-level worker + `__main__` guard;
  covered by the `nproc=2==nproc=1` test.
- **Determinism under parallelism** — mitigated by per-unit fresh constant-seed RNG (no shared state);
  covered by the same test.
- **Import chain missing on the instance** — mitigated by the `MODULES`-covers-imports test.
- **Runaway / orphaned instance cost** — mitigated three ways: job-end terminate, EXIT trap, 1 h watchdog;
  `--dry-run` gate before any launch; spot keeps cost to pennies.
- **Over-reading the `sigma_read` axis** — mitigated by the §2.3 caveat carried into code comments and the
  findings doc.
