# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

`02-memristive-crossbar` is one project in the **physical-learning-substrates** portfolio
(`../README.md`). The portfolio thesis: a learning substrate where *the signal being processed is the
same physical event that reshapes the processor* — compute and weight-update are co-located. The
**mandatory audit question for every learning result is "who computes the update?"** — physics
(on-array) or a CPU optimizer (off-array). State it explicitly; an offline optimizer finding good
weights is *representability*, not *learning*.

02's role is the **calibrated baseline**: a differential memristive crossbar with a hardware-friendly
in-situ learning rule, tested on **parity-3**. The headline experiment is whether the memristor's own
read-I–V nonlinearity is *enough* to learn parity-3 within realistic device limits, and **which device
non-ideality binds**.

The full design rationale, pre-registered verdicts, and staging are in
`docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md`. Read it before non-trivial work.
**Section 12 (Errata) records design assumptions that were found wrong during implementation — the code
is the source of truth where they conflict.**

## Commands

Python 3 + NumPy + SciPy + pytest. No build step, no package install, no other dependencies.

```bash
# Run the test suite — MUST be invoked from the project root with `python -m pytest`, NOT bare `pytest`.
# There is no conftest.py / pyproject.toml; tests import root modules directly (`import manhattan`),
# so the project root must be on sys.path. `python -m pytest` puts CWD on the path; bare `pytest` does
# not and will fail to import the modules under test.
python -m pytest                      # full suite (~45s; the Manhattan/ceilings tests dominate)
python -m pytest tests/test_task.py   # one module
python -m pytest tests/test_manhattan.py -q -k smoke   # one test by keyword

# Run the Stage-2 experiment driver (Verdict #1). Prints a table, writes manhattan_parity3.json.
python manhattan.py
```

Each source module `X.py` has a sibling `tests/test_X.py`. Drivers expose a `main()` that prints a
table and dumps JSON (house pattern).

## Architecture and data flow

The forward pass is literally *"the crossbar read IS the conductance-Laplacian solve."* Modules, in
dependency order:

- **`solver.py`** (vendored, verbatim) — `solve_batched`: a batched Newton Kirchhoff solve over a
  conductance graph, vectorized across all input patterns. Edges carry `g(ΔV) = w·phi(ΔV)`.
- **`crossbar.py`** — the differential topology. `build_full_diff(H)` builds **two independent positive
  subnetworks** sharing the inputs; the readout is `V_out = V[out⁺] − V[out⁻]`. Trainable params are
  the positive edge **conductances** `g`; the signed weight is the differential `g⁺ − g⁻`. The
  nonlinearity is the memristor's even read curvature `phi(u) = 1 + a·u²` from `make_read_nonlinearity(a)`
  (`a=0` ⇒ pure-Ohmic linear map, which provably cannot separate parity-3).
- **`jacobian.py`** (vendored, adapted) — `output_jacobian`: analytic `∂V_out/∂g` via the implicit
  function theorem, reusing the solve's factorization. Supplies the Manhattan rule's **off-array** error
  gradient.
- **`task.py`** (vendored) — `parity3_data` (8 patterns, ±1 encoding, `y = x1·x2·x3`),
  `separation` (TWO-SIDED — positive iff a threshold separates the classes in *either* polarity), and
  `verdict` (SNR = separation / read-noise floor; PASS ≥ 3, AMBIGUOUS 1–3, FORECLOSE < 1 or overlap).
- **`memristor.py`** — the genuine contribution: a compact `dg/dt` programming model whose
  non-idealities are **individually gateable** so the ablation can switch each off and recover an ideal
  device. `DeviceConfig` holds the gates; `IDEAL` is the all-gates-off device. `apply_pulse` does one
  potentiation/depression pulse; `read_conductance`/`apply_drift` model read noise and retention. Also
  includes a **VTEAM cross-check** (`vteam_pulse_train`) — a realism anchor only, *not* the training
  substrate.
- **`ceilings.py`** — `de_ceiling` (offline `differential_evolution` → representability ceiling) and
  `sgd_ceiling` (idealized tanh-MLP backprop → learnability ceiling).
- **`manhattan.py`** — the Manhattan / sign-rule in-situ learning loop + the experiment driver. One step:
  (1) physics forward read; (2) **off-array CPU** error gradient via `output_jacobian`, keeping only its
  **sign**; (3) one physical programming pulse per edge in the descent direction. Emits an **audit
  record** (`error_site=off_array_cpu`, `increment_site=physical_pulse`) — *half co-located*.

## Two facts that are easy to get wrong

1. **The differential net is an ODD function of the input** (`V_out(−x) = −V_out(x)`), because `phi` is
   even and ground is at 0 V. Therefore a task is two-sided-separable **only if its two classes are
   negation-images of each other**. Parity-3 satisfies this (negating all bits flips parity). **XOR /
   parity-2 with a fixed bit does NOT** — it places a negation pair in the same class, forcing
   `separation ≤ 0`, and is unlearnable here by construction. Smoke tests use a negation-antisymmetric
   task (`y = x1`), not XOR. Any new smoke/warm-up task must respect this symmetry.

2. **The DE "representability ceiling" under-converges** on the ~10·H-parameter space and has returned a
   value *below* the in-situ result (logically impossible for a true upper bound). Do not over-read it;
   representability is established directly by the in-situ rule finding a separating configuration. Stage
   3 should use a Jacobian gradient polish, not more DE budget.

## Project conventions (from `../README.md` and the spec)

- **Self-containment:** write only inside `02-memristive-crossbar\` (the lone exception: an *upward*
  contribution to the commons via the promotion-branch handoff — see "The commons"). Upstream `F:\science-projects\physical-learning-substrates\co-located-ionic-computing`
  is **read-only**; needed modules are **vendored** in with a provenance header (`solver.py`, `jacobian.py`,
  `task.py`). Do not import from `self-assembly` at runtime, and do not edit a vendored file to diverge
  silently — re-vendor instead. Do **not** touch sibling projects `03`–`05` (concurrent sessions); you
  *may* contribute upward to `00-shared-harness`, but only via the promotion-branch handoff (see "The
  commons" below), never by editing its `master`.
- **Record, don't assert, outcomes.** Tests assert *mechanics* + a low-bar smoke check only. The parity-3
  PASS/AMBIGUOUS/FORECLOSE verdict is measured and dumped by the driver, never asserted. **Foreclosure is
  a valid, cheap result** — document it, don't force a PASS.
- **Findings docs keep `Observed` and `Interpretation` strictly separate** (see
  `docs/superpowers/findings/`). Every learning result states who computed the update.
- **Status:** Stages 0–5 are complete. **Verdict #1 = PASS** (Manhattan in-situ rule learns parity-3,
  ~24× above the read-noise floor; `manhattan_parity3.json`). **Verdict #2** (Stage 3, the headline
  calibration result; `ablation.py` → `ablation_parity3.json`,
  `docs/superpowers/findings/2026-06-19-stage3-ablation-findings.md`): the **binding non-ideality is
  conductance quantization** (the 64-level foreclosure is a fixed-pulse/grid mismatch recoverable by a
  larger pulse — Stage 3.x, `docs/superpowers/findings/2026-06-19-stage3x-quantization-pulse-findings.md`;
  and **ν→0 pulse co-design relaxes the resolution wall from ~6-bit (64 levels) to ~4-bit (16 levels)** —
  `quantization_pulse.py` → `quantization_pulse_parity3.json`,
  `docs/superpowers/findings/2026-06-21-stage3x-nu-codesign-findings.md` — leaving a hard *placement* floor
  at ~3-bit/8 levels that no pulse shape clears: a flatter update keeps the effective step `dG0·(0.5)^ν`
  above the grid step at coarser grids, escaping snap-back freezing), then drift and read noise; write noise is
  benign/helpful and dynamic range tolerant. The device's own read-nonlinearity **suffices at `a ≥ 0.2`**;
  the explicit **tiled periphery-neuron net** (`periphery.py` + `crossbar.build_tiled_periphery`) adds
  representability but **not** in-situ learnability under the Manhattan rule. The DE ceiling is replaced by
  a self-consistent L-BFGS **`jacobian_ceiling`** (= 0.40). **Verdict #3** (Stage 4, the audit bracket;
  `coupled.py` → `coupled_parity3.json`, `docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`):
  the **fully co-located** coupled-learning / eqprop rule (free + nudged Kirchhoff relaxations, a local
  per-edge **co-content** update via a **current-injection** nudge — `coupled.solve_inject` +
  `crossbar.make_cocontent`; **no CPU gradient**) **learns parity-3 at `frac_pass=1.00`**, matching the
  half-co-located Manhattan baseline (sep 0.092 vs 0.083) at matched H/device/epochs/task — the half→full
  co-location flip (`error_site` `off_array_cpu`→`on_array_local`) is free on parity-3 at the default
  device. The local update recovers `−∂E/∂g` at cosine 0.99+. **Two spec errata were found and corrected
  during build** (the nudge must be a current-injection *differential* pair, not conductance-to-rail; the
  local quantity is the **co-content** `∫phi·v dv`, not the power `phi·v²`) — see the spec §2.2/§2.3 errata.
  **Stage 4.x** (the coupled-column non-ideality ablation; `coupled_ablation.py` → `coupled_ablation_parity3.json`,
  `docs/superpowers/findings/2026-06-20-stage4x-coupled-column-ablation-findings.md`; first AWS infra in
  `infra/`): a head-to-head per-gate ablation of both rules answers the Verdict-#3 follow-up — **the
  device-non-ideality budget is a property of the substrate, not the learning rule.** Conductance
  quantization binds *both* the coupled and Manhattan rules at ≤64 levels; all other cliffs match (drift
  ~0.005–0.01, read noise ~0.05, `a≥0.2`; write noise benign/helpful), 7/8 axes identical (the 8th, drift,
  is a single-point threshold straddle within seed noise). The leave-one-out confirms quantization is the
  dominant binder for both. So the half→full co-location flip is free **across the whole budget**, not just
  the default device; a coupled-learning chip and a Manhattan chip want the same device improvements. The
  Manhattan column reproduces `ablation_parity3.json` exactly (built-in harness consistency check).
  **Stage 5 / Verdict #4 — the audit's first DIVERGENCE** (read-noise amplification under *noisy training
  relaxations*; `readnoise.py` → `readnoise_parity3.json`,
  `docs/superpowers/findings/2026-06-21-stage5-readnoise-amplification-findings.md`): the **first study to
  depart from the clean-training convention** — read noise is injected into the *training* relaxations
  (default-off `train_sigma`; `train_sigma=0` reproduces Verdicts #1–#3 bit-for-bit, the consistency anchor,
  enforced by tests and confirmed on production numbers). The fully-co-located coupled rule forecloses at
  **~10× lower** training read noise than the half-co-located Manhattan rule (cliff **0.01 vs 0.10** at
  default β; coupled is a *hard wall* — passes only at exactly σ=0, collapses to the floor at σ=0.01, while
  Manhattan degrades gracefully and small training noise even mildly *helps* it). Mechanism: the on-array
  update is a **difference of two independent physical reads** (catastrophically read-noise-sensitive); the
  off-array update is the **sign of one full-magnitude gradient** (robust). So **the half→full co-location
  flip is FREE under clean training (Verdicts #3 / 4.x) but COSTLY under noisy training** — the one place
  *who computes the update* is decisive. The only edit to a verified module was a backward-compatible
  `apply_pulse(scale=…)` for the mean-normalized **magnitude-pulse** variant (Effect B: doubles *clean*
  separation 0.185 vs 0.092). `readnoise.py` **composes** the verified rules (`manhattan.py`/`coupled.py`
  byte-unchanged). **Stage 5.x — finer-σ resolution** (`readnoise.py --sigmas … --betas …` → `readnoise_fine_parity3.json`,
  `docs/superpowers/findings/2026-06-21-stage5x-finer-sigma-findings.md`; Stage 5's σ grid floored at 0.01,
  hiding the mechanism): with a log grid down to 1e-5, **both pre-registered effects CONFIRM** — the coupled
  cliff **tracks β** (tolerance ∝ β, saturating ~β=0.5: the β/σ sign-SNR rescue is real) and the **magnitude
  pulse is ~3× more read-noise robust** than sign (Stage 5's "10×" and "magnitude null" were grid-floor
  artifacts; the **true divergence at default β is ~10⁴×**). **Decisive practical verdict:** even the
  best-case coupled tolerance (~1e-4, β=1.0 + magnitude) is **~100× below realistic device read noise
  (`cfg.sigma_read`=1e-2)**, and read-averaging can't close it (needs K~10⁴ reads/relaxation) — so **on-array
  contrastive learning is FORECLOSED in practice on this substrate** (Verdict #4 sharpened from "costly" to
  "foreclosed under realistic training read noise"). Manhattan (off-array gradient sign, no read-difference)
  stays robust at 1% read noise. The `--sigmas`/`--betas` CLI flags were added for reproducible custom sweeps.
  **Both follow-up threads are now CLOSED:** (a) the read-noise question end-to-end (clean training: flip
  free; noisy training: flip **foreclosed** at realistic read noise — Stage 5/5.x); (b) the **ν→0 resolution
  co-design** (resolution wall relaxes ~6-bit→~4-bit, hard floor ~3-bit — see Verdict #2 above). So `02`'s
  two headline hardware constraints — conductance **resolution** (forgiving: pulse-shape-tunable to ~4-bit)
  and **(contrastive) read-path noise** (unforgiving: forecloses on-array contrastive learning) — are jointly
  mapped under co-design and move in *opposite* directions.
  **Infra note:** GNU `nproc` honors `OMP_NUM_THREADS` — `infra/userdata.sh`
  uses `nproc --all` (a gotcha latent in siblings 03/04/05; candidate for the `00` commons).
- **Process:** use the superpowers skills (`brainstorming` → `writing-plans` →
  `subagent-driven-development`/TDD → two-stage review), matched to stakes. Commit after a task's tests
  pass; **commit/push only when the user asks.** Co-author trailer:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## The commons — read at session start

`00` (`../00-shared-harness/`, repo `physical-learning-commons`) is the portfolio's shared **commons**:
it harvests cross-project lessons and advertises what each project should adopt. **Two directions:**
*down*, `00` advertises (it publishes `BULLETIN.md` and you port what's recommended — a pull model; the one
thing it writes into this repo is this pointer); *up*, you contribute reusable work to the commons via the
**promotion-branch handoff** below (the old "never touch `00`" rule is lifted for this).

**At session start, read:**
- `../00-shared-harness/BULLETIN.md` — what's newly available + the **Recommended adoptions** (find this
  project's entry, incl. the `Hardware — 02` note: a floating-gate FPAA as a cheaper conductance-array
  route than RRAM fab).
- `../00-shared-harness/synthesis/glossary.md` — shared vocabulary; use these terms.

**Check when relevant:** `../00-shared-harness/synthesis/verdict-registry.md` (portfolio scoreboard;
your Stage-2 PASS is logged as *half*-co-located), `lessons-ledger.md` (`audit-is-two-axis`,
`idealized-pass-is-not-realistic-pass`), and `hardware-paths.md`.

**Contribute up (promotion-branch handoff):** with a reusable module or harvest-ready finding, stage it in
`../00-shared-harness/` on a branch `promote/02-<topic>` with a root `PROMOTION-02.md` handoff (generalize
code into the `commons/` stubs with attribution, or add lessons to `synthesis/`; flag provisional spots
`# RECONCILE(00-agent): …`). **Keep it local — don't push, don't touch `00`'s `master` or `BULLETIN.md`.**
The 00 agent reviews → merges (`--no-ff`) → advertises → deletes the branch. (A dated findings doc for `00`
to harvest still works too.)
