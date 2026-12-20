# 02 · Memristive Crossbar — calibrated in-memory-compute baseline

A differential memristive crossbar with a hardware-friendly **in-situ learning rule**, tested on
**parity-3**. This is project `02` in the **physical-learning-substrates** portfolio, whose thesis is
a learning substrate where *the signal being processed is the same physical event that reshapes the
processor* — compute and weight-update are co-located.

`02`'s role is the **calibrated baseline**: the mainstream neuromorphic embodiment of co-located
memory + compute. The headline question is whether the memristor's own read-I–V nonlinearity is
*enough* to learn parity-3 within realistic device limits — and **which device non-ideality binds**.

> **The mandatory audit question for every learning result is "who computes the update?"** — physics
> (on-array) or a CPU optimizer (off-array). An offline optimizer finding good weights is
> *representability*, not *learning*. This repo states it explicitly for every result.

## Result so far — Verdict #1: PASS (half co-located)

The Manhattan / sign-rule in-situ loop learns parity-3 on the differential crossbar at
**SNR ≈ 24.5** above the read-noise floor (mean two-sided separation 0.126; `frac_pass = 1.0` over
10 seeds, under the full device non-ideality model). Raw numbers in
[`manhattan_parity3.json`](manhattan_parity3.json).

**Audit:** `error_site = off_array_cpu`, `increment_site = physical_pulse` → **half co-located**.
The array computes the activations (physics), but the error *sign* is computed off-array on the CPU
via the analytic output Jacobian; only the weight *increment* is a physical programming pulse. A
*fully* co-located variant (coupled learning / equilibrium propagation) is future work (Stage 4).

## How the forward pass works

The forward pass is literally *"the crossbar read IS the conductance-Laplacian solve."* The
differential topology builds two independent positive subnetworks sharing the inputs; the readout is
`V_out = V[out⁺] − V[out⁻]`. The trainable params are the positive edge **conductances** `g`; the
signed weight is the differential `g⁺ − g⁻`. The nonlinearity is the memristor's even read curvature
`phi(u) = 1 + a·u²` (`a = 0` ⇒ a pure-Ohmic linear map, which provably cannot separate parity-3).

### A property that is easy to get wrong

The differential net with even `phi` and ground at 0 V is an **odd function of the input**
(`V_out(−x) = −V_out(x)`). So a task is two-sided-separable **only if its two classes are
negation-images of each other**. Parity-3 satisfies this (negating all bits flips parity);
**XOR / parity-2 with a fixed bit does NOT** and is unlearnable here by construction. See the
[findings doc](docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md).

## Modules (dependency order)

| Module | Role |
| --- | --- |
| `solver.py` | *(vendored)* batched Newton–Kirchhoff solve over a conductance graph, vectorized across all input patterns. |
| `crossbar.py` | the differential topology, `build_full_diff`, the readout, and `make_read_nonlinearity(a)`. |
| `jacobian.py` | *(vendored/adapted)* analytic `∂V_out/∂g` via the implicit function theorem — supplies the off-array error gradient. |
| `task.py` | *(vendored)* `parity3_data`, two-sided `separation`, and the SNR `verdict` (PASS ≥ 3, AMBIGUOUS 1–3, FORECLOSE < 1). |
| `memristor.py` | a compact `dg/dt` programming model whose non-idealities are **individually gateable** (the ablation can switch each off and recover an ideal device). Includes a **VTEAM cross-check** as a realism anchor. |
| `ceilings.py` | `de_ceiling` (offline differential-evolution representability ceiling) and `sgd_ceiling` (idealized tanh-MLP learnability ceiling). |
| `manhattan.py` | the Manhattan / sign-rule in-situ learning loop + the experiment driver. Emits the audit record. |

Vendored modules carry a provenance header and are kept self-contained — the project does not import
from upstream at runtime.

## Quickstart

Python 3 + NumPy + SciPy + pytest. No build step, no package install.

```bash
# Run the test suite — invoke from the project root with `python -m pytest`, NOT bare `pytest`
# (there is no conftest.py; tests import root modules directly, so the root must be on sys.path).
python -m pytest                                       # full suite (~45s)
python -m pytest tests/test_manhattan.py -q -k smoke   # one test by keyword

# Run the Stage-2 experiment driver (Verdict #1): prints a table, writes manhattan_parity3.json
python manhattan.py
```

## Status

- **Stages 0–2 — complete.** Verdict #1 = PASS (above).
- **Stage 3 — future:** non-ideality ablation (sweep each device gate past its default to find the
  binding non-ideality / foreclosure cliff); replace the DE ceiling with a Jacobian gradient polish.
- **Stage 4 — future:** coupled-learning / equilibrium-propagation — the *fully* co-located variant.

## Docs

- **Design spec** (rationale, pre-registered verdicts, staging; §12 Errata records assumptions found
  wrong during implementation — **the code is the source of truth where they conflict**):
  [`docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md`](docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md)
- **Implementation plan:**
  [`docs/superpowers/plans/2026-06-18-memristive-crossbar-stages-0-2.md`](docs/superpowers/plans/2026-06-18-memristive-crossbar-stages-0-2.md)
- **Stage-2 findings** (Observed / Interpretation kept strictly separate):
  [`docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md`](docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md)

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Brian Sheppard.
