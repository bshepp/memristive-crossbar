# Findings — Stage 2: Manhattan in-situ rule on parity-3 (Verdict #1)

**Date:** 2026-06-19 (work spanned 2026-06-18 → 06-19)
**Scope:** Stages 0–2 of `02-memristive-crossbar` (vendored forward + gateable device model + Manhattan
in-situ rule). Stages 3 (non-ideality ablation) and 4 (coupled-learning/eqprop) are future work.
**Artifact:** `manhattan_parity3.json` (committed). Reproduce with `python manhattan.py`.

This document keeps **Observed** and **Interpretation** strictly separate (portfolio convention).

---

## Observed

From `manhattan_parity3.json` — `run_experiment(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10))`,
default `DeviceConfig` vs `IDEAL`:

| quantity | value |
|---|---|
| **Verdict** | **PASS** |
| SNR (device sep_mean / read-noise floor) | 24.53 |
| device `sep_mean` (best-so-far, 10 seeds) | 0.1260 |
| device `frac_pass` (seeds with SNR ≥ 3) | 1.00 |
| ideal `sep_mean` | 0.1132 |
| ideal `frac_pass` | 0.90 |
| DE representability "ceiling" (separation) | 0.0492 |
| SGD learnability ceiling (`frac_solved`) | 1.00 |
| read-noise floor | 0.0051 |
| audit `error_site` | `off_array_cpu` |
| audit `increment_site` | `physical_pulse` |

Mechanics independently verified by the test suite (28 tests, all passing):
- Forward solve reproduces the exact analytic divider (`V_out = 1/9` for the unit single-rail H=1 case).
- The analytic output Jacobian matches central finite differences to `atol=1e-4`.
- The Manhattan step moves each unclamped weight opposite the error-gradient sign (descent).
- Each device non-ideality's "off" value recovers an ideal device (gate-off contract tests).
- The null anchor (uniform conductances) gives separation ≈ 0 — the weights, not the topology, separate.

A structural fact established during implementation (proof below): the differential network
(`build_full_diff`) with the even read-nonlinearity `phi(u)=1+a·u²` and ground at 0 V is an **odd function
of the input**: `V_out(−x) = −V_out(x)`.

---

## Interpretation

**Headline: the differential memristive crossbar, trained by a hardware-friendly Manhattan in-situ rule,
learns parity-3.** The trained two-sided class separation (0.126) sits ~24× above the read-noise floor
(0.0051), reliably across all 10 seeds (`frac_pass = 1.00`). This is a PASS against the pre-registered
Stage-2 verdict. The "who computes the update?" audit is honest and **half co-located** by construction:
the array computes the activations (a physical Kirchhoff read) and the weight increment is a physical
programming pulse (the memristor's `dg/dt`), but the **error sign is computed off-array on a CPU** via the
analytic output Jacobian. This is exactly the mainstream-neuromorphic baseline the project set out to
calibrate — not a fully co-located learner (that is Stage 4's eqprop variant).

**Why parity-3 is the right task (the odd-symmetry property).** Negating all driven node voltages and the
trial solution (`V → −V`) negates every Kirchhoff residual — because `phi` is even (`phi(−Δ)=phi(Δ)`) and
each edge current `g·phi(Δ)·Δ` flips sign — so `−V` solves the negated-input problem. Hence `V_out` is odd
in the input. Consequence: two-sided `separation` can be positive **only** for tasks whose two classes are
negation-images of each other. Parity-3 satisfies this exactly (negating all bits flips the parity label),
so learning must drive all four `+`class patterns to one sign and the four `−`class patterns to the other
— which is what the PASS demonstrates. (This is also why the original XOR-with-a-fixed-bit smoke test was
*mathematically impossible*: it placed a negation pair, e.g. `[1,1,0]` and `[−1,−1,0]`, in the **same**
class, forcing `separation ≤ 0`. It was replaced with the negation-antisymmetric `y = x1`; see the
spec/plan errata.)

**Caveat — the DE "representability ceiling" is UNDER-CONVERGED and must NOT be over-read.** The recorded DE
number (0.049) is *below* the in-situ result (0.126). This is **not** evidence that the rule "beat
representability" or "cleared a representability gap" — that reading is logically impossible. A
representability ceiling is an *upper* bound on what any configuration achieves; a result above it can only
mean the ceiling estimate is too low. Here `differential_evolution` under-converges on an 80-parameter
continuous problem (`maxiter=150`, 4 seeds, `polish=False`); DE is a weak optimizer in this dimensionality.
**The correct statement: parity-3 IS representable on this topology — proven directly by the in-situ rule
finding a separating configuration (sep = 0.126) — so true representability ≥ 0.126.** The DE field in the
JSON is only a loose lower bound and should be regarded as such. The PASS verdict does not depend on it; it
rests on the read-noise SNR. A tight, self-consistent ceiling needs a gradient-based polish (the upstream
`fit_polish`, reusing the same output Jacobian), not more DE budget — deferred to Stage 3.

**Caveat — at default non-ideality levels, device ≈ ideal.** device `sep_mean` 0.126 vs ideal 0.113: the
small device-over-ideal difference is within seed and best-so-far selection noise and should **not** be
read as "non-idealities help / implicit regularization." The honest conclusion is that the **default**
device non-idealities (asymmetry 0.5, update nonlinearity ν=2, on/off ratio 100, write/read noise, no
drift) do not *materially bind* parity-3 learnability. That is the motivation for Stage 3: the
device-non-ideality *budget* question ("which non-ideality binds, and at what level") only becomes
interesting once each gate is swept past its default toward the regime where parity-3 fails. Stage 2 shows
the rule works in the friendly regime; Stage 3 must find the cliff.

**Methodological note — `separation` is reported best-so-far over training.** Coarse fixed-amplitude pulses
(≈0.5 of the normalized conductance range per ideal-device pulse) make the rule dither near the optimum, so
`train` keeps the best-separation weights seen. This is a "did the rule find separating weights?"
(learnability) measure, appropriate for Stage 2. Stage 3/4 should *also* report the **final-state**
separation, to distinguish "found separating weights" from "stably converged and retained them" — the
latter is where drift/retention non-idealities will bite.

---

## What this licenses next

- **Stage 3 (non-ideality ablation):** sweep each `DeviceConfig` gate past its default to find the binding
  non-ideality and the foreclosure cliff; add the "+ explicit periphery neuron" row; compare the budget to
  the ionic `device_ablation.json`. Replace the DE ceiling with a Jacobian gradient polish for a tight,
  self-consistent representability bound. Report final-state separation alongside best-so-far.
- **Stage 4 (coupled-learning / eqprop):** the fully-local rule (no off-array error), to bracket the
  half-co-located Manhattan baseline established here against a fully-co-located learner. Target to match:
  PASS at sep_mean ≥ ~0.126, frac_pass = 1.00 (same H, epochs, device config) — but the scientific point
  is the *audit* (no CPU gradient), not just the number.
</content>
