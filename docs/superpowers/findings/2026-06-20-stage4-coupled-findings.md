# Findings — Stage 4: Coupled learning vs Manhattan (Verdict #3, the audit bracket)

**Date:** 2026-06-20
**Scope:** Stage 4 of `02-memristive-crossbar` — the **fully co-located** coupled-learning (equilibrium-
propagation) rule, bracketed against the **half co-located** Manhattan baseline on parity-3. This is the
portfolio's headline audit question made concrete: *can physics compute the weight update (no CPU
gradient), and what does that cost vs computing the error off-array?*
**Artifact:** `coupled_parity3.json` (committed). Reproduce with `python coupled.py`
(`run_bracket(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1)`, default `DeviceConfig`).

This document keeps **Observed** and **Interpretation** strictly separate (portfolio convention).

---

## Observed

### The bracket (matched H=8, default device, a=0.4, 300 epochs, 10 seeds, β=0.1)

| rule | `sep_mean` (best) | `final_mean` | `frac_pass` (SNR≥3) | `error_site` | `increment_site` |
|---|---|---|---|---|---|
| **manhattan** (half co-located) | 0.0826 | 0.0711 | **1.00** | `off_array_cpu` | `physical_pulse` |
| **coupled** (fully co-located) | 0.0918 | 0.0772 | **1.00** | `on_array_local` | `physical_pulse` |

### Gradient-correctness anchor (Task-2 test)
The coupled rule's local update direction vs the true loss-gradient descent `−∂E/∂g` (via the analytic
`output_jacobian`, used only in the test): **cosine 0.994 at a=0** (the linear control where coupled
learning is theorem-exact) and **0.99994 at a=0.4**. So the local per-edge update recovers the gradient
near-exactly.

### Mechanics verified by the test suite (49 tests passing)
- `solve_inject` current-injection solve; `beta=0` reproduces the free solve exactly.
- The nudge is a **net-zero current-injection pair** (`+β·err` at `outp`, `−β·err` at `outn`); the
  per-edge update is the **co-content** difference `s(ΔV)=½ΔV²+¼a·ΔV⁴`.
- Audit record: `rule=coupled_learning`, `error_site=on_array_local`, `increment_site=physical_pulse`.
- Smoke (`y=x1`, negation-antisymmetric) learns (separation 0.42).

### Two implementation errata found during build (systematic debugging)
The spec's original coupled-learning formulation was wrong in two ways; both were found by the
gradient-correctness anchor failing (cosine ≈ chance) and fixed:
1. **Nudge:** the conductance-to-rail nudge forces the network's **common mode**, not just the
   differential output. Corrected to a **current-injection differential pair**.
2. **Local quantity:** the dissipated **power** `phi·ΔV²` is wrong; eqprop needs the **co-content**
   `∫₀^{ΔV}phi(v)v dv = ½ΔV²+¼a·ΔV⁴`. Power and co-content agree only up to a constant for a *linear*
   resistor; under `phi` they differ in a ΔV-dependent way.
With the flawed formulation the cosine was ≈ 0.17; with the corrected one it is ≈ 0.99 (above). See the
spec §2.2/§2.3 errata.

---

## Interpretation

**Headline (Verdict #3): the fully co-located coupled-learning rule learns parity-3 — and brackets the
half-co-located Manhattan baseline with no measurable cost.** Both rules reach `frac_pass = 1.00` (all 10
seeds clear SNR ≥ 3) at comparable separation (coupled 0.092, Manhattan 0.083). The small coupled-over-
Manhattan margin is within seed and best-so-far selection noise and should **not** be read as "coupled is
better"; the honest claim is **comparable, both PASS**. This is the portfolio thesis made concrete on this
substrate: **physics can compute the weight update.** A rule whose error signal is a *local per-edge
quantity derived from two physical relaxations* — no global gradient, no CPU backprop — matches a rule that
computes the error sign off-array via the analytic Jacobian.

**The audit bracket.** The only axis that differs between the two runs is **who computes the update**:
Manhattan's `error_site = off_array_cpu` (a global, non-local `output_jacobian`) vs coupled's
`error_site = on_array_local` (the per-edge co-content difference of a free and a nudged relaxation). The
increment is a physical programming pulse in both. So Stage 4 flips the half-co-located baseline to
**fully co-located** and shows the flip is free on parity-3 at the default device. Combined with the
near-exact gradient correspondence (cosine 0.99+), the result is strong: coupled learning is not a
degraded approximation here — it *is* gradient descent, computed locally by the array.

**Honesty on the `on_array_local` label.** The *simulation* computes the two relaxations and the per-edge
co-content on the host CPU. The `on_array_local` claim is about **physical co-locatability**, not where the
sim runs: both relaxations are physical array reads, and the co-content difference `s^N − s^F` is a strictly
**local per-edge** quantity that a coupled-learning chip computes at the edge (cf. Dillavou et al.'s local
learning circuit). This is the substantive contrast with Manhattan's `output_jacobian`, an inherently
**global, non-local** computation with no on-array realization. (This mirrors how the Stage-2 findings
labelled Manhattan "half co-located" — same audit discipline.)

**Why the errata matter (a reusable lesson).** The textbook coupled-learning rule does *not* transfer to a
nonlinear differential resistor network by naive analogy: the nudge must drive the **differential** output
(current-injection pair), not the absolute rails (which leak into the common mode), and the local quantity
is the **co-content** `∫I dV`, not the power `I·V` — these coincide only in the linear limit. Both bugs
produced a rule that *looked* plausible but pointed ≈ orthogonal to the gradient. The finite-difference /
linear-control (`a=0`, theorem-exact) anchor was decisive: a rule that fails the case where the theorem
guarantees success is buggy, not "degraded by the nonlinearity." This anchor is reusable for any future
physical-learning rule on this substrate (and is a candidate lesson for the `00` commons).

**Caveats.**
1. **Default device.** Both rules pass comfortably because the default non-idealities do not bind parity-3
   (Verdict #1 established this). The bracket is therefore "both PASS in the friendly regime." Whether the
   two rules have *different non-ideality budgets* — does the local rule degrade faster than Manhattan as
   the device worsens (e.g. under the quantization cliff from Stage 3)? — is the natural follow-up
   (the deferred coupled-column ablation).
2. **Sign-pulse for both.** Both rules apply `sign(update)` via one fixed-amplitude pulse, so both discard
   update magnitude identically — the comparison isolates *who computes the update*, not the pulse scheme.
3. **β untuned.** `β = 0.1` worked without tuning; the gradient correspondence is robust across small β.
4. **parity-3 only**; best-so-far separation (final-state is reported alongside and tracks it closely).

---

## Verdict #3 (recorded, not asserted)

- **PASS, fully co-located.** Coupled learning learns parity-3 at `frac_pass = 1.00`, comparable to the
  half-co-located Manhattan baseline (sep 0.092 vs 0.083) at matched H/device/epochs/task.
- **Audit bracket:** `off_array_cpu` (Manhattan) → `on_array_local` (coupled), `physical_pulse` both —
  the half→full co-location flip is free on parity-3 at the default device.
- **Gradient correspondence:** the local rule recovers `−∂E/∂g` at cosine 0.994 (a=0) / 0.99994 (a=0.4)
  once the nudge (current-injection) and quantity (co-content) are correct.

## What this licenses next

- **Coupled-column non-ideality ablation (deferred from Stage 4):** re-run the Stage-3 per-gate budget for
  the fully-local rule — does co-located learning bind on a *different* non-ideality, or sooner, than the
  half-co-located Manhattan rule? This is the scientifically richest follow-up.
- **Commons (`00`):** the current-injection + co-content formulation and the linear-control gradient anchor
  are substrate-agnostic; leave them discoverable for the portfolio's local-learning commons.
- **Portfolio scoreboard:** 02 now spans the full audit axis — Verdict #1 (half co-located PASS),
  Verdict #2 (the non-ideality budget), Verdict #3 (fully co-located PASS, the bracket).
