# Design — 02 · Memristive Crossbar (electronic in-memory baseline)

**Date:** 2026-06-18
**Status:** DESIGN (brainstormed from `SEED.md`; next step is `writing-plans`).
**Project role:** calibrated baseline / calibration anchor for the physical-learning-substrates portfolio.
**Self-containment:** 02 is built **standalone**. It only *reads* from `F:\science-projects\self-assembly`
(shared upstream, read-only) and **vendors** the few modules it needs into `02/`. It writes nothing
outside `02-memristive-crossbar\` — in particular it does **not** depend on or modify `00-shared-harness`,
because `00` is still a seed and sibling sessions (`03`–`05`) run concurrently.

---

## 1. The question and the pre-registered verdicts

**Headline question.** Can a *differential* memristive crossbar, updated by a **hardware-friendly in-situ
rule**, learn parity-3 within realistic device limits (finite on/off ratio, conductance quantization,
asymmetric/nonlinear updates, read noise, drift)? **Which device non-ideality binds**, and how does that
budget compare to the ionic cell's?

**Two audited learning rules**, bracketing the "who computes the update?" axis:

- **Manhattan / sign rule (baseline, *half* co-located).** The error signal is computed **off-array on a
  CPU** (backprop through the physical forward via the output Jacobian); the **weight increment is
  physical** (a fixed-amplitude programming pulse whose `dg/dt` is the memristor's own dynamics). Audit
  label: *error off-array, increment physical.* This is the mainstream neuromorphic rule and the truest
  calibration anchor.
- **Coupled learning / equilibrium propagation (*fully* co-located).** A two-phase local rule
  `Δg_ij ∝ (1/β)[ s_ij(nudged) − s_ij(free) ]` using only the edge's own dissipated power `s_ij`. **No CPU
  gradient.** Audit label: *nothing external; update from local power difference.* This is concretely the
  first instance of the `00-shared-harness` coupled-learning rule, written so it can later lift into `00`.

**Pre-registered verdicts** (per learning rule, scored against the noise floor and the two ceilings in §6):

- **PASS** — the differential crossbar + in-situ rule learns parity-3 with class separation ≥ `k`× the
  read-noise floor (`k = 3`), reliably across seeds, at or near the offline-optimizer representability
  ceiling.
- **BOUNDARY / AMBIGUOUS** — separates parity-3 only at 1–`k`× the noise floor, or only at a device
  dynamic range / update linearity the hardware cannot plausibly deliver.
- **FORECLOSE** — the rule cannot push separation above the noise floor even where the offline optimizer
  can (representable but not *learnable* by this rule), **or** the device's own nonlinearity is too weak to
  represent parity-3 at all (representational foreclosure — a valid result mirroring the ionic cusp).

Foreclosure is a valid, cheap outcome. Observation and interpretation are reported in separate sections
of every findings doc (portfolio convention).

---

## 2. Scientific framing — what gap 02 closes

The upstream `self-assembly` repo contains **two separate threads** that 02 synthesizes:

| Thread | Forward physics | Trained by | Verdict it produced |
|---|---|---|---|
| Conductance-net (`stage1/stage2`) | real Kirchhoff/Laplacian solve, `g = w·phi(ΔV)` | **offline** `differential_evolution` | *representability* — differential rescue "sat at a cusp" |
| EqProp (`eqprop_core`/`stress_suite`) | abstract bounded-state net (not physical) | local contrastive rule | *learnability* — ~0.65 device ceiling |

No one has run an **actual learning rule on the physical differential network** — DE only proved
representability, and the EqProp thread used an abstract (non-Kirchhoff) network. **02 = physical Kirchhoff
forward + a real in-situ learning rule + a memristor `dg/dt`.** That is the genuinely new contribution; the
"baseline" label refers to its *role* (a calibration anchor against the dual-role ionic result), not to it
being a re-run of existing code.

The single-rail crossbar inherits the **same passive-monotonicity wall** as the ionic single-rail network
(positive conductances obey a maximum principle ⇒ output monotone in every input ⇒ parity, which flips on
every bit, is unreachable). The escape is the **differential pair** (`V_out = V⁺ − V⁻`, a difference of two
monotone subnetworks) **plus the device's own nonlinearity**. Whether the memristor's nonlinearity is
*enough* is exactly the headline experiment.

---

## 3. Architecture

### 3.1 Forward: monolithic differential conductance graph (primary)

The forward pass is **one Kirchhoff solve** of a single conductance graph shaped like
`stage2_diff_net.build_full_diff`:

- Nodes: 3 inputs, 1 ground, `H` hidden nodes per rail, two output nodes `out⁺`, `out⁻`.
- Two independent positive subnetworks (`+` and `−`) share the inputs; `V_out = V[out⁺] − V[out⁻]`.
- Every trainable edge is a **differential pair** of memristors with conductances `g⁺, g⁻ ≥ 0`; the
  effective signed weight is `w = g⁺ − g⁻`. (In the `full_diff` topology the two rails *are* the two
  subnetworks, so a "pair" is realized as the `+`-rail edge and its `−`-rail counterpart.)
- Inputs are driven as node voltages `x_i · V_drive` with `x ∈ {−1,+1}` (parity-3 `±1` encoding).
- **Nonlinearity = the memristor's own read I–V curvature `phi(ΔV)`** carried on each edge:
  `g_eff(ΔV) = g · phi(ΔV)`, solved by the batched Newton in `solve_batched`. This is the tight parallel to
  the ionic "bend." `phi ≡ 1` reduces the read to a pure-Ohmic crossbar (a linear map — provably unable to
  separate parity-3 on its own; see §3.3).

Rationale: this is the literal "crossbar read *is* the conductance-Laplacian solve" the seed names; it
reuses `solve_batched` and `output_jacobian` directly, and keeps the calibration parallel to the ionic
cusp exact.

### 3.2 Forward: tiled crossbar with periphery neuron (ablation alternative)

For the nonlinearity-source ablation (§6), an alternative forward: layer-1 crossbar performs a linear MAC
(Ohmic read, `phi ≡ 1`), an **explicit saturating neuron** `a = f(I)` (tanh-like) is applied at the hidden
layer, then layer-2 performs a second linear MAC. This is how real tiled accelerators inject nonlinearity
(via the ADC/neuron periphery). It is the *looser* ionic parallel but the *more accelerator-faithful*
topology; it appears as one extra row in the ablation table, not as the primary substrate.

### 3.3 Why two layers and a nonlinearity are mandatory

A single differential crossbar is an affine map `I = G·V`; the difference of two affine maps `G⁺ − G⁻` is
still affine, and parity-3 is not linearly separable. So the differential pair **alone** cannot clear the
wall — the curvature (edge `phi`, or the periphery neuron) is the load-bearing element. The design fixes
`H` hidden nodes per rail and treats the nonlinearity source as the ablation knob.

### 3.4 Module decomposition

Each module is small and focused; functions return numbers; drivers expose a `main()` that prints a table
and dumps JSON (house pattern). One pytest module per source module.

**Vendored (read-only copies from `self-assembly`, provenance header on each):**

- `solver.py` — `assemble_laplacian`, `solve_batched` (batched Newton Kirchhoff forward). From
  `stage2_solver.py`.
- `jacobian.py` — `output_jacobian` (∂V_out/∂params through the solve; supplies the Manhattan rule's
  off-array error gradient). From `stage2_grad.py`.
- `task.py` — `parity3_data`, `separation` (two-sided), `margin`, `verdict` (SNR vs noise floor). From
  `stage1_network.py`.

**New (the genuine contribution):**

- `memristor.py` — phenomenological `dg/dt` programming model with individually gateable non-idealities,
  plus a VTEAM cross-check model (§4).
- `crossbar.py` — differential-pair topology builder (monolithic + tiled), forward wrappers over
  `solver.py`, readout `V⁺ − V⁻`, null-anchor helper.
- `manhattan.py` — the in-situ sign-rule learning loop + the audit logger (§5.1).
- `coupled.py` — the coupled-learning / eqprop loop + the audit logger (§5.2).
- `ceilings.py` — the offline-DE representability ceiling (wraps the vendored forward with
  `differential_evolution`, per `fit_de`) and the SGD/backprop learnability ceiling (per `train_backprop`).
- `ablation.py` — the non-ideality + nonlinearity-source ablation driver; `main()` prints the table and
  dumps JSON (mirrors `device_ablation.py`).

---

## 4. Device model (`memristor.py`)

State is the per-edge conductance `g`. A programming pulse (potentiation `+` or depression `−`) changes `g`
through a compact, **individually gateable** model so the ablation can switch each non-ideality off and
recover an ideal device. Normalize `G = (g − g_min)/(g_max − g_min) ∈ [0,1]`.

Per-pulse increment:

```
ΔG_pot(G) = ΔG0 · f_pot(G)              # potentiation pulse
ΔG_dep(G) = ΔG0 · ASYM · f_dep(G)       # depression pulse
```

Gateable non-idealities (each gate's "off" value in brackets recovers the ideal device):

- **Update nonlinearity** `ν` `[ν → 0]`: `f_pot(G) = (1−G)^ν`, `f_dep(G) = G^ν` (saturating writes near
  the bounds). `ν = 0` ⇒ constant increment (linear device).
- **Write asymmetry** `ASYM` `[ASYM = 1]`: depression magnitude relative to potentiation (memristors
  typically depress harder/abruptly). Mirrors `eqprop_core.ASYM`.
- **On/off ratio** `g_max/g_min` and bounds `[ratio → ∞ within clip]`: finite dynamic range; `g` clipped to
  `[g_min, g_max]`.
- **Quantization** `N_levels` `[N → ∞]`: snap `g` to `N` discrete conductance states after each write.
- **Write noise** `σ_write` `[σ = 0]`: cycle-to-cycle stochasticity on `ΔG` (multiplicative or additive,
  fixed at implementation).
- **Read noise** `σ_read` `[σ = 0]`: additive conductance noise sampled at each forward read; sets the
  separation **noise floor** for `verdict`.
- **Drift / retention** `λ` `[λ = 0]`: per-epoch decay `g ← g·(1−λ)` (or toward a rest level). Mirrors
  `eqprop_core.LEAK`.

A `DeviceConfig` dataclass holds these; an `apply_pulse(g, sign, cfg, rng)` function returns the new `g`.
Defaults are set to realistic values cited from VTEAM (Kvatinsky 2015) and Yakopcic; the implementation
pins exact constants against the VTEAM cross-check.

**VTEAM cross-check (realism anchor, not the training substrate).** Implement the VTEAM internal
state-variable model (`dw/dt` with `k_off/on`, threshold voltages, a window function; `g(w)` mapping). Run
a pulse-train characterization (conductance vs pulse number for potentiation then depression) and confirm
the phenomenological model's defaults (asymmetry sign, nonlinearity magnitude, dynamic range) sit in the
VTEAM-realistic regime. This is a sanity check on the defaults, reported once; it does not gate the
learning experiments.

---

## 5. The two learning rules and the audit

Both rules drive the **same** physical differential forward (§3.1) and apply weight changes through the
**same** `memristor.apply_pulse` (so non-idealities corrupt both identically). Every run emits an
**audit record** stating, per weight update, whether the error/gradient was computed on-array (physics) or
off-array (CPU) — the portfolio's mandatory "who computes the update?" hook.

### 5.1 Manhattan / sign rule (`manhattan.py`) — half co-located

1. **On-array (physics):** clamp inputs, Kirchhoff-solve → read node voltages (the activations) and
   `V_out`.
2. **Off-array (CPU — audited):** error `e = V_out − target` (after the free sign convention); per-edge
   gradient via `jacobian.output_jacobian`; take **only its sign**.
3. **On-array (physics):** apply one fixed-amplitude programming pulse per edge in the descent direction.
   For a differential pair, "increase `w`" potentiates `g⁺` (or depresses `g⁻`), saturation-aware; the
   device's `dg/dt` performs the actual increment, corrupted by the §4 non-idealities.

Audit label: **error sign off-array (CPU, via output Jacobian); increment physical (programming pulse).**

### 5.2 Coupled learning / equilibrium propagation (`coupled.py`) — fully co-located

1. **Free phase (physics):** clamp inputs, relax → record each edge's local state `s_ij(free)` (dissipated
   power `g_ij·phi(ΔV_ij)·ΔV_ij²`, the canonical resistor coupled-learning quantity, generalized for
   `phi`).
2. **Nudged phase (physics):** additionally nudge the output toward the target with amplitude `β` (a weak
   current/conductance pulling `V_out → target`), relax → `s_ij(nudged)`.
3. **Update:** `Δg_ij ∝ (1/β)[ s_ij(nudged) − s_ij(free) ]`, applied via `memristor.apply_pulse`. For a
   differential pair the `+` and `−` edges receive opposite-signed contributions (signed-weight coupled
   learning). **No CPU gradient is used.**

Audit label: **fully local; update from the per-edge power difference between two physical relaxations.**

Reference: Stern, Hexner, Rocks, Liu, *PRX* 2021; Dillavou et al., *PRApplied* 2022; Scellier & Bengio
2017.

---

## 6. Verdict and ablation harness

### 6.1 Metrics and ceilings

- **Separation / verdict:** reuse `task.separation` (two-sided) and `task.verdict` (SNR = separation /
  read-noise floor; PASS ≥ `k=3`, AMBIGUOUS 1–`k`, FORECLOSE < 1 or overlapping).
- **Reliability:** fraction of seeds reaching exact accuracy (`frac_solved`, per `stress_suite`), plus
  learning curves (error vs epochs).
- **Representability ceiling (`ceilings.py`):** offline `differential_evolution` on the same topology
  (`fit_de`). If DE cannot separate parity-3, the foreclosure is *representational* (the device's
  nonlinearity is too weak), not a failure of the learning rule.
- **Learnability ceiling (`ceilings.py`):** an idealized SGD/backprop control (`train_backprop` idiom) on
  the same task — the "if a good gradient existed" upper bound.

### 6.2 The headline ablation table (`ablation.py`, mirrors `device_ablation.py`)

Rows = device conditions; columns = the two learning rules; cells = `frac_solved` over `N_seeds`:

| condition | Manhattan | coupled (eqprop) |
|---|---|---|
| ideal (all gates off) | … | … |
| full device | … | … |
| − write asymmetry | … | … |
| − update nonlinearity | … | … |
| − quantization | … | … |
| − write noise | … | … |
| − drift | … | … |
| + explicit periphery neuron (tiled forward) | … | … |

The condition that recovers the most reliability is the **binding non-ideality** — the hardware target.
The "+ explicit periphery neuron" row answers whether the **device's own nonlinearity suffices** or whether
parity-3 needs a periphery activation. Results are compared head-to-head with the ionic
`device_ablation.json` budget (which non-ideality bound the ionic cell vs the crossbar).

---

## 7. Task set

- **Primary:** parity-3 (8 patterns, `±1` encoding) — the seed's task.
- **Warm-up smoke test:** XOR / parity-2 — cheap, confirms each learning loop learns *something* before
  parity-3. Used in tests, not a headline result.
- Out of scope for 02: regression / allostery tasks (those belong to `00`/`01`). 02 stays focused on
  parity.

---

## 8. Staging (one spec, five milestones)

The implementation plan sequences these; each ends in a verdict or a reusable artifact.

0. **Vendoring + differential forward** — vendor `solver/jacobian/task`; build the monolithic differential
   crossbar forward; reproduce DE-representability on the memristor topology (re-anchor the cusp). *cheap*
1. **Memristor device model** — phenomenological gateable `dg/dt` + VTEAM cross-check; unit-tested device
   curves.
2. **Manhattan in-situ baseline** — the half-co-located loop; learning curves vs the DE and SGD ceilings →
   **Verdict #1**.
3. **Non-ideality ablation** — which non-ideality binds + the device-`phi`-vs-activation row; compare the
   budget to the ionic ablation → **Verdict #2 (headline calibration result)**.
4. **Coupled-learning / eqprop variant** — the fully-local rule on the physical net; bracket against
   Manhattan → **Verdict #3 (the audit bracket)**.

---

## 9. Testing (house pattern — pytest, one module per source module)

- `test_memristor` — potentiation monotone up / depression monotone down; bounds enforce the on/off ratio;
  quantization yields exactly `N_levels`; asymmetry sign correct; drift decays toward rest; write/read
  noise have the specified statistics; **all gates off ⇒ linear symmetric device**; VTEAM pulse-train
  monotonic and within range.
- `test_crossbar` — forward matches a hand-solved small network; readout = `V⁺ − V⁻`; **null anchor**
  (uniform conductances) gives ~0 separation (the weights, not the topology, separate); monolithic vs tiled
  forward both run.
- `test_manhattan` — one ideal-device step moves each weight in the gradient-sign direction; audit record
  says "error off-array"; converges on XOR (smoke).
- `test_coupled` — free vs nudged relaxation differ under nudge; `Δg` direction matches a finite-difference
  gradient on a tiny net (coupled-learning correctness); audit record says "fully local"; converges on XOR
  (smoke).
- `test_task` — port the `separation` / `verdict` tests.
- `test_ceilings` — DE separates a linearly-separable toy (sanity); backprop solves XOR.
- `test_ablation` — gates toggle as specified; table has the expected shape and seed counts.

---

## 10. Conventions and constraints

- Compute/simulation first; foreclosure is a valid, cheap outcome; observation kept separate from
  interpretation in findings docs.
- Every learning result states **who computed the update** (physics vs CPU) via the audit record.
- House code pattern: small focused modules, functions return numbers, `main()` prints a table + dumps
  JSON, pytest one module per source, `git init` (done), frequent commits — **commit/push only when the
  user asks**.
- **Parallel-execution constraint:** 02 reads `self-assembly` read-only and writes only inside
  `02-memristive-crossbar\`. It does not depend on or modify `00-shared-harness` or the sibling projects
  `03`–`05`, which run concurrently. The coupled-learning rule is factored so it could later be lifted into
  `00`, but `00` is not touched here.

---

## 11. References

- Kvatinsky et al., *VTEAM: A General Model for Voltage-Controlled Memristors*, IEEE TCAS-II 2015.
- Yakopcic et al., memristor SPICE model; Stanford-PKU RRAM compact model.
- Yu, *Neuro-inspired computing with emerging non-volatile memory*, Proc. IEEE 2018.
- Xia & Yang, *Memristive crossbar arrays for brain-inspired computing*, Nat. Mater. 2019.
- Stern, Hexner, Rocks, Liu, *Supervised learning in physical networks*, PRX 2021.
- Dillavou, Stern, Liu, Durian, *Demonstration of decentralized, physics-driven learning*, PRApplied 2022.
- Scellier & Bengio, *Equilibrium Propagation*, Front. Comput. Neurosci. 2017.
- Upstream context: `self-assembly/docs/superpowers/specs/2026-06-18-phase2b-stage2a-findings.md` (the
  differential-rescue cusp) and `self-assembly/device_ablation.py` (the non-ideality-budget idiom).

---

## 12. Errata (post-implementation, 2026-06-19 — Stages 0–2)

Two design assumptions in this spec were found wrong during implementation and corrected in code. They are
recorded here so Stages 3–4 inherit the corrections (see also
`docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md`).

1. **The warm-up smoke task in §7 (XOR / parity-2) is incompatible with this architecture.** The even
   read-nonlinearity makes the differential network an **odd function** of the input (`V_out(−x) =
   −V_out(x)`), so two-sided `separation > 0` is only achievable when the two classes are **negation-images**
   of each other. Parity-3 satisfies this; XOR-with-a-fixed-bit does not (it puts a negation pair in one
   class, forcing `separation ≤ 0`). The implemented smoke uses `y = x1` (negation-antisymmetric, linearly
   separable). **For Stage 4, the §5.2/§9 "converges on XOR (smoke)" must likewise use a
   negation-antisymmetric task, not XOR-with-a-fixed-bit.**

2. **The VTEAM realism-anchor conductance endpoints must give potentiation → higher conductance.** The
   compact model maps state `w` (raised by potentiation) to conductance `g`; the endpoints must satisfy
   `g(w_off) > g(w_on)` (i.e. `g_on = g_min`, `g_off = g_max`). `memristor.py` is correct; any code listing
   that shows `g_on = g_max, g_off = g_min` is inverted and would make potentiation *decrease* conductance.

3. **DE representability ceiling caveat.** Offline `differential_evolution` under-converges on the ~10·H
   parameter space (it returned a "ceiling" below the in-situ result, which is logically impossible for a
   true ceiling). Representability is instead established directly by the in-situ rule finding a separating
   configuration. Stage 3 should compute the ceiling with a Jacobian-based gradient polish (`fit_polish`),
   not by increasing DE budget.
</content>
</invoke>
