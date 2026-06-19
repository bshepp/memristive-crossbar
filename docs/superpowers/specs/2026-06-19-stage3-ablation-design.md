# Design — 02 · Stage 3: Non-ideality ablation + periphery-neuron row (Verdict #2)

**Status:** design approved 2026-06-19; precedes the Stage-3 implementation plan.
**Extends:** `2026-06-18-memristive-crossbar-design.md` (the master spec). This doc refines §6.2
(the headline ablation table) and §3.2 (the tiled periphery alternative) into an implementable Stage-3
design. Where this doc and the master spec disagree, **this doc governs Stage 3**; where code and either
doc disagree, **the code is the source of truth** (master-spec §12 convention).

---

## 1. The question and the pre-registered verdict

Stage 2 established **Verdict #1 = PASS**: the Manhattan in-situ rule learns parity-3 on the monolithic
differential crossbar at SNR ≈ 24.5, but **at mild device defaults the device run ≈ the ideal run**
(`frac_pass` 1.0 vs 0.9). Nothing binds yet. Stage 3 answers two questions and records **Verdict #2 (the
headline calibration result)**:

- **Q-A — the non-ideality budget.** As the device is made progressively worse, *which* non-ideality
  forecloses parity-3 first, and *where* is its cliff? How does that budget compare to the ionic cell's?
- **Q-B — phi-vs-neuron.** Is the memristor's own even read-nonlinearity `phi(u)=1+a·u²` *enough* to
  separate parity-3, or does the task need an explicit periphery activation?

**Pre-registered outcomes (any is valid; foreclosure is a cheap, real result):**
- The sweeps reveal a binding non-ideality with a locatable cliff (the hardware target), **or** the rule
  is robust across realistic ranges of every gate (a different, equally publishable finding).
- Q-B resolves one of: (i) the monolithic `phi` suffices at realistic `a` and the periphery neuron is not
  required; (ii) `phi` is too weak and a periphery neuron is required; (iii) both work but with different
  budgets. The clean discriminator is the `a→0` limit (see §3).

Verdict #2 is **measured and dumped** by the driver, **never asserted** by a test.

---

## 2. Reliability metric (the table cells)

For continuity with Verdict #1, the cell metric is **`frac_pass` = fraction of seeds reaching SNR ≥ k
(k=3)** above the read-noise floor, reported alongside **mean two-sided separation** and — new, per the
Stage-2 findings doc — **final-state separation** (the separation of the actually-converged weights, not
only the best-so-far snapshot). Reporting both exposes the coarse-pulse dither near the optimum.

**Ionic-comparison caveat (must be stated in the findings doc):** the ionic `device_ablation.json` cell
metric is *exact classification accuracy* (`frac_solved`), not an SNR-gated rate. The 02-vs-ionic
head-to-head is therefore **qualitative** — which non-ideality bound each substrate, and the shape/onset
of the cliff — not a raw-number equality. We do not redefine our metric to match; we annotate the
difference.

---

## 3. The tiled periphery-neuron net (new architecture)

The master spec §3.2 names a "tiled crossbar with periphery neuron" as the ablation alternative. The
implementable model:

A tiled crossbar is **not** a relaxation network. Each layer's output columns are held at virtual ground
by the periphery op-amp / transimpedance stage, so each layer is a **closed-form differential MAC** and
the device is a feedforward two-layer MLP:

```
a1_pre[j] = Σ_i (g1⁺ − g1⁻)[i,j] · phi(xᵢ·V_drive) · (xᵢ·V_drive)      # layer-1 MAC (virtual-ground columns)
a1[j]     = f(a1_pre[j])                                                # EXPLICIT periphery neuron
V_out     = Σ_j (g2⁺ − g2⁻)[j] · phi(a1[j]) · a1[j]                     # layer-2 MAC → differential readout
```

- **Trainable params:** the positive-rail conductances of both layers (`g1⁺, g1⁻, g2⁺, g2⁻`); the signed
  weight is the differential, exactly as in the monolithic net. Same `DeviceConfig`, same pulse model.
- **Periphery activation `f = tanh`.** Rationale: (i) `tanh` is **odd**, so the tiled net remains a
  negation-antisymmetric (odd) function of the input — master-spec erratum #1 still holds, parity-3 stays
  compatible, and any smoke task must still be negation-antisymmetric; (ii) differentiable, enabling exact
  backprop; (iii) it matches the `tanh`-hidden MLP used by `sgd_ceiling`, so the learnability ceiling is
  the natural control. (A hardware comparator/sigmoid is a future variant, not Stage 3.)
- **Modeling assumption (record as a Stage-3 erratum if it bites):** the tiled forward is the *idealized*
  virtual-ground MAC — **no sneak paths, no IR drop, no finite wire/column resistance**. That idealization
  is the point of the §3.2 "alternative": it isolates the *periphery activation* as the nonlinearity
  source, in contrast to the monolithic net which models the full Kirchhoff relaxation (and its sneak
  paths). The monolithic net remains the primary; the tiled net is the ablation contrast.
- **Gradient = analytic backprop** through the composition above (chain rule through the two MACs and
  `tanh`). No implicit-function Jacobian, no finite differences. Verified in tests against a
  finite-difference gradient.
- **Audit (unchanged, half co-located):** the array computes activations (the closed-form MACs are the
  physics); the **error sign is computed off-array on the CPU** via the backprop gradient; the **increment
  is a physical pulse**. `error_site = off_array_cpu`, `increment_site = physical_pulse`,
  `rule = manhattan_sign`. The periphery row changes the forward architecture, not the audit axis.

**The Q-B discriminator.** At `a = 0` the read map is Ohmic. The monolithic net then collapses to a linear
map and **forecloses** parity-3 (provably inseparable). The tiled net at `a = 0` becomes
`V_out = (g2⁺−g2⁻)·tanh((g1⁺−g1⁻)·x·V)` — an ordinary `tanh`-MLP — which **can** separate parity-3
because the nonlinearity now lives in the neuron. Sweeping `a→0` for both nets is the head-to-head that
answers Q-B.

---

## 4. The ablation harness (`ablation.py`)

`main()` prints tables and dumps `ablation_parity3.json` (house pattern). Four products:

### 4.1 Per-gate severity sweeps → cliffs
For each axis, sweep from the ideal/mild end toward the harsh end and record `(sep_mean, frac_pass,
final_sep)` vs severity over `N_seeds`. Axes:

| axis | swept from → toward | "off"/ideal value |
|---|---|---|
| update nonlinearity `nonlin` (ν) | 0 → large | 0 (state-independent step) |
| write asymmetry `asym` | 1 → small (depression ≪ potentiation) | 1 (symmetric) |
| quantization `n_levels` | 0 → few levels | 0 (continuous) |
| write noise `sigma_write` | 0 → large | 0 |
| read noise `sigma_read` | 0 → large | 0 |
| drift | 0 → large | 0 |
| on/off ratio `g_max/g_min` | large → small (compressed dynamic range) | large |
| read-nonlinearity strength `a` | strong → 0 (Ohmic) | strong (task-enabling) |

The axis that forecloses (drives `frac_pass`→0 / `sep`≤0) at the **most realistic severity** is the
**binding non-ideality**. Each axis yields a cliff location.

*Numerical guard:* the on/off-ratio sweep compresses `g_max` toward `g_min` but **stops short of ratio
1** — the device model divides by `_span = g_max − g_min`, so `span → 0` is a singularity; the sweep
floors the ratio at a small finite value (e.g. ≥ 1.1) and records that as the harsh endpoint.

### 4.2 Subtractive leave-one-out table (master-spec §6.2 artifact)
At a **calibrated-hard baseline** — a "full device (hard)" config chosen near the sweep knees so the rule
is *not* trivially passing — build the table: full-device-hard, then full-device-hard minus each
non-ideality (gate returned to ideal). The non-ideality whose removal recovers the most `frac_pass` is the
binding one *at that operating point*. This is the artifact compared head-to-head with the ionic table.
(The baseline is selected from §4.1 knees; `ablation.py` documents the chosen config in its JSON.)

### 4.3 phi-vs-neuron row (Q-B)
Monolithic vs tiled-periphery, both swept over `a → 0`, cells = `frac_pass`/`sep`. Expected shape:
monolithic forecloses as `a→0`; tiled does not. The actual numbers are recorded.

### 4.4 Ionic comparison
Read `F:\science-projects\self-assembly\device_ablation.json` **read-only** (it exists: `frac_solved`
over 40 seeds; leave-one-out rows + a `beta` sweep). Emit a side-by-side: which non-ideality bound each
substrate, with the §2 metric caveat. Do not write upstream; do not import upstream code at runtime
(values are read from the JSON artifact).

---

## 5. Ceiling change (`ceilings.py`)

The DE representability ceiling under-converged in Stage 2 (returned 0.049 < the in-situ 0.126 — logically
impossible for a true upper bound). Per the findings doc and CLAUDE.md, **add `jacobian_ceiling(...)`**: a
gradient *ascent* on two-sided separation (or a smooth surrogate of it) starting from the best in-situ
configuration, using the analytic `output_jacobian`. This is the representability ceiling Stage 3 relies
on. `de_ceiling` stays in the module for provenance but is no longer the verdict's ceiling. `sgd_ceiling`
(the learnability control) is unchanged. A test asserts `jacobian_ceiling ≥ in-situ separation` on a small
net (the property the DE ceiling violated).

---

## 6. Modules touched & decomposition

- **`crossbar.py`** — add `build_tiled_periphery(H)` (the two-layer tiled topology descriptor) and
  `tiled_forward(topo, params, X, phi, dphi, V_drive, f=tanh)` (the closed-form MAC composition).
- **`periphery.py`** (new) — `tiled_gradient(...)`: analytic backprop returning `dE/dg` per edge for the
  tiled net (mirrors `output_jacobian`'s role for the monolithic net). Kept in its own module to keep the
  vendored `jacobian.py` untouched.
- **`manhattan.py`** — generalize `manhattan_step` / `train` to accept a `forward_fn` and `grad_fn` (or a
  tiny model struct) so the **same** sign-rule + device-pulse loop drives either net. The monolithic code
  path stays behaviorally identical (default args preserve current behavior); existing tests must still
  pass unchanged.
- **`ceilings.py`** — add `jacobian_ceiling(...)`.
- **`ablation.py`** (new) — the §4 harness + `main()` → `ablation_parity3.json`.

---

## 7. Testing (house pattern — one module per source module; mechanics + low-bar smoke only)

- **`test_periphery`** — tiled forward matches a hand-computed tiny net; `tiled_gradient` matches a
  finite-difference gradient (the correctness anchor for the new code); the tiled net is odd
  (`V_out(−x) = −V_out(x)`); at `a = 0` the tiled net can drive separation > 0 on parity-3 (smoke), while
  the monolithic net at `a = 0` cannot (records the Q-B contrast as a test of *mechanics*, not the verdict).
- **`test_ablation`** — gates toggle exactly as specified (each "off" recovers the ideal value); a sweep
  returns the expected array shape and is monotone-ish in the expected direction on a cheap setting; the
  leave-one-out table has the expected shape and seed counts; the ionic-comparison loader tolerates a
  missing file gracefully (skips, does not crash).
- **`test_ceilings`** — `jacobian_ceiling ≥ in-situ separation` on a small net; existing DE/SGD sanity
  tests unchanged.
- **`test_manhattan`** — existing tests pass unchanged; add one asserting the generalized `manhattan_step`
  drives the **tiled** net's weights along the (backprop) gradient sign on an ideal device.
- Runtime: keep the suite tractable (Stage-2 lesson — parametrize seed/sweep counts so tests use tiny ones;
  the driver uses full counts). Target full suite well under ~90 s.

The **PASS/AMBIGUOUS/FORECLOSE outcomes and Verdict #2 are measured by `ablation.py`, never asserted.**

---

## 8. Delivery split (for the implementation plan)

- **Stage 3a — the tiled periphery net.** `build_tiled_periphery` + `tiled_forward` + `tiled_gradient` +
  the `manhattan` generalization + `test_periphery` + the new `test_manhattan` case. This is the riskiest
  new code; its correctness is pinned by the finite-difference gradient check before any ablation runs.
- **Stage 3b — the ablation harness & verdict.** `jacobian_ceiling` + `ablation.py` (sweeps, subtractive
  table, phi-vs-neuron row, ionic comparison) + `test_ablation` + `test_ceilings` addition + the findings
  doc recording **Verdict #2** (Observed / Interpretation strictly separate).

---

## 9. Conventions and constraints (inherited)

- Compute-first; **foreclosure is a valid, cheap outcome**; observation kept separate from interpretation
  in the findings doc; every learning result states **who computes the update** via the audit record (here:
  unchanged half-co-located).
- House code pattern: small focused modules, functions return numbers, `main()` prints a table + dumps
  JSON, pytest one module per source, frequent commits; **commit/push per the user's standing
  authorization this session**.
- **Self-containment / parallel-execution:** write only inside `02-memristive-crossbar\`; `self-assembly`
  is read-only (read the ionic JSON artifact, do not import upstream code at runtime); do not touch
  `00-shared-harness` or siblings `03`–`05`. The tiled-net + periphery-activation code is factored so it
  could later inform `00`, but `00` is not touched here.
- When Stage 3 produces its reusable finding (the binding non-ideality + the phi-vs-neuron answer), leave a
  dated findings doc so the commons can harvest it.
