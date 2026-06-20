# Design — 02 · Stage 4: Coupled learning / equilibrium propagation (Verdict #3)

**Status:** design approved 2026-06-19; precedes the Stage-4 implementation plan.
**Extends:** `2026-06-18-memristive-crossbar-design.md` §5.2 (the fully-co-located rule) and §6.2 (the
"coupled (eqprop)" column). Where this doc and the master spec disagree, **this doc governs Stage 4**;
where code and either doc disagree, **the code is the source of truth** (master-spec §12 convention).
**Scope (chosen):** the coupled-learning rule + the **Verdict #3 audit bracket** against the Manhattan
baseline. The coupled-column non-ideality ablation (re-running the Stage-3 budget for the local rule) is
**deferred** to a follow-up.

---

## 1. The question and the pre-registered verdict

Stages 2–3 established the **half co-located** Manhattan rule: the array does the physical read and the
physical pulse, but the error *sign* is computed off-array on a CPU via the analytic output Jacobian
(`error_site = off_array_cpu`). Stage 4 builds the **fully co-located** variant — a local contrastive rule
(equilibrium propagation / Stern–Dillavou coupled learning) whose weight update is computed **by physics**
(two relaxations + a local per-edge power difference; **no CPU gradient**) — and brackets it against
Manhattan.

**Verdict #3 (the audit bracket), recorded not asserted:** does the fully-co-located rule learn parity-3,
and how does it compare to the half-co-located Manhattan baseline at matched `H`, device, epochs, and task
(separation, `frac_pass`, final-state separation)? The audit flips exactly one axis:

| | error site | increment site | co-location |
|---|---|---|---|
| Manhattan (Stages 2–3) | `off_array_cpu` (global Jacobian) | `physical_pulse` | half |
| **Coupled (Stage 4)** | **`on_array_local`** (per-edge power difference of two physical relaxations) | `physical_pulse` | **full** |

Pre-registered outcomes (any valid): coupled learning **PASSes** parity-3 (separation above the noise floor)
and brackets Manhattan within some factor; **or** it forecloses / under-performs (e.g. the read
nonlinearity `phi` degrades the contrastive-gradient correspondence) — a real finding about how much the
"who computes the update?" choice costs on this substrate.

---

## 2. The rule (resistor-network coupled learning on the existing solver)

Built entirely on `solver.solve_batched`. **No new solver, no vendoring** — the upstream `eqprop_core.py`
is a *different* substrate (an abstract activation-relaxation network, not the conductance-Laplacian
Kirchhoff solve), so it is referenced for the idiom only, not imported. Both rules drive the **same**
physical differential forward (`crossbar.build_full_diff`) and apply weight changes through the **same**
`memristor.apply_pulse`, so non-idealities corrupt both identically.

### 2.1 Free phase (physics)
The current forward: inputs clamped at `x·V_drive`, ground at 0 V, hidden + output nodes floating. Solve →
node voltages `V^F`. For each trainable edge `(a, b, idx)`, the free voltage drop is
`ΔV_idx^F = V^F[:, a] − V^F[:, b]`.

### 2.2 Nudge (physics) — current-injection differential pair
> **ERRATUM (2026-06-20, verified):** the original §2.2 (weak conductance edges to clamped `±½·target·y`
> rails) is WRONG — pulling the *absolute* output rails forces the network's **common mode**, not just the
> differential `V_out` the gradient flows through, giving a coupled update barely correlated with the true
> gradient (cosine ≈ chance, even on the linear `a=0` control where the theorem demands exactness). The
> correct nudge is a **differential current-injection pair**. Verified: cosine(coupled Δg, −∂E/∂g) = 0.994
> at `a=0` and 0.9999 at `a=0.4`.

Compute the free output `V_out^F = V^F[outp] − V^F[outn]` and the per-pattern error `err = target·y −
V_out^F`. In the nudged phase, **inject current** `+β·err` at `outp` and `−β·err` at `outn` (a net-zero
differential pair, so the common mode relaxes freely), leaving all of `topo.floating` floating. Re-solve →
`V^N`, hence `ΔV_idx^N`. As `β → 0` this is the standard eqprop nudge; the injected current
`β·err` (computed from the free output) is the `O(β)` form of the self-consistent `β·(target − V_out)`.

**Solver:** the existing `solve_batched` solves `L_g·V = 0` at floating nodes and cannot inject current.
Add a small `solve_inject(...)` helper **in `coupled.py`** (built on `solver.assemble_laplacian`, so the
vendored `solver.py` is **not** modified): same batched Newton loop, but the floating-node residual is
`R = (L_g·V)[floating] − inject[floating]`, solving `L_g·V = inject`. The free phase is `solve_inject` with
`inject = 0` (identical to the current forward). `target` defaults to `0.3` (matches Manhattan, so the
bracket is matched).

### 2.3 Local update (physics) — co-content quantity
> **ERRATUM (2026-06-20, verified):** the original per-edge quantity `phi·ΔV²` (the dissipated *power*'s
> `∂P/∂g`) is WRONG for eqprop. The gradient comes from the network's **co-content** (the Lyapunov function
> the Kirchhoff equilibrium extremizes), whose `∂/∂g` is `∫₀^{ΔV} phi(v)·v dv`. Power and co-content agree
> only up to a constant for a *linear* resistor; under `phi` they differ in a ΔV-dependent way (the source
> of the non-constant per-edge ratios first observed). Confirmed by the 0.99+ cosine above and by an exact
> hand-network check.

Per-edge quantity **`s_idx = ∫₀^{ΔV_idx} phi(v)·v dv`** = `½·ΔV_idx² + ¼·a·ΔV_idx⁴` for `phi = 1 + a·u²`
(`= ∂/∂g` of the edge co-content `g·(½ΔV² + ¼a·ΔV⁴)`). Provided by a new
`crossbar.make_cocontent(a) -> s_fn(u)` (sibling to `make_read_nonlinearity`), threaded into the coupled
functions. The coupled-learning update is

```
Δg_idx  ∝  σ · (1/β) · [ s_idx^N − s_idx^F ]
```

with `σ = ±1` a global sign fixed once by the §4 correctness check (so the update descends the output
error). **Erratum to confirm:** master-spec §5.2 writes the per-edge quantity as `g·phi·ΔV²`; the
gradient-correct quantity is `phi·ΔV²` (the `∂/∂g` of the power, *without* the `g` factor). The §4 FD check
arbitrates; if confirmed, record it in the master-spec errata.

### 2.4 Application (physics) and audit
Apply **`sign(Δg)`** as one fixed-amplitude `memristor.apply_pulse` per edge — the *same* device path as
Manhattan (so the comparison isolates *who computed the update*, not the pulse mechanism). Taking the sign
is a local per-edge comparator (physically realizable at the edge), not a global computation. The signed
weight `g⁺−g⁻` moves correctly because each edge of each independent subnet gets its own `s^N−s^F` — **no
manual potentiate/depress split** (unlike Manhattan).

Audit record: `{"rule": "coupled_learning", "error_site": "on_array_local", "increment_site":
"physical_pulse"}` — **fully co-located**. (Magnitude-proportional pulses are a deliberate non-goal here;
sign-pulse keeps the audit bracket clean. Future variant.)

**Honesty note on the audit label.** The *simulation* computes the two relaxations and the per-edge
co-content `s` on the host CPU. The `on_array_local` claim is about **physical co-locatability**, not where the sim runs:
both relaxations are physical array reads, and `s^N − s^F` is a strictly **local per-edge** quantity that a
coupled-learning chip computes at the edge (cf. Dillavou's local learning circuit). This is the substantive
contrast with Manhattan's `output_jacobian`, which is an inherently **global, non-local** computation with
no on-array realization. The findings doc must state this distinction explicitly (as the Stage-2 findings
did for the half-co-located label).

`β` (nudge amplitude) is the key new hyperparameter: small `β` → better gradient correspondence but a
weaker, noisier signal. The §4 check uses small `β`; training uses a tuned `β` (recorded in the JSON).

---

## 3. Differential handling and symmetry (inherited constraints)

- The two positive subnets are independent (share only inputs); the local rule handles the differential
  automatically (no pot/dep sign split).
- The net is an **odd function of the input** (even `phi`, ground at 0 V) — master-spec erratum #1. So the
  smoke / warm-up task must be **negation-antisymmetric**: use `y = x1`, **not** XOR. (The master-spec §9
  "converges on XOR (smoke)" is wrong for this architecture, the same correction applied in Stages 2–3.)
- Same `DeviceConfig` and `IDEAL` as the other stages; the bracket runs both rules under the same device.

---

## 4. Correctness anchor (the crux)

On a **tiny net** (small `H`, small `β`), compute `Δg_coupled` from the free + nudged solves and compare
its **direction** to the true loss-gradient descent direction `−∂E/∂g`, where `E = ½(V_out − target·y)²`
and `∂E/∂g = err @ output_jacobian(...)` (the analytic Jacobian, used **only here**, never in the rule).
Assert **strong cosine similarity** between `Δg_coupled` and `−∂E/∂g`. With the corrected nudge + quantity
(§2.2/§2.3) the alignment is **near-exact** — verified cosine **0.994 at `a=0`** (the linear control where
the theorem demands exactness) and **0.9999 at `a=0.4`** — so the test asserts `cos > 0.9` (and the `a=0`
case `> 0.95`). This is the finite-difference-style anchor — analogous to Stage 3's `tiled_gradient` check
— that de-risks the rule before any training run, and it is what exposed the two §2.2/§2.3 errata. A
low cosine here is a regression, not an acceptable outcome (the gradient correspondence is now established).

The sign `σ` (§2.3) is whatever makes the cosine positive; pin it as a module constant with the check as
its justification.

---

## 5. The bracket experiment (`run_bracket`)

Reuse `task.separation` (two-sided) and `task.verdict` (SNR = separation / read-noise floor; PASS ≥ 3).
Cell metric = `frac_pass` (seeds with SNR ≥ 3) + `sep_mean` + final-state separation (per the Stage-2/3
convention). `run_bracket(H, a, V_drive, device, n_epochs, seeds, beta)` trains **both** rules on parity-3
and emits a side-by-side table + `coupled_parity3.json`:

| rule | sep_mean | frac_pass | final_sep | error_site | increment_site |
|---|---|---|---|---|---|
| manhattan (half co-located) | … | … | … | off_array_cpu | physical_pulse |
| coupled (fully co-located) | … | … | … | on_array_local | physical_pulse |

Headline = does the fully-local rule learn parity-3, and how does it bracket Manhattan at matched
everything. Verdict #3 is **measured and dumped**, never asserted.

---

## 6. Modules, testing, delivery

### 6.1 Modules
- **`coupled.py`** (new):
  - `nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target) -> V^N` (assembles the 2 nudge edges +
    2 clamped target nodes, calls `solve_batched`).
  - `free_voltages(topo, g, X, phi, dphi, V_drive) -> V^F` (thin wrapper over the existing solve).
  - `coupled_update(topo, g, X, y, phi, dphi, V_drive, beta, target) -> Δg (n_params,)` (the local
    `σ/β·(s^N − s^F)` per trainable edge).
  - `coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, beta, target) -> (g_new, audit)`
    (sign-pulse via `apply_pulse` + the fully-local audit).
  - `train_coupled(...)` (full-batch loop; reuse `manhattan.evaluate_separation` and the best-so-far /
    final-state idiom).
  - `run_bracket(...)` + `main()` → `coupled_parity3.json`.
- Reuse verbatim: `solver.solve_batched`, `crossbar.*`, `memristor.apply_pulse/read_conductance/apply_drift`,
  `task.separation/verdict/parity3_data`. `jacobian.output_jacobian` is imported **only** by the test.
- No changes to `solver.py`, `crossbar.py`, `manhattan.py` behavior (may import helpers from `manhattan`).

### 6.2 Testing (`tests/test_coupled.py`, house pattern — mechanics + low-bar smoke only)
- **Nudge changes the equilibrium:** `V^N ≠ V^F` at the output under a nonzero `β`, and `V^N == V^F` when
  `β = 0`.
- **Correctness anchor:** `coupled_update` direction has positive cosine similarity with `−∂E/∂g` on a tiny
  net (the crux test). Also assert it strengthens as `β` shrinks (optional, if cheap/stable).
- **Audit:** `coupled_step` emits `error_site="on_array_local"`, `increment_site="physical_pulse"`,
  `rule="coupled_learning"`.
- **Symmetry-compatible smoke:** `train_coupled` on `y = x1` (negation-antisymmetric) drives
  `separation > 0` on an ideal device.
- Keep the suite fast (parametrize seed/epoch counts; tests use tiny ones). The **Verdict #3 outcome is
  measured by `run_bracket`, never asserted.**

### 6.3 Delivery split (for the plan)
- **Stage 4a — the rule:** `nudged_solve` + `coupled_update` + `coupled_step` + `train_coupled`, pinned by
  the nudge-changes-equilibrium and **FD-direction** tests + the `y=x1` smoke. This is the risky physics;
  its correctness is the FD anchor before any bracket run.
- **Stage 4b — the bracket + verdict:** `run_bracket` + `main()` + `coupled_parity3.json` + the findings
  doc recording **Verdict #3** (Observed / Interpretation strictly separate, with the audit bracket and the
  `s = phi·ΔV²` erratum).

---

## 7. Conventions and constraints (inherited)

- Compute-first; **foreclosure is a valid, cheap outcome**; observation kept separate from interpretation in
  the findings doc; every learning result states **who computes the update** via the audit record (here:
  fully co-located).
- House code pattern: small focused modules, functions return numbers, `main()` prints a table + dumps
  JSON, pytest one module per source; frequent commits; **commit/push per the user's standing
  authorization this session**.
- **Self-containment / parallel-execution:** write only inside `02-memristive-crossbar\`; `self-assembly`
  is read-only (referenced, not imported); do not touch `00-shared-harness` or siblings `03`–`05`. The
  coupled rule is factored so it could later be lifted into `00` (the portfolio's local-learning commons),
  but `00` is not touched here.
- When Stage 4 produces its reusable finding (the audit bracket — what fully-co-located learning costs vs
  half), leave a dated findings doc so the commons can harvest it.
