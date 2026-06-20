# Stage 4 — Coupled learning / equilibrium propagation Implementation Plan (corrected)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **2026-06-20 correction:** an earlier version of this plan used a conductance-to-rail nudge + a power
> quantity `phi·ΔV²`; systematic debugging proved both wrong (coupled update ≈ random vs the gradient, even
> on the linear `a=0` control). This plan uses the **verified** formulation: a **current-injection
> differential nudge** + the **co-content** quantity `½ΔV²+¼a·ΔV⁴`, which align with the true gradient at
> cosine **0.994 (a=0)** / **0.9999 (a=0.4)**. See spec §2.2/§2.3 errata.

**Goal:** Build the fully-co-located coupled-learning rule on the differential memristive crossbar and bracket it against the half-co-located Manhattan baseline on parity-3 (Verdict #3).

**Architecture:** Two physical Kirchhoff relaxations — a free phase (the current forward) and a nudged phase (a net-zero current-injection pair pushes the differential output toward the per-pattern target) — and a local per-edge update `Δg ∝ σ/β·Σ_patterns[ s^N − s^F ]` with the co-content `s = ∫₀^{ΔV}phi(v)v dv`, applied as one fixed-amplitude `apply_pulse` per edge (same device path as Manhattan). The current-injection solve is a local `solve_inject` helper (vendored `solver.py` untouched). Correctness is pinned by the update's cosine with the analytic gradient (`output_jacobian`, used only in that test).

**Tech Stack:** Python 3 + NumPy + SciPy + pytest. No new dependencies.

## Global Constraints

- **Run tests as `python -m pytest` from the project root** (no `conftest.py`). Bare `pytest` fails.
- **Self-containment:** write only inside `02-memristive-crossbar\`. `self-assembly` is read-only and referenced, not imported. Do not touch `00-shared-harness` or siblings `03`–`05`.
- **House pattern:** small focused modules; driver `main()` prints a table + dumps JSON; one `tests/test_X.py` per source `X.py`.
- **Record, don't assert, outcomes.** Tests assert *mechanics* + a low-bar smoke only. **Verdict #3 is measured/dumped by `run_bracket`/`main`, never asserted.**
- **Audit (fully co-located):** every coupled result carries `{"rule": "coupled_learning", "error_site": "on_array_local", "increment_site": "physical_pulse"}`.
- **Odd-symmetry (erratum #1):** the net is ODD; the smoke task is `y = x1`, **NOT** XOR.
- **Vendored `solver.py` is NOT modified.** Current injection lives in `coupled.solve_inject`, built on `solver.assemble_laplacian`.
- **The nudge is a current-injection differential pair:** `inject[outp] = +β·err`, `inject[outn] = −β·err`, where `err = target·y − V_out^F` (from the free solve). Net-zero so the common mode relaxes freely.
- **The local quantity is the co-content** `s(u) = ∫₀^u phi(v)v dv = ½u² + ¼a·u⁴` (from `crossbar.make_cocontent(a)`), NOT the power `phi·u²`.
- **`_SIGMA = -1.0`** (verified: makes `coupled_update` return the descent direction; `cos(dg, −∂E/∂g) > 0`).
- **`output_jacobian` is used ONLY in the Task-2 correctness test**, never in the rule.
- Commit trailer: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## File Structure

- **`crossbar.py`** (modify, additive) — add `make_cocontent(a)`.
- **`coupled.py`** (create) — `solve_inject`, `free_voltages`, `nudged_solve` (injection), `coupled_update` (co-content), `coupled_step`, `train_coupled`, `run_bracket`, `main`, constant `_SIGMA`.
- **`tests/test_coupled.py`** (create) — the relaxation/nudge tests, the FD-direction anchor (a=0 and a=0.4), the audit, the `y=x1` smoke, the bracket shape test.
- **`coupled_parity3.json`** + **`docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`** (Task 5).

---

## Task 1: Co-content, current-injection solve, and the two relaxations

**Files:**
- Modify: `crossbar.py` (add `make_cocontent`)
- Create: `coupled.py` (docstring + imports + `_SIGMA` + `solve_inject` + `free_voltages` + `nudged_solve`)
- Test: `tests/test_coupled.py` (create)

**Interfaces:**
- Consumes: `solver.assemble_laplacian`, `solver.solve_batched`; `crossbar.edges_from_params`, `crossbar.assemble_node_volts`, `crossbar.forward`, `crossbar.make_read_nonlinearity`; `topo.n_nodes/.floating/.readout=(outp,outn)`.
- Produces:
  - `crossbar.make_cocontent(a) -> s_fn(u)` where `s_fn(u) = 0.5*u**2 + 0.25*a*u**4`.
  - `coupled.solve_inject(edges, node_volts, floating, phi, dphi, inject, max_iter=60, tol=1e-11) -> V (P,n)` — `solve_batched` + current injection (`L_g·V = inject` at floating nodes).
  - `coupled.free_voltages(topo, g, X, phi, dphi, V_drive) -> V (P,n_nodes)`.
  - `coupled.nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target, Vf=None) -> V (P,n_nodes)` — injection nudge; `beta=0` reproduces the free solve.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_coupled.py
import numpy as np
import coupled as coup
import crossbar as cb
import task


def test_make_cocontent_formula():
    s = cb.make_cocontent(0.4)
    assert np.isclose(s(2.0), 0.5 * 4 + 0.25 * 0.4 * 16)   # 2 + 1.6 = 3.6
    assert np.isclose(cb.make_cocontent(0.0)(3.0), 4.5)    # a=0 -> u^2/2


def test_free_voltages_match_forward_readout():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.clip(5.0 + 0.5 * np.random.default_rng(0).normal(size=topo.n_params), 0.1, 10.0)
    V = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    outp, outn = topo.readout
    assert np.allclose(V[:, outp] - V[:, outn], cb.forward(topo, g, X, phi, dphi, 1.5))


def test_nudge_zero_beta_reproduces_free():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn0 = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.0, target=0.3)
    assert np.allclose(Vn0, Vf, atol=1e-9)


def test_nudge_pulls_output_toward_target():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    outp, outn = topo.readout
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.3, target=0.3)
    t = 0.3 * y
    vf = Vf[:, outp] - Vf[:, outn]
    vn = Vn[:, outp] - Vn[:, outn]
    moved = ~np.isclose(vf, t)
    assert np.all(np.abs(vn - t)[moved] <= np.abs(vf - t)[moved] + 1e-9)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: FAIL — first `AttributeError: module 'crossbar' has no attribute 'make_cocontent'`, then `ModuleNotFoundError: No module named 'coupled'` once make_cocontent exists.

- [ ] **Step 3a: Add `make_cocontent` to `crossbar.py`**

Append after `make_read_nonlinearity`:

```python
def make_cocontent(a):
    """Co-content density s(u) = integral_0^u phi(v) v dv for phi(u)=1+a*u^2, i.e. u^2/2 + a*u^4/4.
    This is d/dg of the per-edge co-content g*s(dV); the eqprop/coupled-learning local quantity (NOT the
    dissipated power phi(u)*u^2). a=0 => u^2/2, the linear-resistor case."""
    a = float(a)
    return lambda u: 0.5 * np.asarray(u, float) ** 2 + 0.25 * a * np.asarray(u, float) ** 4
```

- [ ] **Step 3b: Implement the top of `coupled.py`**

```python
"""Coupled learning / equilibrium propagation on the differential memristive crossbar -- the FULLY
co-located rule (Verdict #3). Two physical Kirchhoff relaxations -- free, and output-nudged by a net-zero
current-injection pair -- give a LOCAL per-edge update Delta g ~ (1/beta)(s_nudged - s_free), with the
co-content s = integral_0^dV phi(v) v dv; no CPU gradient is used. Bracketed against the half-co-located
Manhattan rule. Outcomes recorded, not asserted. See docs/superpowers/specs/2026-06-19-stage4-coupled-design.md."""
import json

import numpy as np

from crossbar import (edges_from_params, assemble_node_volts, forward, build_full_diff,
                      make_read_nonlinearity, make_cocontent)
from solver import assemble_laplacian, solve_batched
from memristor import apply_pulse, apply_drift, DeviceConfig, IDEAL
from task import parity3_data, separation, verdict
from manhattan import init_conductances, evaluate_separation, train

# Verified by the Task-2 FD-direction check: -1 makes coupled_update return the DESCENT direction
# (cos(dg, -dE/dg) > 0). See spec section 4.
_SIGMA = -1.0


def solve_inject(edges, node_volts, floating, phi, dphi, inject, max_iter=60, tol=1e-11):
    """Batched Newton Kirchhoff solve WITH current injection: solves L_g(V)*V = inject at floating nodes
    (vs = 0 in solve_batched). `inject` is (P, n), nonzero only at nudged output nodes. Built on
    assemble_laplacian so the vendored solver.py is untouched."""
    V = np.array(node_volts, float)
    P, n = V.shape
    fset = set(int(i) for i in floating)
    fidx = np.array(sorted(fset), int)
    fixed = np.array([i for i in range(n) if i not in fset], int)
    V[:, fidx] = 0.0
    L0 = assemble_laplacian(edges, V, lambda u, w: np.full(u.shape, float(w)))
    Lff0 = L0[:, fidx[:, None], fidx[None, :]]
    Lfb0 = L0[:, fidx[:, None], fixed[None, :]]
    rhs0 = inject[:, fidx] - np.einsum('pij,pj->pi', Lfb0, V[:, fixed])
    V[:, fidx] = np.linalg.solve(Lff0, rhs0[..., None])[..., 0]
    g_fn = lambda u, w: float(w) * np.asarray(phi(u), float)
    gdyn = lambda u, w: float(w) * (np.asarray(phi(u), float) + u * np.asarray(dphi(u), float))
    last = np.inf
    for _ in range(max_iter):
        R = np.einsum('pij,pj->pi', assemble_laplacian(edges, V, g_fn), V)[:, fidx] - inject[:, fidx]
        last = float(np.max(np.abs(R)))
        if last < tol:
            return V
        Jff = assemble_laplacian(edges, V, gdyn)[:, fidx[:, None], fidx[None, :]]
        V[:, fidx] += np.linalg.solve(Jff, (-R)[..., None])[..., 0]
    raise RuntimeError(f"solve_inject did not converge in {max_iter} iters (max|residual|={last:.2e})")


def free_voltages(topo, g, X, phi, dphi, V_drive):
    """Free-phase equilibrium node voltages (inputs clamped, hidden+outputs floating) -- same solve as
    crossbar.forward, returning ALL node voltages (P, n_nodes)."""
    edges = edges_from_params(topo, g)
    V0 = assemble_node_volts(topo, X, V_drive)
    return solve_batched(edges, V0, topo.floating, phi, dphi)


def nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target, Vf=None):
    """Nudged-phase equilibrium via a net-zero current-injection pair: +beta*err at outp, -beta*err at
    outn, err = target*y - V_out_free (so the common mode relaxes freely). beta=0 -> the free solve."""
    outp, outn = topo.readout
    if Vf is None:
        Vf = free_voltages(topo, g, X, phi, dphi, V_drive)
    X = np.asarray(X, float)
    err = float_target = np.asarray(target, float) * np.asarray(y, float) - (Vf[:, outp] - Vf[:, outn])
    edges = edges_from_params(topo, g)
    V0 = assemble_node_volts(topo, X, V_drive)
    inject = np.zeros((X.shape[0], topo.n_nodes))
    inject[:, outp] = beta * err
    inject[:, outn] = -beta * err
    return solve_inject(edges, V0, topo.floating, phi, dphi, inject)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: PASS (4 tests). Then run the full suite once (`python -m pytest -q`) to confirm no regressions.

- [ ] **Step 5: Commit**

```bash
git add crossbar.py coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add co-content + current-injection relaxations (Stage 4a, corrected)\n\nmake_cocontent (eqprop local quantity); solve_inject (current injection on\nassemble_laplacian, solver.py untouched); free + injection-nudge solves.\nbeta=0 reproduces the free solve.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 2: The local coupled-learning update + correctness anchor

**Files:**
- Modify: `coupled.py` (add `coupled_update`)
- Test: `tests/test_coupled.py` (add the FD-direction checks at a=0 and a=0.4 — the crux)

**Interfaces:**
- Consumes: `free_voltages`, `nudged_solve`, `_SIGMA`, `topo.param_edges`; in the test only, `jacobian.output_jacobian`, `crossbar.make_cocontent`.
- Produces: `coupled_update(topo, g, X, y, phi, dphi, V_drive, s_fn, beta=0.1, target=0.3) -> dg (n_params,)` — the descent update `_SIGMA/beta · Σ_patterns[ s_fn(ΔV^N) − s_fn(ΔV^F) ]` per trainable edge. `s_fn` is the co-content from `make_cocontent(a)`.

- [ ] **Step 1: Write the failing tests (the correctness anchor)**

```python
# add to tests/test_coupled.py
import jacobian as jac


def _cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def _coupled_vs_gradient_cosine(a, beta=0.05):
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(a)
    s_fn = cb.make_cocontent(a)
    X, y = task.parity3_data()
    g = np.clip(5.0 + 0.5 * np.random.default_rng(0).normal(size=topo.n_params), 0.1, 10.0)
    dg = coup.coupled_update(topo, g, X, y, phi, dphi, 1.5, s_fn, beta=beta, target=0.3)
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    descent = -((out - 0.3 * y) @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5))
    return _cos(dg, descent)


def test_coupled_update_matches_gradient_linear_control():
    # a=0: linear resistor net, coupled learning is theorem-exact => near-perfect alignment.
    assert _coupled_vs_gradient_cosine(0.0) > 0.95


def test_coupled_update_matches_gradient_nonlinear():
    # a=0.4: with the co-content quantity, alignment stays near-exact under phi.
    assert _coupled_vs_gradient_cosine(0.4) > 0.9
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled.py -q -k gradient`
Expected: FAIL with `AttributeError: module 'coupled' has no attribute 'coupled_update'`.

- [ ] **Step 3: Implement `coupled_update`**

```python
def coupled_update(topo, g, X, y, phi, dphi, V_drive, s_fn, beta=0.1, target=0.3):
    """Local contrastive update Delta g = _SIGMA/beta * sum_patterns[ s_fn(dV_nudged) - s_fn(dV_free) ]
    per trainable edge, with s_fn the co-content density (make_cocontent). Returns the DESCENT direction
    (n_params,). No CPU gradient -- only per-edge voltage drops from the two physical relaxations."""
    Vf = free_voltages(topo, g, X, phi, dphi, V_drive)
    Vn = nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target, Vf=Vf)
    dg = np.zeros(topo.n_params)
    for (a, b, idx) in topo.param_edges:
        sf = np.asarray(s_fn(Vf[:, a] - Vf[:, b]), float)
        sn = np.asarray(s_fn(Vn[:, a] - Vn[:, b]), float)
        dg[idx] = _SIGMA * float(np.sum(sn - sf)) / beta
    return dg
```

- [ ] **Step 4: Run the tests**

Run: `python -m pytest tests/test_coupled.py -q -k gradient`
Expected: PASS — `a=0` cosine > 0.95, `a=0.4` cosine > 0.9 (the verified values are 0.994 / 0.9999). Then run the full suite. **If either cosine is low, that is a regression — do NOT lower the threshold; the gradient correspondence is established. Re-check the nudge sign/injection and the s_fn.**

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add coupled-learning update + FD-direction anchor (Stage 4a, corrected)\n\nDelta g = sigma/beta * sum(s_nudged - s_free), s = co-content. Verified to\nalign with -dE/dg at cos 0.994 (a=0 control) / 0.9999 (a=0.4). No CPU\ngradient in the rule; output_jacobian used only in the test.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 3: Step, training loop, audit, and smoke

**Files:**
- Modify: `coupled.py` (add `coupled_step`, `train_coupled`)
- Test: `tests/test_coupled.py` (add audit + `y=x1` smoke)

**Interfaces:**
- Consumes: `coupled_update`; `memristor.apply_pulse/apply_drift`; `manhattan.init_conductances/evaluate_separation`; `crossbar.forward/make_cocontent`; `task.separation`.
- Produces:
  - `coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta=0.1, target=0.3) -> (g_new, audit)`.
  - `train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, beta=0.1, s_fn=None) -> {"g","separation","final_separation","curve","audit"}` (same result keys as `manhattan.train`; `s_fn` defaults to `make_cocontent(0.4)` only as a safety fallback — callers pass the `s_fn` matching their `a`).

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_coupled.py
import memristor as mem


def test_coupled_step_audit_is_fully_local():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = coup.init_conductances(topo, rng, mem.IDEAL)
    _, audit = coup.coupled_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng,
                                 cb.make_cocontent(0.4), beta=0.1, target=0.3)
    assert audit["rule"] == "coupled_learning"
    assert audit["error_site"] == "on_array_local"
    assert audit["increment_site"] == "physical_pulse"


def test_smoke_coupled_learns_symmetry_compatible_task():
    # y = x1: negation-antisymmetric (odd-net compatible), linearly separable; the fully-local rule
    # should drive separation positive. Parity-3 OUTCOME is measured by run_bracket, not asserted here.
    X = np.array([[1 - 2 * ((i >> b) & 1) for b in range(3)] for i in range(8)], float)
    y = X[:, 0]
    a = 0.4
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(a)
    res = coup.train_coupled(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0,
                             target=0.3, beta=0.1, s_fn=cb.make_cocontent(a))
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "coupled_learning"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled.py -q -k "audit or smoke"`
Expected: FAIL with `AttributeError: module 'coupled' has no attribute 'coupled_step'`.

- [ ] **Step 3: Implement `coupled_step` and `train_coupled`**

```python
def coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta=0.1, target=0.3):
    """One full-batch coupled-learning update. dg is the descent direction (sign in _SIGMA), so
    potentiate where dg>0, depress where dg<0. Same device path as the Manhattan rule."""
    dg = coupled_update(topo, g, X, y, phi, dphi, V_drive, s_fn, beta=beta, target=target)
    s = np.sign(dg)
    g_new = g.copy()
    pot = s > 0
    dep = s < 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)       # physics: programming pulse
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "coupled_learning", "error_site": "on_array_local", "increment_site": "physical_pulse"}
    return g_new, audit


def train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, beta=0.1, s_fn=None):
    """Full-batch coupled-learning training. Records best-so-far and final-state separation. Reported,
    not asserted. Result keys mirror manhattan.train so run_bracket can treat both rules uniformly."""
    if s_fn is None:
        s_fn = make_cocontent(0.4)
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep = -np.inf
    best_g = g.copy()
    for _ in range(n_epochs):
        g, audit = coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta=beta, target=target)
        g = apply_drift(g, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward(topo, g, X, phi, dphi, V_drive), y)
        curve.append(ep_sep)
        if ep_sep > best_sep:
            best_sep = ep_sep
            best_g = g.copy()
    sep_mean, _ = evaluate_separation(topo, best_g, X, y, phi, dphi, V_drive, cfg, rng)
    final_mean, _ = evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng)
    return {"g": best_g, "separation": float(sep_mean), "final_separation": float(final_mean),
            "curve": curve, "audit": audit}
```

- [ ] **Step 4: Run the tests**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: PASS. If the smoke's `separation > 0` is flaky, raise `n_epochs` to 800 — do not lower the `> 0.0` bar.

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add coupled_step + train_coupled + audit/smoke (Stage 4a, corrected)\n\nSign-pulse application via the same apply_pulse as Manhattan; fully-local\naudit; s_fn (co-content) threaded. Smoke (y=x1) learns.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 4: The bracket driver

**Files:**
- Modify: `coupled.py` (add `run_bracket`, `main`)
- Test: `tests/test_coupled.py` (tiny shape test)

**Interfaces:**
- Consumes: `train_coupled`, `manhattan.train`, `manhattan.evaluate_separation`, `task.verdict`, `crossbar.build_full_diff/make_read_nonlinearity/make_cocontent`, `memristor.DeviceConfig`.
- Produces: `run_bracket(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), cfg=None, beta=0.1, target=0.3) -> dict` with keys `{"H","a","n_epochs","n_seeds","beta","manhattan","coupled"}`, each rule entry `{"sep_mean","final_mean","frac_pass","audit"}`. `main()` prints a table + dumps `coupled_parity3.json`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_coupled.py
def test_run_bracket_tiny_shape():
    res = coup.run_bracket(H=4, n_epochs=15, seeds=range(2), beta=0.1)
    assert set(("manhattan", "coupled", "beta", "n_seeds")) <= set(res)
    assert res["coupled"]["audit"]["error_site"] == "on_array_local"
    assert res["manhattan"]["audit"]["error_site"] == "off_array_cpu"
    for r in (res["manhattan"], res["coupled"]):
        assert set(("sep_mean", "final_mean", "frac_pass", "audit")) <= set(r)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled.py::test_run_bracket_tiny_shape -q`
Expected: FAIL with `AttributeError: module 'coupled' has no attribute 'run_bracket'`.

- [ ] **Step 3: Implement `run_bracket` and `main`**

```python
def _bracket_sweep(train_fn, topo, X, y, phi, dphi, V_drive, cfg, n_epochs, seeds, target, **kw):
    seps, finals, hits = [], [], 0
    rng = np.random.default_rng(999)
    audit = None
    for s in seeds:
        res = train_fn(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs, seed=int(s),
                       target=target, **kw)
        audit = res["audit"]
        finals.append(res["final_separation"])
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            hits += 1
    return {"sep_mean": float(np.mean(seps)), "final_mean": float(np.mean(finals)),
            "frac_pass": hits / len(list(seps)), "audit": audit}


def run_bracket(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), cfg=None, beta=0.1, target=0.3):
    """Verdict #3: half-co-located Manhattan vs fully-co-located coupled learning on parity-3, matched
    H/device/epochs/task. Outcome recorded, not asserted."""
    cfg = DeviceConfig() if cfg is None else cfg
    X, y = parity3_data()
    topo = build_full_diff(H)
    phi, dphi = make_read_nonlinearity(a)
    s_fn = make_cocontent(a)
    seeds = list(seeds)
    man = _bracket_sweep(train, topo, X, y, phi, dphi, V_drive, cfg, n_epochs, seeds, target)
    cou = _bracket_sweep(train_coupled, topo, X, y, phi, dphi, V_drive, cfg, n_epochs, seeds, target,
                         beta=beta, s_fn=s_fn)
    return {"H": H, "a": a, "n_epochs": n_epochs, "n_seeds": len(seeds), "beta": beta,
            "manhattan": man, "coupled": cou}


def main():
    res = run_bracket()
    print("=" * 72)
    print("STAGE 4 -- coupled learning vs Manhattan on parity-3 (Verdict #3, the audit bracket)")
    print("=" * 72)
    print(f"{'rule':<12}{'sep_mean':>10}{'final':>10}{'frac_pass':>11}   audit(error_site)")
    for name in ("manhattan", "coupled"):
        r = res[name]
        print(f"{name:<12}{r['sep_mean']:>10.4f}{r['final_mean']:>10.4f}{r['frac_pass']:>11.2f}   "
              f"{r['audit']['error_site']}")
    print(f"beta={res['beta']}  n_seeds={res['n_seeds']}  n_epochs={res['n_epochs']}")
    with open("coupled_parity3.json", "w") as f:
        json.dump(res, f, indent=2)
    print("raw numbers -> coupled_parity3.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the shape test, then the full suite**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: PASS.
Run: `python -m pytest -q`
Expected: PASS (all modules). Suite stays well under ~2 min.

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add Stage-4 bracket driver (Verdict #3)\n\nrun_bracket + main(): half-co-located Manhattan vs fully-co-located\ncoupled learning on parity-3 -> coupled_parity3.json.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 5: Run the bracket, record Verdict #3

**Files:**
- Create: `coupled_parity3.json`
- Create: `docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`
- Possibly modify: `coupled.py` (`beta` default only, if tuning is needed)

Measurement + reporting; no outcome is asserted.

- [ ] **Step 1: Run the full driver**

Run: `python coupled.py`
Expected: prints the bracket table; writes `coupled_parity3.json`. Runtime a few minutes (coupled does two solves/epoch, ~2–3× a Manhattan run).

- [ ] **Step 2: Sanity-check / tune `beta`**

Open `coupled_parity3.json`. Coupled `frac_pass`/`sep_mean` should be a sensible bracket of Manhattan (it may match, trail, or — if the sign-pulse discards too much magnitude — trail). If coupled separation is ~0 across seeds, try `beta` ∈ {0.05, 0.2, 0.5} (re-run after editing the `run_bracket`/`main` default). Record the chosen `beta`. Do NOT tune to force a PASS — report whatever it is.

- [ ] **Step 3: Write the findings doc (Observed / Interpretation strictly separate)**

Create `docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`:
- **Observed:** the bracket table (manhattan vs coupled: `sep_mean`, `final_mean`, `frac_pass`), `beta`, seed/epoch counts, both audit records; and the Task-2 cosine alignment (0.994 at a=0, 0.9999 at a=0.4) with the co-content + injection nudge.
- **Interpretation:** the **audit bracket** — does fully-co-located learning (no CPU gradient) match / trail / foreclose vs the half-co-located baseline, and by how much? State `on_array_local` vs `off_array_cpu` honestly (the sim computes the local quantities on the host; the claim is *physical co-locatability* of a local per-edge quantity, vs Manhattan's inherently global Jacobian). **Record the two spec errata** found during implementation (the rail-nudge/common-mode bug and the power-vs-co-content bug) and that the corrected rule recovers the gradient near-exactly. Verdict #3 status.
- Keep the two sections labelled and unmixed.

- [ ] **Step 4: Verify the suite is still green**

Run: `python -m pytest -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add coupled_parity3.json docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md coupled.py
git commit -m "$(printf 'Record Stage-4 coupled-learning findings + Verdict #3 (coupled_parity3.json)\n\nThe audit bracket: fully-co-located coupled learning vs half-co-located\nManhattan on parity-3 (error_site on_array_local vs off_array_cpu). Records\nthe nudge + co-content errata found during implementation.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Self-Review

**1. Spec coverage:** §1 Verdict #3 → Tasks 4–5. §2.1 free → Task 1. §2.2 current-injection nudge (corrected) → Task 1 (`solve_inject`, `nudged_solve`). §2.3 co-content (corrected) → Task 1 (`make_cocontent`) + Task 2 (`coupled_update`). §2.4 sign-pulse + audit → Task 3. §3 odd-symmetry smoke → Task 3. §4 FD anchor (cos>0.9; a=0 >0.95) → Task 2. §5 bracket → Task 4. §6 modules/tests → all. ✓

**2. Placeholder scan:** No `TBD`/"similar to Task N"/vague steps. Every code step has complete, verified code. `beta` (Task 5 tuning) has a concrete default and a measurement step. ✓

**3. Type consistency:**
- `make_cocontent(a) -> s_fn(u)` used by `coupled_update`/`train_coupled`/`run_bracket` and the tests. ✓
- `solve_inject(edges, node_volts, floating, phi, dphi, inject, ...)` — same arg shape as `solve_batched` + `inject`; called by `nudged_solve`. ✓
- `nudged_solve(..., beta, target, Vf=None) -> (P,n_nodes)`; `coupled_update` passes `Vf=Vf` to avoid a double free-solve. ✓
- `coupled_update(..., s_fn, beta, target)` — `s_fn` positional, matches Task-2 def, Task-3 caller (via `coupled_step`), Task-2 tests. ✓
- `coupled_step(..., s_fn, beta, target)` and `train_coupled(..., beta, s_fn)` thread `s_fn`; `run_bracket` builds `s_fn=make_cocontent(a)` and passes via `**kw` to `train_coupled` only (not `manhattan.train`). ✓
- `train_coupled` returns the same keys as `manhattan.train` (`g/separation/final_separation/curve/audit`), consumed by `_bracket_sweep`. ✓
- `_SIGMA = -1.0` makes `coupled_update` return descent; `coupled_step` potentiates where `dg>0`. ✓
