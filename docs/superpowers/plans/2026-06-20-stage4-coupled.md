# Stage 4 — Coupled learning / equilibrium propagation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the fully-co-located coupled-learning (equilibrium-propagation) rule on the differential memristive crossbar and bracket it against the half-co-located Manhattan baseline on parity-3 (Verdict #3).

**Architecture:** Two physical Kirchhoff relaxations on the *existing* `solver.solve_batched` — a free phase (the current forward) and a nudged phase (two weak conductance edges pull the differential output toward the per-pattern target) — and a local per-edge update `Δg ∝ σ/β·Σ_patterns[ s^N − s^F ]` with `s = phi(ΔV)·ΔV²`, applied as one fixed-amplitude `apply_pulse` per edge (same device path as Manhattan). No solver change, no vendoring. The update's correctness is pinned by checking it points down the true loss gradient (`output_jacobian`, used only in that test).

**Tech Stack:** Python 3 + NumPy + SciPy + pytest. No new dependencies.

## Global Constraints

- **Run tests as `python -m pytest` from the project root** (no `conftest.py`; root modules imported directly). Bare `pytest` fails.
- **Self-containment:** write only inside `02-memristive-crossbar\`. `F:\science-projects\self-assembly` is read-only and **referenced, not imported** (`eqprop_core.py` is a different substrate). Do not touch `00-shared-harness` or siblings `03`–`05`.
- **House pattern:** small focused modules; functions return numbers/arrays; the driver `main()` prints a table + dumps JSON; one `tests/test_X.py` per source `X.py`.
- **Record, don't assert, outcomes.** Tests assert *mechanics* + a low-bar smoke only. **Verdict #3 (the audit bracket) is measured and dumped by `run_bracket`/`main`, never asserted.**
- **Audit (fully co-located):** every coupled result carries `{"rule": "coupled_learning", "error_site": "on_array_local", "increment_site": "physical_pulse"}`. (The contrast with Manhattan is the error site: `off_array_cpu` → `on_array_local`.)
- **Odd-symmetry (master-spec erratum #1):** the differential net is an ODD function of the input, so the smoke task is the negation-antisymmetric `y = x1`, **NOT** XOR.
- **No behavior change to existing modules:** do not modify `solver.py`, `crossbar.py`, or `manhattan.py` behavior. `coupled.py` may *import* helpers from them. The 40 existing tests must still pass.
- **The local quantity is `s = phi(ΔV)·ΔV²`** (= `∂P/∂g`, NOT `g·phi·ΔV²`). The global sign `_SIGMA` is fixed empirically by the Task-2 FD check (start at `-1.0`).
- **Nudge:** two weak conductance edges (`outp→node_p`, `outn→node_n`) to two new nodes clamped per-pattern at `+½·target·y` and `−½·target·y`; nudge conductance `β` (default 0.1); `target` default 0.3 (matches Manhattan). Nudge edges inherit `phi` (benign).
- **`jacobian.output_jacobian` is used ONLY in the Task-2 correctness test**, never in the rule.
- Commit trailer on every commit: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## File Structure

- **`coupled.py`** (create) — the whole rule + driver: `free_voltages`, `nudged_solve`, `coupled_update`, `coupled_step`, `train_coupled`, `run_bracket`, `main`, and the module constant `_SIGMA`.
- **`tests/test_coupled.py`** (create) — nudge-changes-equilibrium, the FD-direction correctness anchor, the audit record, the `y=x1` smoke, and a tiny `run_bracket` shape test.
- **`coupled_parity3.json`** (driver output, committed in Task 5).
- **`docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`** (Task 5).

No other files change.

---

## Task 1: Free and nudged relaxations

**Files:**
- Create: `coupled.py` (module docstring + imports + `free_voltages` + `nudged_solve`)
- Test: `tests/test_coupled.py` (create)

**Interfaces:**
- Consumes: `solver.solve_batched(edges, node_volts, floating, phi, dphi)`; `crossbar.edges_from_params(topo, g)`, `crossbar.assemble_node_volts(topo, X, V_drive)`; `topo.n_nodes`, `topo.floating`, `topo.readout` (= `(outp, outn)` for `build_full_diff`).
- Produces:
  - `free_voltages(topo, g, X, phi, dphi, V_drive) -> V (P, n_nodes)`.
  - `nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target) -> V (P, n_nodes+2)` — the last two columns are the clamped target rails; trainable-edge `(a,b)` indices are `< n_nodes` and read identically from both solves.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_coupled.py
import numpy as np
import coupled as coup
import crossbar as cb
import task


def test_free_voltages_match_forward_readout():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = 0.5 * (0.1 + 10.0) + 0.02 * (10.0 - 0.1) * rng.normal(size=topo.n_params)
    g = np.clip(g, 0.1, 10.0)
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
    assert np.allclose(Vn0[:, :topo.n_nodes], Vf, atol=1e-9)


def test_nudge_pulls_output_toward_target():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    outp, outn = topo.readout
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.5, target=0.3)
    vout_f = Vf[:, outp] - Vf[:, outn]
    vout_n = Vn[:, outp] - Vn[:, outn]
    t = 0.3 * y
    # nudged output is closer to the per-pattern target than the free output (where they differ)
    moved = ~np.isclose(vout_f, t)
    assert np.all(np.abs(vout_n - t)[moved] <= np.abs(vout_f - t)[moved] + 1e-9)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'coupled'`.

- [ ] **Step 3: Implement the top of `coupled.py`**

```python
"""Coupled learning / equilibrium propagation on the differential memristive crossbar -- the FULLY
co-located rule (Verdict #3). Two physical Kirchhoff relaxations (free + output-nudged) on the existing
solver give a LOCAL per-edge update Delta g ~ (1/beta)(s_nudged - s_free), s = phi(dV)*dV^2; no CPU
gradient is used. Bracketed against the half-co-located Manhattan rule. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-19-stage4-coupled-design.md."""
import json

import numpy as np

from crossbar import edges_from_params, assemble_node_volts, forward, build_full_diff, make_read_nonlinearity
from solver import solve_batched
from memristor import apply_pulse, apply_drift, DeviceConfig, IDEAL
from task import parity3_data, separation, verdict
from manhattan import init_conductances, evaluate_separation, train

# Global sign of the contrastive update (eqprop convention). Set empirically by the Task-2 FD-direction
# check: the value that makes Delta g align with the descent direction -dE/dg. Derivation suggests -1.
_SIGMA = -1.0


def free_voltages(topo, g, X, phi, dphi, V_drive):
    """Free-phase equilibrium node voltages (inputs clamped, hidden+outputs floating) -- the same solve
    as crossbar.forward, returning ALL node voltages (P, n_nodes)."""
    edges = edges_from_params(topo, g)
    V0 = assemble_node_volts(topo, X, V_drive)
    return solve_batched(edges, V0, topo.floating, phi, dphi)


def nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target):
    """Nudged-phase equilibrium: two weak conductance edges (beta) pull the differential output toward
    the per-pattern target. Adds two clamped target rails as new nodes n_nodes, n_nodes+1; returns
    (P, n_nodes+2). Trainable-edge (a,b) indices are < n_nodes, read identically from free and nudged."""
    outp, outn = topo.readout
    n = topo.n_nodes
    node_p, node_n = n, n + 1
    edges = edges_from_params(topo, g) + [(outp, node_p, float(beta)), (outn, node_n, float(beta))]
    X = np.asarray(X, float)
    P = X.shape[0]
    V0 = np.full((P, n + 2), np.nan)
    V0[:, :n] = assemble_node_volts(topo, X, V_drive)        # inputs/ground clamped, hidden+out = nan
    yv = np.asarray(y, float)
    V0[:, node_p] = 0.5 * target * yv                        # +half-target rail (per pattern)
    V0[:, node_n] = -0.5 * target * yv                       # -half-target rail (symmetric about 0)
    return solve_batched(edges, V0, topo.floating, phi, dphi)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_coupled.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add free + nudged Kirchhoff relaxations (Stage 4a)\n\nReuses solve_batched unmodified; nudge = two weak conductance edges to\nclamped per-pattern target rails. beta=0 reproduces the free solve.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 2: The local coupled-learning update + correctness anchor

**Files:**
- Modify: `coupled.py` (add `coupled_update`)
- Test: `tests/test_coupled.py` (add the FD-direction check — the crux)

**Interfaces:**
- Consumes: `free_voltages`, `nudged_solve`, `_SIGMA`, `topo.param_edges` (list of `(a, b, idx)`); in the test only, `jacobian.output_jacobian`.
- Produces: `coupled_update(topo, g, X, y, phi, dphi, V_drive, beta=0.1, target=0.3) -> dg (n_params,)` — the per-edge descent update `_SIGMA/beta · Σ_patterns[ s^N − s^F ]`, `s = phi(ΔV)·ΔV²`. Same call shape as a Manhattan-style update so it drops into the training loop.

- [ ] **Step 1: Write the failing test (the correctness anchor)**

```python
# add to tests/test_coupled.py
import jacobian as jac


def test_coupled_update_points_down_the_loss_gradient():
    # On a tiny net, the locally-computed coupled update must align with the TRUE descent
    # direction -dE/dg (E = 1/2 sum (V_out - target*y)^2). output_jacobian is used ONLY here.
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = np.clip(5.0 + 0.5 * rng.normal(size=topo.n_params), 0.1, 10.0)
    beta, target = 0.05, 0.3
    dg = coup.coupled_update(topo, g, X, y, phi, dphi, 1.5, beta=beta, target=target)
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    gradE = (out - target * y) @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5)
    descent = -gradE
    cos = float(dg @ descent / (np.linalg.norm(dg) * np.linalg.norm(descent) + 1e-12))
    assert cos > 0.3            # a correct impl aligns strongly; (0,0.3) => investigate, do NOT lower
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled.py::test_coupled_update_points_down_the_loss_gradient -q`
Expected: FAIL with `AttributeError: module 'coupled' has no attribute 'coupled_update'`.

- [ ] **Step 3: Implement `coupled_update`**

```python
def coupled_update(topo, g, X, y, phi, dphi, V_drive, beta=0.1, target=0.3):
    """Local contrastive update Delta g ~ _SIGMA/beta * sum_patterns[ s_nudged - s_free ], with the
    per-edge quantity s = phi(dV)*dV^2 (= dP/dg). No CPU gradient; only per-edge voltage drops from the
    two physical relaxations. Returns the descent update per trainable edge (n_params,)."""
    Vf = free_voltages(topo, g, X, phi, dphi, V_drive)
    Vn = nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target)
    dg = np.zeros(topo.n_params)
    for (a, b, idx) in topo.param_edges:
        dVf = Vf[:, a] - Vf[:, b]
        dVn = Vn[:, a] - Vn[:, b]
        sf = np.asarray(phi(dVf), float) * dVf ** 2
        sn = np.asarray(phi(dVn), float) * dVn ** 2
        dg[idx] = _SIGMA * float(np.sum(sn - sf)) / beta
    return dg
```

- [ ] **Step 4: Run the test; determine `_SIGMA`**

Run: `python -m pytest tests/test_coupled.py::test_coupled_update_points_down_the_loss_gradient -q`
Expected: PASS with `_SIGMA = -1.0`.
**If it FAILS with a strongly NEGATIVE cosine** (≈ the same magnitude, opposite sign): the eqprop sign
convention is the other way — set `_SIGMA = +1.0` and re-run; it should pass. This is the one empirical
detail; the sign is whichever makes the local rule descend the loss.
**If the cosine is small and positive (0 < cos ≤ 0.3):** do NOT lower the threshold. Report
`DONE_WITH_CONCERNS` with the measured cosine at `beta=0.05` and `beta=0.01` (it should rise as `beta`
shrinks) — it may be a real finding that coupled learning aligns only weakly under the read nonlinearity,
which the controller will adjudicate.

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add local coupled-learning update + FD-direction anchor (Stage 4a)\n\nDelta g ~ sigma/beta * sum(s_nudged - s_free), s = phi*dV^2. Verified to\npoint down the true loss gradient (cosine vs -dE/dg). No CPU gradient in\nthe rule; output_jacobian used only in the test.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 3: Step, training loop, audit, and smoke

**Files:**
- Modify: `coupled.py` (add `coupled_step`, `train_coupled`)
- Test: `tests/test_coupled.py` (add audit + `y=x1` smoke)

**Interfaces:**
- Consumes: `coupled_update`; `memristor.apply_pulse`, `memristor.apply_drift`; `manhattan.init_conductances`, `manhattan.evaluate_separation`; `crossbar.forward`, `task.separation`.
- Produces:
  - `coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, beta=0.1, target=0.3) -> (g_new, audit)`.
  - `train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, beta=0.1) -> {"g","separation","final_separation","curve","audit"}` — same result keys as `manhattan.train` so `run_bracket` can treat both uniformly.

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
    _, audit = coup.coupled_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng, beta=0.1, target=0.3)
    assert audit["rule"] == "coupled_learning"
    assert audit["error_site"] == "on_array_local"
    assert audit["increment_site"] == "physical_pulse"


def test_smoke_coupled_learns_symmetry_compatible_task():
    # y = x1 is negation-antisymmetric (odd-net compatible) and linearly separable; the fully-local rule
    # should drive separation positive. Parity-3 OUTCOME is measured by run_bracket, not asserted here.
    X = np.array([[1 - 2 * ((i >> b) & 1) for b in range(3)] for i in range(8)], float)
    y = X[:, 0]
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    res = coup.train_coupled(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0, target=0.3, beta=0.1)
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "coupled_learning"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled.py -q -k "audit or smoke"`
Expected: FAIL with `AttributeError: module 'coupled' has no attribute 'coupled_step'`.

- [ ] **Step 3: Implement `coupled_step` and `train_coupled`**

```python
def coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, beta=0.1, target=0.3):
    """One full-batch coupled-learning update. dg is already the descent direction (sign baked in via
    _SIGMA), so potentiate where dg>0, depress where dg<0. Same device path as the Manhattan rule."""
    dg = coupled_update(topo, g, X, y, phi, dphi, V_drive, beta=beta, target=target)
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


def train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, beta=0.1):
    """Full-batch coupled-learning training. Records best-so-far and final-state separation. Reported,
    not asserted. Result keys mirror manhattan.train so run_bracket can treat both rules uniformly."""
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep = -np.inf
    best_g = g.copy()
    for _ in range(n_epochs):
        g, audit = coupled_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, beta=beta, target=target)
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
Expected: PASS (all coupled tests). If the smoke's `separation > 0` is flaky, raise `n_epochs` to 800 — do not lower the `> 0.0` bar.

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add coupled_step + train_coupled + audit/smoke (Stage 4a)\n\nSign-pulse application via the same apply_pulse as Manhattan; fully-local\naudit. Smoke (y=x1) learns; result keys mirror manhattan.train.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 4: The bracket driver

**Files:**
- Modify: `coupled.py` (add `run_bracket`, `main`)
- Test: `tests/test_coupled.py` (tiny shape test)

**Interfaces:**
- Consumes: `train_coupled`, `manhattan.train`, `manhattan.evaluate_separation`, `task.verdict`, `crossbar.build_full_diff`/`make_read_nonlinearity`, `memristor.DeviceConfig`.
- Produces: `run_bracket(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), cfg=None, beta=0.1, target=0.3) -> dict` with keys `{"H","a","n_epochs","n_seeds","beta","manhattan","coupled"}`, where each of `manhattan`/`coupled` is `{"sep_mean","final_mean","frac_pass","audit"}`. `main()` prints a table and dumps `coupled_parity3.json`.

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
    seeds = list(seeds)
    man = _bracket_sweep(train, topo, X, y, phi, dphi, V_drive, cfg, n_epochs, seeds, target)
    cou = _bracket_sweep(train_coupled, topo, X, y, phi, dphi, V_drive, cfg, n_epochs, seeds, target,
                         beta=beta)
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
Expected: PASS (all modules; the 40 existing tests + the new `test_coupled.py`). Suite stays well under ~2 min.

- [ ] **Step 5: Commit**

```bash
git add coupled.py tests/test_coupled.py
git commit -m "$(printf 'Add Stage-4 bracket driver (Verdict #3)\n\nrun_bracket + main(): half-co-located Manhattan vs fully-co-located\ncoupled learning on parity-3, matched everything -> coupled_parity3.json.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 5: Run the bracket, record Verdict #3

**Files:**
- Create: `coupled_parity3.json` (driver output)
- Create: `docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md`
- Possibly modify: `coupled.py` (`beta` default only, if tuning is needed)

Measurement + reporting; no outcome is asserted.

- [ ] **Step 1: Run the full driver**

Run: `python coupled.py`
Expected: prints the bracket table; writes `coupled_parity3.json`. Runtime is a few minutes (two rules × 10 seeds × 300 epochs; coupled does two solves per epoch, so it is ~2–3× a Manhattan run).

- [ ] **Step 2: Sanity-check / tune `beta`**

Open `coupled_parity3.json`. The coupled `frac_pass`/`sep_mean` should be a sensible bracket of Manhattan (it may match, trail, or — if `phi` degrades the contrastive gradient — foreclose). If coupled separation is ~0 or negative across all seeds, try `beta` ∈ {0.05, 0.2, 0.5} (re-run `python coupled.py` after editing the `run_bracket`/`main` default), since the nudge amplitude trades signal strength against gradient fidelity. Record the chosen `beta` (the JSON already dumps it). Do NOT tune to force a PASS — report whatever it is.

- [ ] **Step 3: Write the findings doc (Observed / Interpretation strictly separate)**

Create `docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md` with:
- **Observed:** the bracket table (manhattan vs coupled: `sep_mean`, `final_mean`, `frac_pass`), `beta`, seed/epoch counts, both audit records; and the Task-2 cosine alignment (the measured `Δg`-vs-`−∂E/∂g` cosine, and the empirically-set `_SIGMA`).
- **Interpretation:** the **audit bracket** — does fully-co-located learning (no CPU gradient) match / trail / foreclose vs the half-co-located baseline, and by how much? State the `on_array_local` vs `off_array_cpu` distinction explicitly and honestly (the simulation computes the local quantities on the host; the claim is *physical co-locatability* of a local per-edge quantity, vs Manhattan's inherently global Jacobian). Confirm or correct the `s = phi·ΔV²` vs spec-§5.2 `g·phi·ΔV²` erratum from the FD check. Note `beta`'s role and any `phi`-degradation of the contrastive gradient. Verdict #3 status.
- Keep the two sections labelled and unmixed.

- [ ] **Step 4: Verify the suite is still green**

Run: `python -m pytest -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add coupled_parity3.json docs/superpowers/findings/2026-06-20-stage4-coupled-findings.md coupled.py
git commit -m "$(printf 'Record Stage-4 coupled-learning findings + Verdict #3 (coupled_parity3.json)\n\nThe audit bracket: fully-co-located coupled learning vs half-co-located\nManhattan on parity-3. Audit: error_site on_array_local vs off_array_cpu.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Self-Review

**1. Spec coverage:**
- §1 Verdict #3 (audit bracket) → Tasks 4–5. Audit flip `off_array_cpu`→`on_array_local` → Task 3 (audit) + Task 4 (both labels in JSON). ✓
- §2.1 free phase → Task 1 (`free_voltages`). ✓
- §2.2 nudge (2 weak edges to clamped ±½·target·y rails, no solver change, target=0.3) → Task 1 (`nudged_solve`). ✓
- §2.3 local update `s=phi·ΔV²`, sign `_SIGMA` empirical, erratum flagged → Task 2. ✓
- §2.4 sign-pulse application + audit → Task 3 (`coupled_step`). ✓
- §3 differential auto-handling + odd-symmetry smoke (`y=x1`) → Task 3 smoke. ✓
- §4 FD-direction correctness anchor (cosine vs `−∂E/∂g`, `output_jacobian` only here) → Task 2. ✓
- §5 bracket experiment + metric (`frac_pass`/`sep_mean`/final) → Task 4 (`run_bracket`). ✓
- §6.1 modules (`coupled.py` only; reuse, no behavior change to existing) → all tasks. ✓
- §6.2 tests (nudge-changes-equilibrium, FD-direction, audit, `y=x1` smoke) → Tasks 1–4. ✓
- §6.3 split 4a (Tasks 1–3) / 4b (Tasks 4–5). ✓

**2. Placeholder scan:** No `TBD`/`TODO`/"handle edge cases"/"similar to Task N". Every code step has complete code. The only data-driven values are `_SIGMA` (fixed by the Task-2 check, default `-1.0` given) and `beta` (tuned in Task 5 if needed) — both are measurement steps with concrete starting values, not placeholders.

**3. Type consistency:**
- `coupled_update(topo,g,X,y,phi,dphi,V_drive,beta=0.1,target=0.3)` — same in Task 2 def, Task 3 caller, Task 2 test. ✓
- `train_coupled(...)` returns `{"g","separation","final_separation","curve","audit"}` — mirrors `manhattan.train`; consumed by `_bracket_sweep` (uses `res["audit"]`, `res["final_separation"]`, `res["g"]`). ✓
- `nudged_solve` returns `(P, n_nodes+2)`; `coupled_update` reads `Vn[:, a]` with `a < n_nodes` (param edges) — safe. ✓
- `run_bracket` return keys match the Task-4 test assertions and the `main()` reads (`res[name]["sep_mean"|"final_mean"|"frac_pass"|"audit"]`). ✓
- `_bracket_sweep` passes `beta` via `**kw` only for `train_coupled`; `manhattan.train` is called with no `beta` (its signature has no `beta`). ✓
