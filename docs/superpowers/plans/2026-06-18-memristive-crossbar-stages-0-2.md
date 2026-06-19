# Memristive Crossbar — Stages 0–2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the physical differential memristive-crossbar forward pass, a gateable compact device model, and a Manhattan in-situ learning rule, then measure whether parity-3 is learnable against representability (DE) and learnability (SGD) ceilings — Verdict #1.

**Architecture:** A monolithic differential conductance graph (two positive subnetworks, `V_out = V⁺ − V⁻`) is solved by a batched Newton Kirchhoff solver vendored from `self-assembly`. The memristor's own even read-I–V curvature `phi` supplies the nonlinearity. Training drives the array forward (physics), computes the error sign off-array on CPU via the analytic output Jacobian (audited), and applies fixed-amplitude programming pulses whose physical `dg/dt` (the compact device model, with individually switch-off-able non-idealities) performs the weight change.

**Tech Stack:** Python 3, NumPy, SciPy (`differential_evolution`), pytest. No other dependencies.

## Global Constraints

- **Self-contained:** write only inside `02-memristive-crossbar\`. Read `F:\science-projects\self-assembly` read-only. Do **not** import from `self-assembly` at runtime — vendor needed modules into `02/` with a provenance header. Do not touch `00-shared-harness` or siblings `03`–`05`.
- **House code pattern:** small focused modules; functions return numbers; each driver exposes a `main()` that prints a table and dumps JSON; one pytest module per source module.
- **Audit hook:** every learning result records *who computed the update* — physics (on-array) vs CPU (off-array). The Manhattan rule's label is fixed: *error sign off-array (CPU, output Jacobian); increment physical (programming pulse).*
- **Record, don't assert, outcomes:** tests assert mechanics + a low-bar smoke check only. Parity-3 PASS/BOUNDARY/FORECLOSE is measured and dumped by the driver, never asserted (foreclosure is a valid result).
- **Verdict thresholds:** two-sided `separation`; SNR = separation / read-noise floor; PASS ≥ `k=3`, AMBIGUOUS 1–`k`, FORECLOSE < 1 or overlapping.
- **Commit cadence:** commit after each task's tests pass. Commit/push only as already authorized by the user. Co-author trailer: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Parity-3 encoding:** `±1` inputs, label `y = x1·x2·x3` (from `task.parity3_data`).
- **Provenance header** for every vendored file:
  ```python
  # VENDORED from F:\science-projects\self-assembly\<source>.py (read-only upstream), 2026-06-18.
  # Kept self-contained for parallel 02-05 execution. Do not edit to diverge silently;
  # re-vendor if upstream changes. See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md.
  ```

---

## File Structure

| File | Responsibility | Origin |
|---|---|---|
| `solver.py` | batched Newton Kirchhoff forward solve | vendor verbatim (`stage2_solver.py`) |
| `task.py` | parity-3 data, `separation`, `margin`, `verdict` | vendor subset (`stage1_network.py`) |
| `crossbar.py` | differential topology builders, forward, read-nonlinearity, null anchor | new (adapted from `stage2_diff_net.py`) |
| `jacobian.py` | analytic output Jacobian `dV_out/dg` | vendor adapted (`stage2_grad.py`) |
| `ceilings.py` | DE representability ceiling + SGD learnability ceiling | new (adapted `fit_de` / `train_backprop`) |
| `memristor.py` | compact gateable `dg/dt` device model + VTEAM cross-check | new |
| `manhattan.py` | Manhattan in-situ learning loop + audit + experiment driver | new |
| `tests/test_*.py` | one test module per source module | new |

`coupled.py` (eqprop) and `ablation.py` are **out of scope** for this plan — stages 3–4, separate plans.

---

## Task 1: Vendor the Kirchhoff forward solver (`solver.py`)

**Files:**
- Create: `solver.py`
- Test: `tests/test_solver.py`

**Interfaces:**
- Produces: `assemble_laplacian(edges, V, weight_fn) -> (P,n,n)`; `solve_batched(edges, node_volts, floating, phi, dphi, max_iter=60, tol=1e-11) -> (P,n)`. `edges` is a list of `(a, b, w)`; `node_volts` is `(P,n)` with `np.nan` at floating nodes; `phi`/`dphi` are vectorized callables with `phi(0)=1`.

- [ ] **Step 1: Write the failing test** — `tests/test_solver.py`

```python
import numpy as np
import solver as sv


def test_linear_matches_analytic_divider():
    # ground(0) --g1=2-- mid(float) --g2=3-- source(1V). V_mid = g2/(g1+g2) = 3/5.
    phi = lambda u: np.ones_like(np.asarray(u, float))
    dphi = lambda u: np.zeros_like(np.asarray(u, float))
    edges = [(0, 1, 2.0), (1, 2, 3.0)]
    node_volts = np.array([[0.0, np.nan, 1.0]])
    V = sv.solve_batched(edges, node_volts, floating=[1], phi=phi, dphi=dphi)
    assert abs(V[0, 1] - 3.0 / 5.0) < 1e-10


def test_bending_phi_residual_is_zero():
    phi = lambda u: 1.0 + 0.1 * np.asarray(u, float) ** 2
    dphi = lambda u: 0.2 * np.asarray(u, float)
    edges = [(0, 1, 1.0), (1, 2, 1.0)]
    node_volts = np.array([[0.0, np.nan, 1.0]])
    V = sv.solve_batched(edges, node_volts, floating=[1], phi=phi, dphi=dphi)
    g1 = 1.0 * phi(V[0, 0] - V[0, 1]); g2 = 1.0 * phi(V[0, 2] - V[0, 1])
    residual = g1 * (V[0, 0] - V[0, 1]) + g2 * (V[0, 2] - V[0, 1])
    assert abs(residual) < 1e-10
    assert 0.0 < V[0, 1] < 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_solver.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'solver'`.

- [ ] **Step 3: Create `solver.py` by copying upstream verbatim under the provenance header**

Copy the **entire** contents of `F:\science-projects\self-assembly\stage2_solver.py` (the `assemble_laplacian` and `solve_batched` functions, unchanged) into `solver.py`, prefixed with the provenance header from Global Constraints. The full body to reproduce:

```python
# VENDORED from F:\science-projects\self-assembly\stage2_solver.py (read-only upstream), 2026-06-18.
# Kept self-contained for parallel 02-05 execution. Do not edit to diverge silently;
# re-vendor if upstream changes. See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md.
"""Batched Newton Kirchhoff forward solve for a conductance network.
Edges carry conductance g(dV) = w*phi(V_a - V_b); node voltages solve current conservation at floating
nodes. Newton uses the analytic dynamic-Laplacian Jacobian (g_dyn = w*(phi + dV*dphi)), vectorized over
all input patterns at once."""
import numpy as np


def assemble_laplacian(edges, V, weight_fn):
    """Batched conductance Laplacian (P, n, n). weight_fn(u, w) -> (P,) conductance for edge weight w
    and per-pattern bias u = V_a - V_b. (L @ V)[:, n] = sum_b g_nb (V_n - V_b) = net current out of n."""
    P, n = V.shape
    L = np.zeros((P, n, n))
    for (a, b, w) in edges:
        u = V[:, a] - V[:, b]
        g = np.asarray(weight_fn(u, w), float)
        L[:, a, a] += g; L[:, b, b] += g
        L[:, a, b] -= g; L[:, b, a] -= g
    return L


def solve_batched(edges, node_volts, floating, phi, dphi, max_iter=60, tol=1e-11):
    """Node voltages by Newton on the Kirchhoff residual with the analytic dynamic-Laplacian Jacobian,
    batched over all patterns. node_volts: (P, n) with np.nan at floating nodes. Returns (P, n)."""
    V = np.array(node_volts, float)
    P, n = V.shape
    fset = set(int(i) for i in floating)
    fidx = np.array(sorted(fset), int)
    fixed = np.array([i for i in range(n) if i not in fset], int)
    V[:, fidx] = 0.0

    # warm start: one linear solve with g = w (phi == 1)
    L0 = assemble_laplacian(edges, V, lambda u, w: np.full(u.shape, float(w)))
    Lff0 = L0[:, fidx[:, None], fidx[None, :]]
    Lfb0 = L0[:, fidx[:, None], fixed[None, :]]
    rhs0 = -np.einsum('pij,pj->pi', Lfb0, V[:, fixed])
    V[:, fidx] = np.linalg.solve(Lff0, rhs0[..., None])[..., 0]

    g_fn = lambda u, w: float(w) * np.asarray(phi(u), float)
    gdyn_fn = lambda u, w: float(w) * (np.asarray(phi(u), float) + u * np.asarray(dphi(u), float))

    last = np.inf
    for _ in range(max_iter):
        Lg = assemble_laplacian(edges, V, g_fn)
        R = np.einsum('pij,pj->pi', Lg, V)[:, fidx]          # residual current at floating nodes
        last = float(np.max(np.abs(R)))
        if last < tol:
            return V
        Jd = assemble_laplacian(edges, V, gdyn_fn)
        Jff = Jd[:, fidx[:, None], fidx[None, :]]
        dVf = np.linalg.solve(Jff, (-R)[..., None])[..., 0]
        V[:, fidx] += dVf
    raise RuntimeError(f"solve_batched did not converge in {max_iter} iters (max|residual|={last:.2e})")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_solver.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add solver.py tests/test_solver.py
git commit -m "Vendor batched Kirchhoff forward solver (solver.py)"
```

---

## Task 2: Vendor the task + verdict metrics (`task.py`)

**Files:**
- Create: `task.py`
- Test: `tests/test_task.py`

**Interfaces:**
- Produces: `parity3_data() -> (X (8,3) ±1, y (8,) ±1)`; `margin(out, y) -> float`; `separation(out, y) -> float` (two-sided, >0 iff a threshold separates either polarity); `verdict(separation, floor, k=3.0) -> dict` with keys `status` ∈ {PASS, AMBIGUOUS, FORECLOSE}, `snr`, `separation`, `floor`.

- [ ] **Step 1: Write the failing test** — `tests/test_task.py`

```python
import numpy as np
import task


def test_parity3_data_shape_and_labels():
    X, y = task.parity3_data()
    assert X.shape == (8, 3) and y.shape == (8,)
    assert set(np.unique(X)) <= {-1.0, 1.0}
    assert np.allclose(y, np.prod(X, axis=1))


def test_separation_positive_when_classes_split_either_polarity():
    y = np.array([1.0, 1.0, -1.0, -1.0])
    assert task.separation(np.array([2.0, 3.0, -1.0, -0.5]), y) > 0      # + above -
    assert task.separation(np.array([-2.0, -3.0, 1.0, 0.5]), y) > 0      # sign flip is free
    assert task.separation(np.array([1.0, -1.0, 0.5, -0.5]), y) <= 0     # overlapping


def test_verdict_thresholds():
    assert task.verdict(0.0, 0.1)["status"] == "FORECLOSE"     # overlap
    assert task.verdict(0.9, 1.0)["status"] == "FORECLOSE"     # snr < 1
    assert task.verdict(2.0, 1.0)["status"] == "AMBIGUOUS"     # 1 <= snr < 3
    assert task.verdict(5.0, 1.0)["status"] == "PASS"          # snr >= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_task.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'task'`.

- [ ] **Step 3: Create `task.py`** (subset extracted verbatim from `stage1_network.py`)

```python
# VENDORED from F:\science-projects\self-assembly\stage1_network.py (read-only upstream), 2026-06-18.
# Kept self-contained for parallel 02-05 execution. Do not edit to diverge silently;
# re-vendor if upstream changes. See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md.
"""Parity-3 task data and the two-sided separation / SNR verdict metrics."""
import numpy as np


def parity3_data():
    """8 parity-3 patterns in +/-1 encoding; label y = x1*x2*x3."""
    X = np.array([[1 - 2 * ((i >> b) & 1) for b in range(3)] for i in range(8)], float)
    y = np.prod(X, axis=1)
    return X, y


def margin(out, y):
    """Signed one-polarity class separation: min over y=+1 of out, minus max over y=-1 of out."""
    pos = out[np.asarray(y) > 0]
    neg = out[np.asarray(y) < 0]
    return float(np.min(pos) - np.max(neg))


def separation(out, y):
    """TWO-SIDED separability: > 0 iff a threshold separates the classes in EITHER polarity,
    <= 0 iff the classes OVERLAP. = max( min(+)-max(-) , min(-)-max(+) )."""
    out = np.asarray(out, float)
    yy = np.asarray(y)
    pos, neg = out[yy > 0], out[yy < 0]
    return float(max(np.min(pos) - np.max(neg), np.min(neg) - np.max(pos)))


def verdict(separation, floor, k=3.0):
    """Budget verdict from the two-sided separation vs the readout-noise floor.
    separation <= 0 (overlap) => FORECLOSE. Else SNR = separation/floor:
    PASS (>= k), AMBIGUOUS (1 <= SNR < k), FORECLOSE (< 1)."""
    if separation <= 0.0:
        return {"status": "FORECLOSE", "snr": 0.0, "separation": float(separation), "floor": float(floor)}
    snr = separation / floor if floor > 0 else float("inf")
    status = "PASS" if snr >= k else ("FORECLOSE" if snr < 1.0 else "AMBIGUOUS")
    return {"status": status, "snr": float(snr), "separation": float(separation), "floor": float(floor)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_task.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add task.py tests/test_task.py
git commit -m "Vendor parity-3 task data + two-sided separation/verdict metrics (task.py)"
```

---

## Task 3: Differential crossbar topology + forward (`crossbar.py`)

**Files:**
- Create: `crossbar.py`
- Test: `tests/test_crossbar.py`

**Interfaces:**
- Consumes: `solver.solve_batched`.
- Produces:
  - `Topology` dataclass with fields `name, n_nodes, floating (list), readout (tuple), n_params (int), param_edges (list of (a,b,idx)), const_edges (list of (a,b,value))`.
  - `build_full_diff(H, g_leak=1.0) -> Topology` (two positive subnets, `readout=(outp,outn)`, `n_params=10*H`).
  - `build_single_rail(H, g_leak=1.0) -> Topology` (monotone control, `readout=(out,)`, `n_params=5*H`).
  - `edges_from_params(topo, params) -> list[(a,b,w)]`.
  - `assemble_node_volts(topo, X, V_drive) -> (P, n_nodes)`.
  - `readout_value(topo, V) -> (P,)`.
  - `forward(topo, params, X, phi, dphi, V_drive) -> (P,)`.
  - `make_read_nonlinearity(a) -> (phi, dphi)` where `phi(u)=1+a*u**2`, `dphi(u)=2*a*u`, `phi(0)=1`. `a` is the device read-I–V curvature strength; `a=0` is Ohmic (linear).
  - `null_anchor(topo, X, w_lo, w_hi, phi, dphi, V_drive) -> (P,)` — all params at the mid-span baseline.

- [ ] **Step 1: Write the failing test** — `tests/test_crossbar.py`

```python
import numpy as np
import crossbar as cb
import task


def test_make_read_nonlinearity_phi0_is_one():
    phi, dphi = cb.make_read_nonlinearity(0.1)
    assert abs(phi(0.0) - 1.0) < 1e-12
    assert abs(dphi(0.0) - 0.0) < 1e-12
    assert phi(2.0) > 1.0                       # even curvature raises conductance off-zero


def test_full_diff_param_count_and_readout():
    topo = cb.build_full_diff(3)
    assert topo.n_params == 10 * 3
    assert len(topo.readout) == 2               # differential: V_out = V[outp] - V[outn]


def test_forward_matches_hand_solved_divider_single_rail_H1():
    # Single hidden node, Ohmic phi: a tiny resistive ladder whose output we can sanity-bound.
    topo = cb.build_single_rail(1)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 0.0, 0.0]])
    g = np.ones(topo.n_params)                  # all unit conductances
    out = cb.forward(topo, g, X, phi, dphi, V_drive=1.0)
    assert np.isfinite(out[0]) and 0.0 <= out[0] <= 1.0   # bounded by the driven inputs/ground


def test_null_anchor_has_near_zero_separation_on_parity3():
    # Uniform conductances (no differentiation) must NOT separate parity-3:
    # confirms the weights, not the topology, do the separating.
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.3)
    X, y = task.parity3_data()
    out = cb.null_anchor(topo, X, 0.2, 1.8, phi, dphi, V_drive=1.5)
    assert task.separation(out, y) < 1e-6


def test_single_rail_is_monotone_in_each_input():
    # The maximum-principle wall: positive conductances => output monotone in every input.
    topo = cb.build_single_rail(4)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    rng = np.random.default_rng(0)
    g = rng.uniform(0.2, 1.8, topo.n_params)
    base = np.array([[0.0, 0.0, 0.0]])
    hi = np.array([[1.0, 0.0, 0.0]])
    o_base = cb.forward(topo, g, base, phi, dphi, 1.0)[0]
    o_hi = cb.forward(topo, g, hi, phi, dphi, 1.0)[0]
    assert o_hi >= o_base - 1e-9                # raising an input cannot lower the (single-rail) output
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_crossbar.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'crossbar'`.

- [ ] **Step 3: Create `crossbar.py`** (topology + forward adapted from `stage2_diff_net.py`; `params` are the positive conductances)

```python
"""Differential memristive-crossbar topologies and forward pass.
Adapted from F:\\science-projects\\self-assembly\\stage2_diff_net.py (read-only upstream): the
trainable params here are the positive edge CONDUCTANCES g (g = w in the solver's g(dV)=w*phi(dV)).
The monolithic graph's nonlinearity is the memristor's even read-I-V curvature phi.
See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md."""
from dataclasses import dataclass

import numpy as np

from solver import solve_batched


@dataclass
class Topology:
    name: str
    n_nodes: int
    floating: list
    readout: tuple              # (node,) single-rail or (plus, minus) differential
    n_params: int
    param_edges: list           # (a, b, param_index)
    const_edges: list           # (a, b, value)


def build_single_rail(H, g_leak=1.0):
    """Nodes 0,1,2=inputs; 3=ground; 4..3+H=hidden; 4+H=out. Params W1(H*3), b1(H), w2(H). Monotone."""
    out = 4 + H
    pe, c = [], [(out, 3, g_leak)]
    for h in range(H):
        for i in range(3):
            pe.append((i, 4 + h, 3 * h + i))            # W1
        pe.append((3, 4 + h, 3 * H + h))                # b1
        pe.append((4 + h, out, 4 * H + h))              # w2
    return Topology("single_rail", 5 + H, list(range(4, 4 + H)) + [out], (out,), 5 * H, pe, c)


def build_full_diff(H, g_leak=1.0):
    """Two independent positive subnetworks sharing inputs. + subnet: hidden 4..3+H, outp=4+H.
    - subnet: hidden 5+H..4+2H, outn=5+2H. Params: + (W1p,b1p,w2p)=5H, then - (W1n,b1n,w2n)=5H.
    V_out = V[outp] - V[outn]."""
    outp = 4 + H
    h2_base = 5 + H
    outn = 5 + 2 * H
    pe, c = [], [(outp, 3, g_leak), (outn, 3, g_leak)]
    for h in range(H):                                  # + subnet (param base 0)
        for i in range(3):
            pe.append((i, 4 + h, 3 * h + i))
        pe.append((3, 4 + h, 3 * H + h))
        pe.append((4 + h, outp, 4 * H + h))
    b = 5 * H                                           # - subnet (param base 5H)
    for h in range(H):
        hn = h2_base + h
        for i in range(3):
            pe.append((i, hn, b + 3 * h + i))
        pe.append((3, hn, b + 3 * H + h))
        pe.append((hn, outn, b + 4 * H + h))
    floating = list(range(4, 4 + H)) + [outp] + list(range(h2_base, h2_base + H)) + [outn]
    return Topology("full_diff", 6 + 2 * H, floating, (outp, outn), 10 * H, pe, c)


def edges_from_params(topo, params):
    p = np.asarray(params, float)
    return topo.const_edges + [(a, b, float(p[idx])) for (a, b, idx) in topo.param_edges]


def assemble_node_volts(topo, X, V_drive):
    X = np.asarray(X, float)
    P = X.shape[0]
    V = np.full((P, topo.n_nodes), np.nan)
    V[:, 0:3] = X * V_drive
    V[:, 3] = 0.0
    return V


def readout_value(topo, V):
    if len(topo.readout) == 1:
        return V[:, topo.readout[0]]
    p, n = topo.readout
    return V[:, p] - V[:, n]


def forward(topo, params, X, phi, dphi, V_drive):
    edges = edges_from_params(topo, params)
    V = assemble_node_volts(topo, X, V_drive)
    Vsol = solve_batched(edges, V, topo.floating, phi, dphi)
    return readout_value(topo, Vsol)


def make_read_nonlinearity(a):
    """Even memristor read-I-V curvature: g_eff(dV) = g * phi(dV), phi(0)=1. a=0 => Ohmic (linear)."""
    a = float(a)
    phi = lambda u: 1.0 + a * np.asarray(u, float) ** 2
    dphi = lambda u: 2.0 * a * np.asarray(u, float)
    return phi, dphi


def null_anchor(topo, X, w_lo, w_hi, phi, dphi, V_drive):
    """All params at the mid-span baseline (no conductance differentiation). Separation ~ 0."""
    w0 = 0.5 * (w_lo + w_hi)
    return forward(topo, np.full(topo.n_params, w0), X, phi, dphi, V_drive)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_crossbar.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add crossbar.py tests/test_crossbar.py
git commit -m "Add differential crossbar topology + forward + read-nonlinearity (crossbar.py)"
```

---

## Task 4: Analytic output Jacobian (`jacobian.py`)

**Files:**
- Create: `jacobian.py`
- Test: `tests/test_jacobian.py`

**Interfaces:**
- Consumes: `solver.assemble_laplacian`, `solver.solve_batched`, `crossbar.edges_from_params`, `crossbar.assemble_node_volts`.
- Produces: `output_jacobian(topo, params, X, phi, dphi, V_drive) -> (P, n_params)` = `dV_out[p]/d params[j]`.

- [ ] **Step 1: Write the failing test** — `tests/test_jacobian.py`

```python
import numpy as np
import jacobian as jac
import crossbar as cb
import task


def test_output_jacobian_matches_finite_difference():
    phi, dphi = cb.make_read_nonlinearity(0.05)
    X, _ = task.parity3_data()
    topo = cb.build_full_diff(3)
    rng = np.random.default_rng(0)
    p = rng.uniform(0.6, 1.4, topo.n_params)
    J = jac.output_jacobian(topo, p, X, phi, dphi, V_drive=1.5)
    eps = 1e-6
    for j in [0, topo.n_params // 2, topo.n_params - 1]:
        pp = p.copy(); pp[j] += eps
        pm = p.copy(); pm[j] -= eps
        fd = (cb.forward(topo, pp, X, phi, dphi, 1.5) - cb.forward(topo, pm, X, phi, dphi, 1.5)) / (2 * eps)
        assert np.allclose(J[:, j], fd, atol=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_jacobian.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'jacobian'`.

- [ ] **Step 3: Create `jacobian.py`** (adapted from `stage2_grad.py`; imports retargeted to `solver`/`crossbar`)

```python
# VENDORED (adapted) from F:\science-projects\self-assembly\stage2_grad.py (read-only upstream), 2026-06-18.
# Imports retargeted to solver/crossbar. Kept self-contained for parallel 02-05 execution.
# See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md.
"""Analytic output Jacobian dV_out/d(conductances) via the implicit function theorem, reusing the
Newton solve's dynamic-Laplacian factorization. Supplies the Manhattan rule's off-array error gradient."""
import numpy as np

from solver import assemble_laplacian, solve_batched
from crossbar import edges_from_params, assemble_node_volts


def output_jacobian(topo, params, X, phi, dphi, V_drive):
    """(P, n_params): dV_out[k]/d params[j]. At the solved voltages, J_ff (dV_f/dw) = -(dR_f/dw).
    Only the edge using params[j] contributes to dR/dw_j, at its two endpoints (current phi(u)*u)."""
    params = np.asarray(params, float)
    edges = edges_from_params(topo, params)
    Vnv = assemble_node_volts(topo, X, V_drive)
    V = solve_batched(edges, Vnv, topo.floating, phi, dphi)
    P, n = V.shape
    fidx = np.array(sorted(int(i) for i in topo.floating), int)
    pos = {node: k for k, node in enumerate(fidx)}      # node -> floating row index

    gdyn = lambda u, w: float(w) * (np.asarray(phi(u), float) + u * np.asarray(dphi(u), float))
    Jd = assemble_laplacian(edges, V, gdyn)
    Jff = Jd[:, fidx[:, None], fidx[None, :]]            # (P, nf, nf)

    nf = len(fidx)
    dRdw = np.zeros((P, nf, topo.n_params))              # +dR_f/dw_j (current sensitivity); negated below
    for (a, b, idx) in topo.param_edges:
        u = V[:, a] - V[:, b]
        s = np.asarray(phi(u), float) * u                # d(current_ab)/d w = phi(u)*u
        if a in pos:
            dRdw[:, pos[a], idx] += s
        if b in pos:
            dRdw[:, pos[b], idx] -= s
    dVf = np.linalg.solve(Jff, -dRdw)                    # (P, nf, n_params)

    sel = np.zeros(nf)
    if len(topo.readout) == 1:
        sel[pos[topo.readout[0]]] = 1.0
    else:
        p_node, n_node = topo.readout
        sel[pos[p_node]] = 1.0; sel[pos[n_node]] = -1.0
    return np.einsum('i,pij->pj', sel, dVf)              # (P, n_params)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_jacobian.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add jacobian.py tests/test_jacobian.py
git commit -m "Add analytic output Jacobian dV_out/dg (jacobian.py)"
```

---

## Task 5: Representability + learnability ceilings (`ceilings.py`)

**Files:**
- Create: `ceilings.py`
- Test: `tests/test_ceilings.py`

**Interfaces:**
- Consumes: `crossbar.forward`, `task.separation`, `task.parity3_data`.
- Produces:
  - `de_ceiling(topo, X, y, w_lo, w_hi, phi, dphi, V_drive, seeds=range(4), maxiter=150) -> dict` with keys `separation` (best two-sided separation an offline optimizer reaches on this topology — the representability ceiling), `params`.
  - `sgd_ceiling(X, y, n_hid=8, seeds=range(20), epochs=4000, lr=0.5) -> dict` with key `frac_solved` (fraction of seeds an idealized tanh-MLP backprop control solves exactly — the learnability ceiling, independent of the crossbar).

- [ ] **Step 1: Write the failing test** — `tests/test_ceilings.py`

```python
import numpy as np
import ceilings as ce
import crossbar as cb
import task


def test_de_separates_a_linearly_separable_toy():
    # A single-rail net trivially separates a monotone (linearly separable) label: y = sign(x0).
    topo = cb.build_single_rail(2)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 0, 0], [1.0, 1.0, 0], [-1.0, 0, 0], [-1.0, -1.0, 0]])
    y = np.sign(X[:, 0])
    res = ce.de_ceiling(topo, X, y, 0.05, 2.0, phi, dphi, V_drive=1.0, seeds=range(2), maxiter=60)
    assert res["separation"] > 0.0


def test_sgd_ceiling_solves_parity3():
    X, y = task.parity3_data()
    res = ce.sgd_ceiling(X, y, n_hid=8, seeds=range(10), epochs=4000, lr=0.5)
    assert res["frac_solved"] >= 0.8        # an ideal gradient comfortably learns parity-3 at H=8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ceilings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ceilings'`.

- [ ] **Step 3: Create `ceilings.py`** (`de_ceiling` adapted from `stage2_diff_net.fit_de`; `sgd_ceiling` adapted from `eqprop_core.train_backprop`, mapping `±1` labels to `{0,1}` for the sigmoid target)

```python
"""Two ceilings for the in-situ learning verdict.
- de_ceiling: offline differential_evolution over the crossbar conductances -> the REPRESENTABILITY
  ceiling (can this topology + read-nonlinearity separate the task at all?). Adapted from
  self-assembly/stage2_diff_net.fit_de.
- sgd_ceiling: an idealized tanh-MLP trained by backprop -> the LEARNABILITY ceiling (what an ideal
  gradient achieves). Adapted from self-assembly/eqprop_core.train_backprop. Crossbar-independent.
See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md."""
import numpy as np
from scipy.optimize import differential_evolution

from crossbar import forward
from task import separation


def de_ceiling(topo, X, y, w_lo, w_hi, phi, dphi, V_drive, seeds=range(4), maxiter=150):
    n = topo.n_params
    w_mid = 0.5 * (w_lo + w_hi)
    bounds = [(w_lo, w_hi)] * n

    def neg_sep(p):
        return -separation(forward(topo, p, X, phi, dphi, V_drive), y)

    best = None
    for s in seeds:
        rng = np.random.default_rng(s)
        pop = rng.uniform(w_lo, w_hi, size=(max(n + 2, 15), n))
        pop[0, :] = w_mid                       # seed the null anchor; DE keeps the best
        r = differential_evolution(neg_sep, bounds, seed=int(s), maxiter=maxiter,
                                   polish=False, init=pop, tol=0.01)
        sep = -r.fun
        if best is None or sep > best["separation"]:
            best = {"separation": float(sep), "params": np.asarray(r.x)}
    return best


def sgd_ceiling(X, y, n_hid=8, seeds=range(20), epochs=4000, lr=0.5):
    """Fraction of seeds where a tanh-hidden / sigmoid-output MLP solves the task exactly under backprop.
    Labels y in {-1,+1} are mapped to targets {0,1}."""
    X = np.asarray(X, float)
    t = (np.asarray(y, float) > 0).astype(float)        # {-1,+1} -> {0,1}
    n_in = X.shape[1]
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    solved = []
    for s in seeds:
        rng = np.random.default_rng(s)
        W1 = rng.normal(0, 0.5, (n_hid, n_in)); b1 = np.zeros(n_hid)
        W2 = rng.normal(0, 0.5, n_hid); b2 = 0.0
        for _ in range(epochs):
            i = rng.integers(len(X))
            x, tt = X[i], t[i]
            a1 = np.tanh(W1 @ x + b1)
            o = sig(W2 @ a1 + b2)
            d2 = (o - tt) * o * (1 - o)
            d1 = (W2 * d2) * (1 - a1 ** 2)
            W2 -= lr * d2 * a1; b2 -= lr * d2
            W1 -= lr * np.outer(d1, x); b1 -= lr * d1
        preds = np.array([sig(W2 @ np.tanh(W1 @ x + b1) + b2) for x in X])
        solved.append(float(np.mean((preds > 0.5) == (t > 0.5)) == 1.0))
    return {"frac_solved": float(np.mean(solved)), "n_seeds": len(solved)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ceilings.py -v`
Expected: PASS (2 passed). (If `test_sgd_ceiling_solves_parity3` is flaky at the boundary, raise `epochs` or `seeds` — do not lower the 0.8 bar.)

- [ ] **Step 5: Commit**

```bash
git add ceilings.py tests/test_ceilings.py
git commit -m "Add DE representability + SGD learnability ceilings (ceilings.py)"
```

---

## Task 6: Compact gateable memristor device model (`memristor.py`)

**Files:**
- Create: `memristor.py`
- Test: `tests/test_memristor.py`

**Interfaces:**
- Produces:
  - `DeviceConfig` (frozen dataclass): `g_min=0.1, g_max=10.0, dG0=0.05, nonlin=2.0, asym=0.5, n_levels=0, sigma_write=0.02, sigma_read=0.01, drift=0.0, g_rest=None`.
  - `IDEAL: DeviceConfig` — all gates off: `nonlin=0.0, asym=1.0, n_levels=0, sigma_write=0.0, sigma_read=0.0, drift=0.0` (linear, symmetric, continuous, noiseless, no drift; bounds retained).
  - `apply_pulse(g, sign, cfg, rng) -> np.ndarray` — one programming pulse per element; `sign>0` potentiate, `sign<0` depress; arrays elementwise.
  - `read_conductance(g, cfg, rng) -> np.ndarray` — `g` plus additive read noise scaled by `sigma_read*(g_max-g_min)`.
  - `apply_drift(g, cfg) -> np.ndarray` — one epoch of retention decay toward `g_rest` (default mid-range).

- [ ] **Step 1: Write the failing test** — `tests/test_memristor.py`

```python
import numpy as np
import memristor as mem


def _cfg(**kw):
    return mem.DeviceConfig(**kw)


def test_potentiation_raises_depression_lowers():
    rng = np.random.default_rng(0)
    cfg = mem.IDEAL
    g = np.array([1.0, 5.0])
    assert np.all(mem.apply_pulse(g, +1, cfg, rng) > g)
    assert np.all(mem.apply_pulse(g, -1, cfg, rng) < g)


def test_bounds_enforce_on_off_ratio():
    rng = np.random.default_rng(0)
    cfg = _cfg(sigma_write=0.0)
    g = np.full(50, cfg.g_max)
    for _ in range(100):
        g = mem.apply_pulse(g, +1, cfg, rng)
    assert np.all(g <= cfg.g_max + 1e-9) and np.all(g >= cfg.g_min - 1e-9)


def test_quantization_yields_discrete_levels():
    rng = np.random.default_rng(0)
    cfg = _cfg(n_levels=4, sigma_write=0.0)
    levels = np.linspace(cfg.g_min, cfg.g_max, 4)
    g = mem.apply_pulse(np.array([3.3, 7.1]), +1, cfg, rng)
    assert np.all(np.min(np.abs(g[:, None] - levels[None, :]), axis=1) < 1e-9)


def test_asymmetry_makes_depression_smaller_in_magnitude():
    rng = np.random.default_rng(0)
    cfg = _cfg(nonlin=0.0, asym=0.5, sigma_write=0.0)
    g = np.array([5.0])
    up = mem.apply_pulse(g, +1, cfg, rng) - g
    down = g - mem.apply_pulse(g, -1, cfg, rng)
    assert down < up                            # asym<1 => depression step smaller

def test_all_gates_off_is_linear_symmetric():
    rng = np.random.default_rng(0)
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])                     # two different states
    up = mem.apply_pulse(g, +1, cfg, rng) - g
    assert np.allclose(up, up[0])                # same step regardless of state (linear)
    down = g - mem.apply_pulse(g, -1, cfg, rng)
    assert np.allclose(up, down)                 # symmetric
    assert np.allclose(up, cfg.dG0 * span)       # step = dG0 in normalized G


def test_drift_decays_toward_rest():
    cfg = _cfg(drift=0.1)
    rest = 0.5 * (cfg.g_min + cfg.g_max)
    assert mem.apply_drift(np.array([cfg.g_max]), cfg)[0] < cfg.g_max
    assert mem.apply_drift(np.array([cfg.g_max]), cfg)[0] > rest


def test_read_noise_has_expected_scale():
    rng = np.random.default_rng(0)
    cfg = _cfg(sigma_read=0.02)
    g = np.full(20000, 5.0)
    r = mem.read_conductance(g, cfg, rng)
    assert abs(np.std(r) - 0.02 * (cfg.g_max - cfg.g_min)) < 0.01
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_memristor.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'memristor'`.

- [ ] **Step 3: Create `memristor.py`**

```python
"""Compact phenomenological memristor model with INDIVIDUALLY GATEABLE non-idealities, so the ablation
can switch each off and recover an ideal device. State is per-edge conductance g; a programming pulse
changes g through dg/dt. Normalized G = (g - g_min)/(g_max - g_min) in [0,1].
Gates (off-value recovers ideal): nonlin (->0), asym (->1), n_levels (->0/continuous), sigma_write (->0),
sigma_read (->0), drift (->0); on/off ratio = g_max/g_min (bounds always enforced).
See docs/superpowers/specs/2026-06-18-memristive-crossbar-design.md."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class DeviceConfig:
    g_min: float = 0.1
    g_max: float = 10.0          # on/off ratio = g_max/g_min
    dG0: float = 0.05            # nominal per-pulse step in normalized G units
    nonlin: float = 2.0          # update-nonlinearity exponent nu; 0 => state-independent (linear)
    asym: float = 0.5            # depression magnitude / potentiation magnitude; 1 => symmetric
    n_levels: int = 0            # conductance quantization levels; 0 => continuous
    sigma_write: float = 0.02    # cycle-to-cycle write noise, in units of dG0 (normalized)
    sigma_read: float = 0.01     # read noise, fraction of the conductance span
    drift: float = 0.0           # per-epoch retention decay toward g_rest
    g_rest: Optional[float] = None   # rest level for drift; None => mid-range


IDEAL = DeviceConfig(nonlin=0.0, asym=1.0, n_levels=0, sigma_write=0.0, sigma_read=0.0, drift=0.0)


def _span(cfg):
    return cfg.g_max - cfg.g_min


def apply_pulse(g, sign, cfg, rng):
    """One programming pulse per element. sign>0 potentiate, sign<0 depress. Returns the new g array."""
    g = np.asarray(g, float)
    G = (g - cfg.g_min) / _span(cfg)
    if sign > 0:
        dG = cfg.dG0 * (1.0 - G) ** cfg.nonlin               # saturating potentiation
    else:
        dG = -cfg.dG0 * cfg.asym * G ** cfg.nonlin           # saturating, asymmetric depression
    if cfg.sigma_write > 0:
        dG = dG + cfg.sigma_write * cfg.dG0 * rng.normal(size=G.shape)
    g_new = cfg.g_min + (G + dG) * _span(cfg)
    np.clip(g_new, cfg.g_min, cfg.g_max, out=g_new)          # bounds (on/off ratio)
    if cfg.n_levels and cfg.n_levels > 0:
        levels = np.linspace(cfg.g_min, cfg.g_max, cfg.n_levels)
        g_new = levels[np.argmin(np.abs(g_new[..., None] - levels), axis=-1)]
    return g_new


def read_conductance(g, cfg, rng):
    """Conductance as seen by a forward read: g plus additive read noise scaled by the span."""
    g = np.asarray(g, float)
    if cfg.sigma_read <= 0:
        return g.copy()
    return g + cfg.sigma_read * _span(cfg) * rng.normal(size=g.shape)


def apply_drift(g, cfg):
    """One epoch of retention decay toward g_rest (default mid-range). drift=0 => no change."""
    g = np.asarray(g, float)
    if cfg.drift <= 0:
        return g.copy()
    rest = cfg.g_rest if cfg.g_rest is not None else 0.5 * (cfg.g_min + cfg.g_max)
    return g + cfg.drift * (rest - g)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_memristor.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add memristor.py tests/test_memristor.py
git commit -m "Add compact gateable memristor device model (memristor.py)"
```

---

## Task 7: VTEAM realism cross-check (`memristor.py` addition)

**Files:**
- Modify: `memristor.py` (append `vteam_pulse_train`)
- Test: `tests/test_memristor.py` (append)

**Interfaces:**
- Produces: `vteam_pulse_train(n_pot, n_dep, V_write=1.2, dt=1.0, params=None) -> np.ndarray` of conductances of length `n_pot+n_dep` — `n_pot` potentiation pulses then `n_dep` depression pulses through a VTEAM state variable. `params` defaults to a Kvatinsky-2015-style dict.

- [ ] **Step 1: Write the failing test** — append to `tests/test_memristor.py`

```python
def test_vteam_pulse_train_monotone_and_bounded():
    g = mem.vteam_pulse_train(n_pot=20, n_dep=20, V_write=1.2)
    assert len(g) == 40
    pot, dep = g[:20], g[19:40]                  # share the turning point
    assert np.all(np.diff(pot) >= -1e-9)         # potentiation non-decreasing
    assert np.all(np.diff(dep) <= 1e-9)          # depression non-increasing
    assert g.min() >= 0.0                         # physical conductance stays non-negative
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_memristor.py::test_vteam_pulse_train_monotone_and_bounded -v`
Expected: FAIL — `AttributeError: module 'memristor' has no attribute 'vteam_pulse_train'`.

- [ ] **Step 3: Append `vteam_pulse_train` to `memristor.py`**

```python
# --- VTEAM realism cross-check (Kvatinsky et al., IEEE TCAS-II 2015) --------------------------------
# Realism anchor only: confirms the phenomenological defaults (asymmetry, nonlinearity, range) sit in a
# device-realistic regime. NOT used as the training substrate.

_VTEAM_DEFAULT = dict(
    w_on=0.0, w_off=3.0,          # internal state bounds (nm)
    g_on=1.0e1, g_off=1.0e-1,     # conductance at w_on / w_off (matches DeviceConfig g_max/g_min)
    v_on=-0.8, v_off=0.6,         # threshold voltages (V): below v_on depress, above v_off potentiate
    k_on=-4.0, k_off=1.0,         # rate constants
    alpha_on=3.0, alpha_off=3.0,  # nonlinearity exponents
)


def _vteam_dwdt(w, V, p):
    if V >= p["v_off"]:
        return p["k_off"] * (V / p["v_off"] - 1.0) ** p["alpha_off"]
    if V <= p["v_on"]:
        return p["k_on"] * (V / p["v_on"] - 1.0) ** p["alpha_on"]
    return 0.0


def _vteam_g(w, p):
    # linear conductance-in-state map between the two bounds
    frac = (w - p["w_on"]) / (p["w_off"] - p["w_on"])
    return p["g_on"] + frac * (p["g_off"] - p["g_on"])


def vteam_pulse_train(n_pot, n_dep, V_write=1.2, dt=1.0, params=None):
    """Apply n_pot potentiation pulses (+V_write) then n_dep depression pulses (-V_write) to a VTEAM
    state variable; return the conductance after each pulse. Realism anchor for the phenomenological model."""
    p = dict(_VTEAM_DEFAULT if params is None else params)
    w = p["w_on"]
    out = []
    for k in range(n_pot + n_dep):
        V = V_write if k < n_pot else -V_write
        w = float(np.clip(w + dt * _vteam_dwdt(w, V, p), p["w_on"], p["w_off"]))
        out.append(_vteam_g(w, p))
    return np.array(out)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_memristor.py -v`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```bash
git add memristor.py tests/test_memristor.py
git commit -m "Add VTEAM pulse-train realism cross-check (memristor.py)"
```

---

## Task 8: Manhattan in-situ learning loop + audit (`manhattan.py`)

**Files:**
- Create: `manhattan.py`
- Test: `tests/test_manhattan.py`

**Interfaces:**
- Consumes: `crossbar.forward/build_full_diff/make_read_nonlinearity`, `jacobian.output_jacobian`, `memristor.apply_pulse/read_conductance/apply_drift/DeviceConfig/IDEAL`, `task.separation/parity3_data`.
- Produces:
  - `init_conductances(topo, rng, cfg) -> np.ndarray` — `n_params` conductances initialised near mid-range with small jitter.
  - `manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3) -> (np.ndarray, dict)` — one full-batch Manhattan update: forward (physics), off-array error+Jacobian sign (CPU), one pulse per edge (physics). Returns `(g_new, audit)` where `audit = {"error_site": "off_array_cpu", "increment_site": "physical_pulse", "rule": "manhattan_sign"}`.
  - `train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3) -> dict` with keys `g`, `separation`, `curve` (separation per epoch), `audit`.
  - `evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng, n_reads=64) -> (sep_mean, floor)` — mean two-sided separation over `n_reads` noisy reads and the noise floor (std of separation across reads, min-clamped).

- [ ] **Step 1: Write the failing test** — `tests/test_manhattan.py`

```python
import numpy as np
import manhattan as mh
import memristor as mem
import crossbar as cb
import task


def test_step_moves_weights_along_gradient_sign_ideal_device():
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(0.1)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    import jacobian as jac
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    t = y * 0.3
    err = out - t
    grad = err @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5)   # dE/dg per edge
    g_new, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng, target=0.3)
    moved = ~np.isclose(g_new, g)
    # where it moved and isn't clamped, it moved opposite to the error-gradient sign (descent)
    assert np.all(np.sign(g_new[moved] - g[moved]) == -np.sign(grad[moved]))


def test_audit_records_off_array_error():
    topo = cb.build_full_diff(2)
    phi, dphi = cb.make_read_nonlinearity(0.1)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    _, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng)
    assert audit["error_site"] == "off_array_cpu"
    assert audit["increment_site"] == "physical_pulse"


def test_xor_smoke_separation_becomes_positive():
    # Low bar: an ideal device should at least push XOR separation positive (classes separable).
    X = np.array([[1., 1., 0], [1., -1., 0], [-1., 1., 0], [-1., -1., 0]])
    y = np.array([1., -1., -1., 1.])            # XOR on the first two bits (parity-2)
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    res = mh.train(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0, target=0.3)
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "manhattan_sign"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_manhattan.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'manhattan'`.

- [ ] **Step 3: Create `manhattan.py`**

```python
"""Manhattan / sign-rule in-situ learning on the differential memristive crossbar.
Audit stance (HALF co-located): the array computes the activations (physics); the ERROR SIGN is computed
OFF-ARRAY on the CPU via the analytic output Jacobian; the weight INCREMENT is PHYSICAL -- one
fixed-amplitude programming pulse per edge whose dg/dt is the memristor model (with its non-idealities).
Learning OUTCOMES are recorded, not asserted. See the design spec."""
import numpy as np

from crossbar import forward
from jacobian import output_jacobian
from memristor import apply_pulse, read_conductance, apply_drift
from task import separation


def init_conductances(topo, rng, cfg):
    """Start near mid-range with small jitter (an unprogrammed array)."""
    mid = 0.5 * (cfg.g_min + cfg.g_max)
    span = cfg.g_max - cfg.g_min
    g = mid + 0.02 * span * rng.normal(size=topo.n_params)
    return np.clip(g, cfg.g_min, cfg.g_max)


def manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3):
    """One full-batch Manhattan update. Returns (g_new, audit)."""
    out = forward(topo, g, X, phi, dphi, V_drive)            # physics: array read
    t = np.asarray(y, float) * target                        # off-array (CPU): target + error
    err = out - t
    J = output_jacobian(topo, g, X, phi, dphi, V_drive)      # off-array (CPU): error gradient
    grad = err @ J                                           # dE/dg per edge (E = 1/2 sum err^2)
    sign = np.sign(grad)                                     # Manhattan: only the sign is used
    # descent: increase g where grad<0 (potentiate), decrease where grad>0 (depress)
    g_new = g.copy()
    pot = sign < 0
    dep = sign > 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)       # physics: programming pulse
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return g_new, audit


def evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng, n_reads=64):
    """Mean two-sided separation over noisy reads + the read-noise floor (std across reads)."""
    seps = []
    for _ in range(n_reads):
        g_read = read_conductance(g, cfg, rng)
        np.clip(g_read, cfg.g_min, cfg.g_max, out=g_read)
        out = forward(topo, g_read, X, phi, dphi, V_drive)
        seps.append(separation(out, y))
    seps = np.asarray(seps)
    floor = max(float(np.std(seps)), 1e-9)
    return float(np.mean(seps)), floor


def train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3):
    """Full-batch Manhattan training. Records the separation learning curve. Outcome is reported, not asserted."""
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    for _ in range(n_epochs):
        g, audit = manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=target)
        g = apply_drift(g, cfg)                               # retention between epochs
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        curve.append(separation(forward(topo, g, X, phi, dphi, V_drive), y))
    sep_mean, _ = evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng)
    return {"g": g, "separation": float(sep_mean), "curve": curve, "audit": audit}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_manhattan.py -v`
Expected: PASS (3 passed). (If the XOR smoke is flaky, raise `n_epochs` or the read-nonlinearity `a`; do not weaken the `> 0.0` bar.)

- [ ] **Step 5: Commit**

```bash
git add manhattan.py tests/test_manhattan.py
git commit -m "Add Manhattan in-situ learning loop + audit (manhattan.py)"
```

---

## Task 9: Parity-3 experiment driver — Verdict #1 (`manhattan.py` `main()`)

**Files:**
- Modify: `manhattan.py` (append `run_experiment` + `main`)
- Test: `tests/test_manhattan.py` (append)

**Interfaces:**
- Consumes: everything from Task 8 + `ceilings.de_ceiling/sgd_ceiling` + `task.verdict` + `crossbar.build_full_diff/make_read_nonlinearity`.
- Produces: `run_experiment(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10), cfg=None) -> dict` with keys: `de_ceiling`, `sgd_ceiling`, `device` (per-seed separation + frac with SNR≥3), `ideal` (same on `IDEAL`), `verdict` (from `task.verdict` on the device run's mean separation vs floor), `audit`. `main()` prints a table and dumps `manhattan_parity3.json`.

- [ ] **Step 1: Write the failing test** — append to `tests/test_manhattan.py`

```python
def test_run_experiment_returns_verdict_and_audit_shape():
    import manhattan as mh
    res = mh.run_experiment(H=6, a=0.4, V_drive=1.5, n_epochs=60, seeds=range(2))
    assert set(["de_ceiling", "sgd_ceiling", "device", "ideal", "verdict", "audit"]) <= set(res)
    assert res["verdict"]["status"] in {"PASS", "AMBIGUOUS", "FORECLOSE"}
    assert res["audit"]["error_site"] == "off_array_cpu"     # the headline honesty label is recorded
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_manhattan.py::test_run_experiment_returns_verdict_and_audit_shape -v`
Expected: FAIL — `AttributeError: module 'manhattan' has no attribute 'run_experiment'`.

- [ ] **Step 3: Append `run_experiment` + `main` to `manhattan.py`**

```python
import json

from crossbar import build_full_diff, make_read_nonlinearity
from ceilings import de_ceiling, sgd_ceiling
from memristor import DeviceConfig, IDEAL
from task import parity3_data, verdict


def _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds):
    seps, snr_hits = [], 0
    rng = np.random.default_rng(12345)
    audit = None
    for s in seeds:
        res = train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs, seed=int(s))
        audit = res["audit"]
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            snr_hits += 1
    return {"sep_mean": float(np.mean(seps)), "sep_per_seed": [float(v) for v in seps],
            "frac_pass": snr_hits / len(list(seps)), "audit": audit}


def run_experiment(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10), cfg=None):
    """Stage-2 Verdict #1: does the Manhattan in-situ rule learn parity-3 under device non-idealities,
    vs the DE representability ceiling and the SGD learnability ceiling? Outcome recorded, not asserted."""
    cfg = DeviceConfig() if cfg is None else cfg
    X, y = parity3_data()
    topo = build_full_diff(H)
    phi, dphi = make_read_nonlinearity(a)

    de = de_ceiling(topo, X, y, cfg.g_min, cfg.g_max, phi, dphi, V_drive, seeds=range(4))
    sgd = sgd_ceiling(X, y, n_hid=H, seeds=range(20))
    dev = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds))
    idl = _sweep(IDEAL, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds))

    # verdict on the device run: mean separation vs a floor from one representative noisy eval
    rng = np.random.default_rng(0)
    g0 = init_conductances(topo, rng, cfg)
    _, floor = evaluate_separation(topo, g0, X, y, phi, dphi, V_drive, cfg, rng)
    vd = verdict(dev["sep_mean"], floor)
    return {"H": H, "a": a, "V_drive": V_drive, "n_epochs": n_epochs, "n_seeds": len(list(seeds)),
            "de_ceiling": de["separation"], "sgd_ceiling": sgd["frac_solved"],
            "device": dev, "ideal": idl, "verdict": vd, "audit": dev["audit"]}


def main():
    res = run_experiment()
    print("=" * 70)
    print("STAGE 2 -- Manhattan in-situ rule on parity-3 (Verdict #1)")
    print("=" * 70)
    print(f"audit: error={res['audit']['error_site']}  increment={res['audit']['increment_site']}")
    print(f"DE representability ceiling (separation): {res['de_ceiling']:.4f}")
    print(f"SGD learnability ceiling (frac_solved):   {res['sgd_ceiling']:.2f}")
    print(f"{'run':<10}{'sep_mean':>12}{'frac_pass(SNR>=3)':>20}")
    for label, key in (("ideal", "ideal"), ("device", "device")):
        print(f"{label:<10}{res[key]['sep_mean']:>12.4f}{res[key]['frac_pass']:>20.2f}")
    print(f"VERDICT (device): {res['verdict']['status']}  (SNR={res['verdict']['snr']:.2f})")
    with open("manhattan_parity3.json", "w") as f:
        json.dump(res, f, indent=2)
    print("raw numbers -> manhattan_parity3.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass, then run the driver to record Verdict #1**

Run: `python -m pytest tests/test_manhattan.py -v`
Expected: PASS (4 passed).

Run: `python manhattan.py`
Expected: prints the table + verdict and writes `manhattan_parity3.json`. **Record whatever verdict appears — PASS, AMBIGUOUS, or FORECLOSE are all valid Stage-2 outcomes.** Note the gap between the device run and the DE/SGD ceilings: if DE separates but the device run forecloses, that is *representable-but-not-learnable* by the Manhattan rule under these non-idealities (the key Stage-2 finding feeding the Stage-3 ablation).

- [ ] **Step 5: Commit**

```bash
git add manhattan.py tests/test_manhattan.py manhattan_parity3.json
git commit -m "Add parity-3 Manhattan experiment driver + record Verdict #1 (manhattan.py)"
```

---

## Stage gate (after Task 9)

Write `docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md` with separate **Observed** (the
JSON numbers: device vs ideal separation, frac_pass, ceilings, verdict) and **Interpretation** sections
(which gap dominates; does the device's read-nonlinearity `a` representably clear parity-3; is the rule
learnability-limited or representability-limited). This findings doc seeds the Stage-3 ablation plan
(which non-ideality binds) and the Stage-4 eqprop plan (the fully-local bracket).

---

## Self-Review (completed by plan author)

**Spec coverage:** §3.1 monolithic differential forward → Task 3; §3.3 two-layer-nonlinearity argument →
`test_single_rail_is_monotone` + `null_anchor` (Task 3); §4 gateable device model → Tasks 6; §4 VTEAM
cross-check → Task 7; §5.1 Manhattan rule + audit → Tasks 8–9; §6 separation/verdict → Task 2; §6 DE
representability + SGD learnability ceilings → Task 5; §6 noise floor → `evaluate_separation` (Task 8).
**Out of scope (deferred, as the spec stages):** §3.2 tiled periphery-neuron forward, §5.2 coupled-learning
/ eqprop, §6.2 full ablation table — these are Stages 3–4, separate plans. The plan covers Stages 0–2.

**Placeholder scan:** none — every step has runnable code/commands.

**Type consistency:** `forward(topo, params, X, phi, dphi, V_drive)`, `output_jacobian(...)`,
`apply_pulse(g, sign, cfg, rng)`, `read_conductance(g, cfg, rng)`, `train(...) -> {"g","separation","curve","audit"}`,
`run_experiment(...) -> {...,"verdict","audit"}` are used consistently across Tasks 3–9. `DeviceConfig`
field names match between `memristor.py` and its tests. Audit dict keys (`error_site`, `increment_site`,
`rule`) match between `manhattan_step`, `train`, and the tests.

---

## Errata (post-execution, 2026-06-19)

Two code listings in this plan were buggy; the shipped code was corrected during implementation. Use the
shipped modules as truth, and apply these corrections if regenerating:

1. **Task 7 `_VTEAM_DEFAULT`** showed `g_on=1.0e1, g_off=1.0e-1` (inverted), which makes potentiation
   *decrease* conductance and fails the monotonicity test. Correct values (shipped in `memristor.py`):
   `g_on=1.0e-1, g_off=1.0e1` (so potentiation, which raises the state `w`, raises `g`; matches
   `DeviceConfig` `[g_min, g_max]`).

2. **Task 8 smoke test** (`test_xor_smoke_separation_becomes_positive`, XOR with the 3rd bit fixed at 0) is
   mathematically impossible: the even-`phi` differential network is an odd function `V_out(−x)=−V_out(x)`,
   so a class containing a negation pair (e.g. `[1,1,0]` and `[−1,−1,0]`) forces two-sided `separation ≤ 0`.
   The shipped test (`test_smoke_learns_a_separable_symmetry_compatible_task`) uses `y = x1` over the 8
   `±1` patterns (negation-antisymmetric, linearly separable). Any future smoke for this architecture must
   use a negation-antisymmetric task.

3. **Verdict #1 (Task 9)** = PASS (SNR 24.5). Note the DE "ceiling" in `manhattan_parity3.json` is
   under-converged (below the in-situ result) and is only a loose lower bound; representability is
   established by the in-situ rule itself. See `docs/superpowers/findings/2026-06-18-stage2-manhattan-findings.md`.
</content>
