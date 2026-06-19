# Stage 3 — Non-ideality ablation + periphery-neuron row Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Stage-3 ablation harness that locates the binding device non-ideality (per-gate severity sweeps + a leave-one-out table) and answers whether the memristor's own read-nonlinearity suffices vs an explicit periphery neuron — recording **Verdict #2**.

**Architecture:** Add a new *tiled periphery-neuron* network (a feedforward two-layer MLP of closed-form virtual-ground differential MACs with a `tanh` periphery activation and analytic backprop), generalize the existing Manhattan loop to drive either net, replace the under-converging DE ceiling with an L-BFGS Jacobian-polish ceiling, and add a driver that sweeps each `DeviceConfig` gate, builds the subtractive table, runs the phi-vs-neuron head-to-head, and compares to the ionic budget.

**Tech Stack:** Python 3 + NumPy + SciPy (`scipy.optimize.minimize`, L-BFGS-B) + pytest. No build step, no new dependencies.

## Global Constraints

- **Run tests as `python -m pytest` from the project root** (no `conftest.py`; tests `import` root modules, so CWD must be on `sys.path`). Bare `pytest` fails to import.
- **Self-containment:** write only inside `02-memristive-crossbar\`. `F:\science-projects\self-assembly` is **read-only** — the ionic comparison *reads* `device_ablation.json` as data; do **not** import upstream code at runtime. Do **not** touch `00-shared-harness` or siblings `03`–`05`.
- **House pattern:** small focused modules; functions return numbers; each driver `main()` prints a table and dumps JSON; one `tests/test_X.py` per source `X.py`.
- **Record, don't assert, outcomes.** Tests assert *mechanics* + a low-bar smoke only. **Verdict #2 (PASS/AMBIGUOUS/FORECLOSE, the binding non-ideality, the phi-vs-neuron answer) is measured and dumped by `ablation.py`, never asserted in a test.**
- **Audit is unchanged (half co-located):** every learning result carries `rule="manhattan_sign"`, `error_site="off_array_cpu"`, `increment_site="physical_pulse"`.
- **Negation-antisymmetry (master-spec erratum #1) still holds:** both nets are ODD functions of the input (`V_out(−x) = −V_out(x)`). The tiled net is therefore **bias-free** (a nonzero voltage bias would break oddness). Any smoke task must be negation-antisymmetric.
- **Existing behavior is preserved:** all generalizations add keyword arguments with defaults that reproduce current behavior. The 28 existing tests and the Stage-2 driver (`run_experiment`, `manhattan_parity3.json`) must keep working unchanged.
- Commit trailer on every commit: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## File Structure

- **`crossbar.py`** (modify) — add the tiled topology + forward: `TiledTopology`, `build_tiled_periphery(H)`, `tiled_unpack(...)`, `tiled_pass(...)`, `tiled_forward(...)`. (Topologies & forward passes already live here.)
- **`periphery.py`** (create) — `tiled_gradient(...)`: analytic backprop for the tiled net (the tiled-net analogue of `jacobian.output_jacobian` for the monolithic net).
- **`manhattan.py`** (modify) — add `monolithic_grad(...)`; thread `forward_fn`/`grad_fn` kwargs through `manhattan_step`, `evaluate_separation`, `train`, `_sweep`; add `final_separation` to `train`'s result.
- **`ceilings.py`** (modify) — add `jacobian_ceiling(...)` (L-BFGS on the MSE objective with the analytic Jacobian).
- **`ablation.py`** (create) — the harness: `apply_axis`, `sweep_axis`, `subtractive_table`, `phi_vs_neuron`, `load_ionic`, `main()` → `ablation_parity3.json`.
- **Tests:** `tests/test_periphery.py` (create), `tests/test_ablation.py` (create), `tests/test_ceilings.py` (modify), `tests/test_manhattan.py` (modify).

---

## Task 1: Tiled periphery topology + forward

**Files:**
- Modify: `crossbar.py` (append new code after `make_read_nonlinearity` / `null_anchor`)
- Test: `tests/test_periphery.py` (create)

**Interfaces:**
- Consumes: `make_read_nonlinearity(a) -> (phi, dphi)` (existing).
- Produces:
  - `TiledTopology` dataclass with fields `name:str, n_in:int, H:int, n_params:int`.
  - `build_tiled_periphery(H, n_in=3) -> TiledTopology` (`n_params = 8*H` when `n_in=3`; general `n_params = 2*H*n_in + 2*H`).
  - `tiled_unpack(topo, params) -> (g1p, g1n, g2p, g2n)` with shapes `(H,n_in),(H,n_in),(H,),(H,)`.
  - `tiled_pass(topo, params, X, phi, V_drive, f=np.tanh) -> dict(s1, W1, pre1, a1, s2, w2, out)`.
  - `tiled_forward(topo, params, X, phi, dphi, V_drive, f=np.tanh) -> out (P,)` — signature matches `forward` (its `dphi` is accepted and unused) so it is drop-in as a `forward_fn`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_periphery.py
import numpy as np
import crossbar as cb
import task


def test_build_tiled_periphery_param_count():
    topo = cb.build_tiled_periphery(4)          # n_in=3
    assert topo.H == 4 and topo.n_in == 3
    assert topo.n_params == 8 * 4               # 2*(H*n_in) + 2*H = 2*12 + 8 = 32


def test_tiled_forward_matches_hand_calc_ohmic():
    # H=1, n_in=3, a=0 => phi==1 => s(V)=V; out = w2 * tanh(V_drive * sum(W1))
    topo = cb.build_tiled_periphery(1)
    g1p = np.array([0.6, 0.6, 0.6]); g1n = np.array([0.5, 0.5, 0.5])   # W1 = [.1,.1,.1]
    g2p = np.array([0.7]);           g2n = np.array([0.2])             # w2 = .5
    params = np.concatenate([g1p, g1n, g2p, g2n])
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 1.0, 1.0]])
    out = cb.tiled_forward(topo, params, X, phi, dphi, V_drive=1.0)
    assert np.isclose(out[0], 0.5 * np.tanh(0.3))


def test_tiled_forward_is_odd_in_input():
    topo = cb.build_tiled_periphery(5)
    rng = np.random.default_rng(0)
    params = rng.uniform(0.1, 10.0, topo.n_params)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, _ = task.parity3_data()
    out_pos = cb.tiled_forward(topo, params, X, phi, dphi, 1.5)
    out_neg = cb.tiled_forward(topo, -X, params if False else params, phi, dphi, 1.5)
    assert np.allclose(out_neg, -out_pos, atol=1e-9)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_periphery.py -q`
Expected: FAIL with `AttributeError: module 'crossbar' has no attribute 'build_tiled_periphery'`.

- [ ] **Step 3: Implement the tiled topology + forward in `crossbar.py`**

Append to `crossbar.py`:

```python
@dataclass
class TiledTopology:
    """Feedforward two-layer tiled crossbar: closed-form virtual-ground differential MACs with an
    explicit periphery activation. Bias-free (a nonzero voltage bias would break the net's oddness;
    see the design spec). Trainable params are the positive-rail conductances of both layers."""
    name: str
    n_in: int
    H: int
    n_params: int


def build_tiled_periphery(H, n_in=3):
    """3 inputs -> H hidden (tanh periphery) -> 1 differential readout. Params, in order:
    g1p (H*n_in), g1n (H*n_in), g2p (H), g2n (H). Signed weights are g1p-g1n and g2p-g2n."""
    n_params = 2 * H * n_in + 2 * H
    return TiledTopology("tiled_periphery", n_in, H, n_params)


def tiled_unpack(topo, params):
    """Slice the flat conductance vector into (g1p, g1n, g2p, g2n)."""
    H, n_in = topo.H, topo.n_in
    p = np.asarray(params, float)
    i = 0
    g1p = p[i:i + H * n_in].reshape(H, n_in); i += H * n_in
    g1n = p[i:i + H * n_in].reshape(H, n_in); i += H * n_in
    g2p = p[i:i + H]; i += H
    g2n = p[i:i + H]; i += H
    return g1p, g1n, g2p, g2n


def tiled_pass(topo, params, X, phi, V_drive, f=np.tanh):
    """Forward intermediates of the tiled net. Each layer is a virtual-ground MAC: the per-device
    read current is g*phi(V)*V, so the layer input is transconducted by s(V)=phi(V)*V (odd in V)."""
    g1p, g1n, g2p, g2n = tiled_unpack(topo, params)
    drive = np.asarray(X, float) * V_drive               # (P, n_in) row voltages
    s1 = phi(drive) * drive                              # (P, n_in) read-transconducted input
    W1 = g1p - g1n                                       # (H, n_in) signed layer-1 weights
    pre1 = s1 @ W1.T                                     # (P, H)
    a1 = f(pre1)                                         # (P, H) explicit periphery neuron
    s2 = phi(a1) * a1                                    # (P, H) layer-2 transconducted input
    w2 = g2p - g2n                                       # (H,) signed layer-2 weights
    out = s2 @ w2                                        # (P,) differential readout
    return dict(s1=s1, W1=W1, pre1=pre1, a1=a1, s2=s2, w2=w2, out=out)


def tiled_forward(topo, params, X, phi, dphi, V_drive, f=np.tanh):
    """Differential readout of the tiled net. `dphi` is accepted (unused) so the signature matches
    `forward`, making this a drop-in forward_fn for the Manhattan loop."""
    return tiled_pass(topo, params, X, phi, V_drive, f)["out"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_periphery.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add crossbar.py tests/test_periphery.py
git commit -m "$(printf 'Add tiled periphery-neuron topology + forward (Stage 3a)\n\nClosed-form virtual-ground differential MACs through a tanh periphery\nactivation; bias-free to preserve odd-symmetry. Drop-in forward_fn.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 2: Tiled analytic gradient (backprop)

**Files:**
- Create: `periphery.py`
- Test: `tests/test_periphery.py` (add finite-difference check)

**Interfaces:**
- Consumes: `crossbar.tiled_pass`, `crossbar.build_tiled_periphery`, `make_read_nonlinearity`.
- Produces: `tiled_gradient(topo, params, X, y, phi, dphi, V_drive, target=0.3, f=np.tanh) -> grad (n_params,)` returning `dE/d(params)` for `E = 0.5*sum((out - y*target)**2)`, block order matching `tiled_unpack` (`[dE/dg1p, dE/dg1n, dE/dg2p, dE/dg2n]`). Signature matches `monolithic_grad` (Task 3) so it is a drop-in `grad_fn`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_periphery.py
import periphery as periph


def test_tiled_gradient_matches_finite_difference():
    topo = cb.build_tiled_periphery(3)
    rng = np.random.default_rng(1)
    params = rng.uniform(0.1, 10.0, topo.n_params)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    target = 0.3

    def energy(p):
        out = cb.tiled_forward(topo, p, X, phi, dphi, 1.5)
        err = out - y * target
        return 0.5 * float(err @ err)

    g_analytic = periph.tiled_gradient(topo, params, X, y, phi, dphi, 1.5, target=target)
    g_num = np.zeros_like(params)
    eps = 1e-6
    for j in range(topo.n_params):
        d = np.zeros_like(params); d[j] = eps
        g_num[j] = (energy(params + d) - energy(params - d)) / (2 * eps)
    assert np.allclose(g_analytic, g_num, rtol=1e-4, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_periphery.py::test_tiled_gradient_matches_finite_difference -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'periphery'`.

- [ ] **Step 3: Implement `periphery.py`**

```python
"""Analytic backprop gradient for the tiled periphery-neuron net (the tiled-net analogue of
jacobian.output_jacobian for the monolithic net). Supplies the Manhattan rule's off-array error
gradient; only its SIGN is used by the rule. See docs/superpowers/specs/2026-06-19-stage3-ablation-design.md."""
import numpy as np

from crossbar import tiled_pass


def tiled_gradient(topo, params, X, y, phi, dphi, V_drive, target=0.3, f=np.tanh):
    """dE/d(params) for E = 1/2 sum (out - y*target)^2. Backprop through out = s2 . w2,
    s2 = phi(a1)*a1, a1 = tanh(pre1), pre1 = s1 . W1^T. With s(u)=phi(u)*u, s'(u)=phi(u)+u*dphi(u)."""
    P = tiled_pass(topo, params, X, phi, V_drive, f)
    s1, a1, s2, w2 = P["s1"], P["a1"], P["s2"], P["w2"]
    err = P["out"] - np.asarray(y, float) * target          # (P,)
    sp_a1 = np.asarray(phi(a1), float) + a1 * np.asarray(dphi(a1), float)   # d(phi(u)u)/du at a1
    dw2 = err @ s2                                           # (H,)  dE/dw2
    delta_a1 = np.outer(err, w2) * sp_a1                    # (P,H) dE/da1
    delta_pre1 = delta_a1 * (1.0 - a1 ** 2)                 # (P,H) dE/dpre1 (tanh')
    dW1 = delta_pre1.T @ s1                                  # (H,n_in) dE/dW1
    # W1 = g1p - g1n, w2 = g2p - g2n  => +grad on the '+' rail, -grad on the '-' rail
    return np.concatenate([dW1.ravel(), (-dW1).ravel(), dw2, -dw2])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_periphery.py -q`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add periphery.py tests/test_periphery.py
git commit -m "$(printf 'Add tiled-net analytic backprop gradient (Stage 3a)\n\nVerified against central finite differences. Drop-in grad_fn for the\ngeneralized Manhattan loop.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 3: Generalize the Manhattan loop to drive either net

**Files:**
- Modify: `manhattan.py` (`manhattan_step`, `evaluate_separation`, `train`, `_sweep`; add `monolithic_grad`)
- Test: `tests/test_manhattan.py` (add a tiled-step test; existing tests must still pass)

**Interfaces:**
- Consumes: `crossbar.forward`, `crossbar.tiled_forward`, `jacobian.output_jacobian`, `periphery.tiled_gradient`.
- Produces:
  - `monolithic_grad(topo, g, X, y, phi, dphi, V_drive, target=0.3) -> grad (n_params,)`.
  - `manhattan_step(..., grad_fn=None)` — `grad_fn` defaults to `monolithic_grad` (behavior unchanged).
  - `evaluate_separation(..., forward_fn=forward)`, `train(..., forward_fn=forward, grad_fn=None)`, `_sweep(..., forward_fn=forward, grad_fn=None)`.
  - `train(...)` result dict gains `"final_separation"` (separation of the final, not best-so-far, weights).

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_manhattan.py
def test_step_moves_tiled_weights_along_gradient_sign_ideal_device():
    topo = cb.build_tiled_periphery(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    import periphery as periph
    grad = periph.tiled_gradient(topo, g, X, y, phi, dphi, 1.5, target=0.3)
    g_new, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL,
                                     np.random.default_rng(1), target=0.3,
                                     grad_fn=periph.tiled_gradient)
    moved = ~np.isclose(g_new, g)
    assert np.all(np.sign(g_new[moved] - g[moved]) == -np.sign(grad[moved]))
    assert audit["error_site"] == "off_array_cpu"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_manhattan.py::test_step_moves_tiled_weights_along_gradient_sign_ideal_device -q`
Expected: FAIL with `TypeError: manhattan_step() got an unexpected keyword argument 'grad_fn'`.

- [ ] **Step 3: Refactor `manhattan.py`**

Add the import near the top (after the existing `from jacobian import output_jacobian`):

```python
from crossbar import forward, build_full_diff, make_read_nonlinearity, tiled_forward
```

Add `monolithic_grad` (place it above `manhattan_step`):

```python
def monolithic_grad(topo, g, X, y, phi, dphi, V_drive, target=0.3):
    """dE/dg for the monolithic differential net via the analytic output Jacobian (off-array CPU)."""
    out = forward(topo, g, X, phi, dphi, V_drive)
    err = out - np.asarray(y, float) * target
    return err @ output_jacobian(topo, g, X, phi, dphi, V_drive)
```

Replace `manhattan_step` body so the gradient comes from `grad_fn`:

```python
def manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3, grad_fn=None):
    """One full-batch Manhattan update. grad_fn(topo,g,X,y,phi,dphi,V_drive,target)->dE/dg
    (default: monolithic_grad). Returns (g_new, audit)."""
    grad_fn = monolithic_grad if grad_fn is None else grad_fn
    grad = grad_fn(topo, g, X, y, phi, dphi, V_drive, target=target)   # off-array (CPU) error gradient
    sign = np.sign(grad)                                              # Manhattan: only the sign is used
    g_new = g.copy()
    pot = sign < 0
    dep = sign > 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)                # physics: programming pulse
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return g_new, audit
```

Thread `forward_fn` through `evaluate_separation`:

```python
def evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng, n_reads=64, forward_fn=forward):
    seps = []
    for _ in range(n_reads):
        g_read = read_conductance(g, cfg, rng)
        np.clip(g_read, cfg.g_min, cfg.g_max, out=g_read)
        out = forward_fn(topo, g_read, X, phi, dphi, V_drive)
        seps.append(separation(out, y))
    seps = np.asarray(seps)
    floor = max(float(np.std(seps)), 1e-9)
    return float(np.mean(seps)), floor
```

Thread `forward_fn`/`grad_fn` through `train` and add `final_separation`:

```python
def train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3,
          forward_fn=forward, grad_fn=None):
    """Full-batch Manhattan training (drives the monolithic net by default; pass forward_fn=tiled_forward
    and grad_fn=tiled_gradient for the tiled net). Outcome reported, not asserted."""
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep = -np.inf
    best_g = g.copy()
    for _ in range(n_epochs):
        g, audit = manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=target, grad_fn=grad_fn)
        g = apply_drift(g, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward_fn(topo, g, X, phi, dphi, V_drive), y)
        curve.append(ep_sep)
        if ep_sep > best_sep:
            best_sep = ep_sep
            best_g = g.copy()
    sep_mean, _ = evaluate_separation(topo, best_g, X, y, phi, dphi, V_drive, cfg, rng, forward_fn=forward_fn)
    final_mean, _ = evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng, forward_fn=forward_fn)
    return {"g": best_g, "separation": float(sep_mean), "final_separation": float(final_mean),
            "curve": curve, "audit": audit}
```

Thread `forward_fn`/`grad_fn` through `_sweep` (also collect `final_sep`):

```python
def _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, forward_fn=forward, grad_fn=None):
    seps, finals, snr_hits = [], [], 0
    rng = np.random.default_rng(12345)
    audit = None
    for s in seeds:
        res = train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs, seed=int(s),
                    forward_fn=forward_fn, grad_fn=grad_fn)
        audit = res["audit"]
        finals.append(res["final_separation"])
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng, forward_fn=forward_fn)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            snr_hits += 1
    return {"sep_mean": float(np.mean(seps)), "sep_per_seed": [float(v) for v in seps],
            "final_mean": float(np.mean(finals)), "frac_pass": snr_hits / len(list(seps)), "audit": audit}
```

(`run_experiment` and `main` are unchanged — the new kwargs default to the monolithic path, so the Stage-2 driver and `manhattan_parity3.json` are unaffected.)

- [ ] **Step 4: Run the full manhattan + periphery suites**

Run: `python -m pytest tests/test_manhattan.py tests/test_periphery.py -q`
Expected: PASS (all existing manhattan tests + the new tiled-step test + the 4 periphery tests).

- [ ] **Step 5: Commit**

```bash
git add manhattan.py tests/test_manhattan.py
git commit -m "$(printf 'Generalize Manhattan loop to drive either net (Stage 3a)\n\nAdd monolithic_grad; thread forward_fn/grad_fn through manhattan_step,\nevaluate_separation, train, _sweep; record final-state separation.\nMonolithic path behavior preserved.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 4: phi-vs-neuron mechanics smoke

**Files:**
- Test: `tests/test_periphery.py` (add the contrast smoke)

**Interfaces:**
- Consumes: `manhattan.train`, `crossbar.tiled_forward`, `periphery.tiled_gradient`, `crossbar.build_full_diff`, `crossbar.build_tiled_periphery`, `memristor.IDEAL`.

This records, as a test of *mechanics*, the Q-B contrast at `a=0` (Ohmic devices): the tiled net (whose nonlinearity is the periphery neuron) can separate parity-3, while the monolithic net (whose only nonlinearity is the read curvature `phi`) provably cannot. It is a low-bar smoke, not the verdict.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_periphery.py
import manhattan as mh
import memristor as mem


def test_ohmic_tiled_separates_but_monolithic_cannot():
    X, y = task.parity3_data()
    phi0, dphi0 = cb.make_read_nonlinearity(0.0)        # Ohmic: device has NO nonlinearity

    # Monolithic at a=0 is a linear map -> parity-3 is not two-sided separable -> separation <= 0.
    mono = cb.build_full_diff(6)
    res_m = mh.train(mono, X, y, phi0, dphi0, 1.5, mem.IDEAL, n_epochs=150, seed=0, target=0.3)
    mono_sep = task.separation(cb.forward(mono, res_m["g"], X, phi0, dphi0, 1.5), y)
    assert mono_sep <= 1e-6

    # Tiled at a=0 is a bias-free tanh-MLP -> can separate parity-3 (best over a few seeds).
    import periphery as periph
    tiled = cb.build_tiled_periphery(6)
    best = -np.inf
    for s in range(5):
        res_t = mh.train(tiled, X, y, phi0, dphi0, 1.5, mem.IDEAL, n_epochs=500, seed=s, target=0.3,
                         forward_fn=cb.tiled_forward, grad_fn=periph.tiled_gradient)
        best = max(best, task.separation(cb.tiled_forward(tiled, res_t["g"], X, phi0, dphi0, 1.5), y))
    assert best > 0.0
```

- [ ] **Step 2: Run test to verify it fails (then passes once correct)**

Run: `python -m pytest tests/test_periphery.py::test_ohmic_tiled_separates_but_monolithic_cannot -q`
Expected: PASS (this exercises code from Tasks 1–3; it should pass directly). If the tiled assertion is flaky, raise `H` to 8 and `n_epochs` to 800 — do not lower the bar below `> 0.0`.

- [ ] **Step 3: (no new implementation — test of existing mechanics)**

- [ ] **Step 4: Run the periphery suite**

Run: `python -m pytest tests/test_periphery.py -q`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_periphery.py
git commit -m "$(printf 'Add Ohmic phi-vs-neuron contrast smoke (Stage 3a)\n\nAt a=0 the tiled tanh net separates parity-3; the monolithic linear map\ncannot (separation <= 0). Records the Q-B mechanic, not the verdict.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 5: Jacobian-polish representability ceiling

**Files:**
- Modify: `ceilings.py` (add `jacobian_ceiling`)
- Test: `tests/test_ceilings.py` (add the "ceiling ≥ in-situ" property test)

**Interfaces:**
- Consumes: `crossbar.forward`, `jacobian.output_jacobian`, `task.separation`, `scipy.optimize.minimize`.
- Produces: `jacobian_ceiling(topo, X, y, w_lo, w_hi, phi, dphi, V_drive, seeds=range(4), target=0.3, maxiter=300) -> {"separation": float, "params": ndarray}`.

The DE ceiling under-converged in Stage 2 (returned a value *below* the in-situ result — impossible for a true upper bound). This replaces it with the idealized continuous-gradient optimum of the *same* MSE objective the rule descends (L-BFGS-B, analytic Jacobian), which is a genuine representability ceiling for the Manhattan rule.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_ceilings.py
import numpy as np
import crossbar as cb
import ceilings
import manhattan as mh
import memristor as mem
import task


def test_jacobian_ceiling_at_least_in_situ_on_small_net():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    # coarse-pulse in-situ result (ideal device, few epochs)
    res = mh.train(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=100, seed=0, target=0.3)
    insitu = task.separation(cb.forward(topo, res["g"], X, phi, dphi, 1.5), y)
    # idealized continuous-gradient ceiling
    ceil = ceilings.jacobian_ceiling(topo, X, y, 0.1, 10.0, phi, dphi, 1.5, seeds=range(2), maxiter=300)
    assert ceil["separation"] + 1e-6 >= insitu
    assert ceil["separation"] > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ceilings.py::test_jacobian_ceiling_at_least_in_situ_on_small_net -q`
Expected: FAIL with `AttributeError: module 'ceilings' has no attribute 'jacobian_ceiling'`.

- [ ] **Step 3: Implement `jacobian_ceiling` in `ceilings.py`**

Add the import at the top of `ceilings.py` (alongside the existing `from scipy.optimize import differential_evolution`):

```python
from scipy.optimize import differential_evolution, minimize
from jacobian import output_jacobian
```

Add the function:

```python
def jacobian_ceiling(topo, X, y, w_lo, w_hi, phi, dphi, V_drive, seeds=range(4), target=0.3, maxiter=300):
    """Representability ceiling = the idealized continuous-gradient optimum of the SAME objective the
    Manhattan rule descends, E = 1/2||out - y*target||^2, via L-BFGS-B with the analytic output Jacobian.
    Returns the best separation over seeds. Replaces the under-converging DE ceiling for the verdict."""
    yv = np.asarray(y, float) * target
    bounds = [(w_lo, w_hi)] * topo.n_params

    def fun_and_grad(g):
        out = forward(topo, g, X, phi, dphi, V_drive)
        err = out - yv
        return 0.5 * float(err @ err), err @ output_jacobian(topo, g, X, phi, dphi, V_drive)

    best = None
    for s in seeds:
        rng = np.random.default_rng(int(s))
        g0 = rng.uniform(w_lo, w_hi, topo.n_params)
        r = minimize(fun_and_grad, g0, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": maxiter})
        sep = separation(forward(topo, r.x, X, phi, dphi, V_drive), y)
        if best is None or sep > best["separation"]:
            best = {"separation": float(sep), "params": np.asarray(r.x)}
    return best
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ceilings.py -q`
Expected: PASS (existing ceilings tests + the new property test). If `ceil["separation"] + 1e-6 >= insitu` is marginal, raise `maxiter` to 500 — do not weaken the inequality.

- [ ] **Step 5: Commit**

```bash
git add ceilings.py tests/test_ceilings.py
git commit -m "$(printf 'Add L-BFGS Jacobian-polish representability ceiling (Stage 3b)\n\nReplaces the under-converging DE ceiling for the verdict; same MSE\nobjective the rule descends, exact gradient. Test pins ceiling >= in-situ.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 6: Ablation sweep machinery

**Files:**
- Create: `ablation.py` (axis application + per-gate sweep)
- Test: `tests/test_ablation.py` (create: gate toggling + sweep shape)

**Interfaces:**
- Consumes: `memristor.DeviceConfig`, `memristor.IDEAL`, `crossbar.make_read_nonlinearity`, `crossbar.build_full_diff`, `manhattan._sweep`, `task.parity3_data`, `dataclasses.replace`.
- Produces:
  - `apply_axis(axis, value, base_cfg) -> (cfg, phi, dphi)` — handles device-gate axes (`nonlin, asym, n_levels, sigma_write, sigma_read, drift`), the `"a"` axis (read-nonlinearity strength; rebuilds `phi`), and the `"onoff"` axis (`g_max = g_min * value`, value floored ≥ 1.1).
  - `sweep_axis(axis, values, base_cfg, topo, X, y, V_drive, n_epochs, seeds, a_base=0.4) -> list[dict]` with per-value `{"value", "sep_mean", "final_mean", "frac_pass"}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ablation.py
import numpy as np
import ablation
import memristor as mem
import crossbar as cb
import task


def test_apply_axis_gate_toggle_and_onoff_and_a():
    base = mem.DeviceConfig()
    cfg, phi, dphi = ablation.apply_axis("asym", 0.3, base)
    assert cfg.asym == 0.3 and cfg.nonlin == base.nonlin          # only the named gate changes
    cfg2, _, _ = ablation.apply_axis("onoff", 5.0, base)
    assert np.isclose(cfg2.g_max, base.g_min * 5.0)               # compress dynamic range
    cfg3, phi3, _ = ablation.apply_axis("onoff", 1.0, base)
    assert cfg3.g_max > cfg3.g_min                                # ratio floored above 1 (no span->0)
    _, phia, _ = ablation.apply_axis("a", 0.0, base)
    assert np.allclose(phia(np.array([2.0])), 1.0)                # a=0 => phi==1 (Ohmic)


def test_sweep_axis_shape():
    X, y = task.parity3_data()
    topo = cb.build_full_diff(4)
    rows = ablation.sweep_axis("sigma_write", [0.0, 0.2], mem.DeviceConfig(),
                               topo, X, y, 1.5, n_epochs=20, seeds=range(2))
    assert [r["value"] for r in rows] == [0.0, 0.2]
    assert all(set(("value", "sep_mean", "final_mean", "frac_pass")) <= set(r) for r in rows)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_ablation.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ablation'`.

- [ ] **Step 3: Implement the top of `ablation.py`**

```python
"""Stage-3 non-ideality ablation harness (Verdict #2). Per-gate severity sweeps locate each foreclosure
cliff; a calibrated-hard leave-one-out table names the binding non-ideality; a monolithic-vs-tiled sweep
over the read-nonlinearity strength `a` answers whether the device's own nonlinearity suffices; a read-only
comparison to the ionic device_ablation.json closes the head-to-head. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-19-stage3-ablation-design.md."""
import dataclasses
import json

import numpy as np

from crossbar import build_full_diff, build_tiled_periphery, forward, tiled_forward, make_read_nonlinearity
from manhattan import _sweep, monolithic_grad
from memristor import DeviceConfig, IDEAL
from periphery import tiled_gradient
from task import parity3_data, separation, verdict

_GATES = ("nonlin", "asym", "n_levels", "sigma_write", "sigma_read", "drift")
_ONOFF_FLOOR = 1.1                                  # min g_max/g_min so the device-model span stays > 0


def apply_axis(axis, value, base_cfg, a_base=0.4):
    """Return (cfg, phi, dphi) for one axis set to `value`. Device-gate axes replace that field; the
    'a' axis rebuilds the read-nonlinearity; the 'onoff' axis compresses g_max toward g_min (floored)."""
    if axis == "a":
        phi, dphi = make_read_nonlinearity(value)
        return base_cfg, phi, dphi
    phi, dphi = make_read_nonlinearity(a_base)
    if axis == "onoff":
        ratio = max(float(value), _ONOFF_FLOOR)
        return dataclasses.replace(base_cfg, g_max=base_cfg.g_min * ratio), phi, dphi
    if axis in _GATES:
        kind = type(getattr(base_cfg, axis))
        return dataclasses.replace(base_cfg, **{axis: kind(value)}), phi, dphi
    raise ValueError(f"unknown axis {axis!r}")


def sweep_axis(axis, values, base_cfg, topo, X, y, V_drive, n_epochs, seeds, a_base=0.4):
    """Sweep one axis across `values`; record (sep_mean, final_mean, frac_pass) per value (monolithic net)."""
    rows = []
    for v in values:
        cfg, phi, dphi = apply_axis(axis, v, base_cfg, a_base=a_base)
        r = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds))
        rows.append({"value": v, "sep_mean": r["sep_mean"], "final_mean": r["final_mean"],
                     "frac_pass": r["frac_pass"]})
    return rows
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ablation.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add ablation.py tests/test_ablation.py
git commit -m "$(printf 'Add ablation sweep machinery (Stage 3b)\n\napply_axis (gate/onoff/a) + sweep_axis over the monolithic net.\nonoff ratio floored above 1 so the device span never hits zero.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 7: Subtractive table, phi-vs-neuron row, ionic loader

**Files:**
- Modify: `ablation.py` (add `subtractive_table`, `phi_vs_neuron`, `load_ionic`)
- Test: `tests/test_ablation.py` (table shape; ionic loader tolerates a missing file)

**Interfaces:**
- Consumes: everything imported in Task 6.
- Produces:
  - `subtractive_table(hard_cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds) -> list[dict]` with a `"full device (hard)"` row then one `"- <gate>"` row per gate (gate returned to its `IDEAL` value).
  - `phi_vs_neuron(topo_mono, topo_tiled, X, y, cfg, V_drive, a_values, n_epochs, seeds) -> list[dict]` with per-`a` `{"a", "mono_frac", "mono_sep", "tiled_frac", "tiled_sep"}`.
  - `load_ionic(path) -> dict | None` (returns `None` if the file is absent; never raises).

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_ablation.py
def test_subtractive_table_shape():
    X, y = task.parity3_data()
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    hard = mem.DeviceConfig(nonlin=6.0, asym=0.2, n_levels=8, sigma_write=0.2, sigma_read=0.1, drift=0.02)
    rows = ablation.subtractive_table(hard, topo, X, y, phi, dphi, 1.5, n_epochs=20, seeds=range(2))
    labels = [r["cond"] for r in rows]
    assert labels[0] == "full device (hard)"
    for gate in ("nonlin", "asym", "n_levels", "sigma_write", "sigma_read", "drift"):
        assert f"- {gate}" in labels


def test_load_ionic_missing_file_returns_none():
    assert ablation.load_ionic("F:/does/not/exist/device_ablation.json") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_ablation.py -q`
Expected: FAIL with `AttributeError: module 'ablation' has no attribute 'subtractive_table'`.

- [ ] **Step 3: Implement the three functions in `ablation.py`**

```python
def subtractive_table(hard_cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds):
    """Leave-one-out table at a calibrated-hard baseline: full-device-hard, then hard minus each
    non-ideality (gate returned to its IDEAL value). The removal that recovers the most frac_pass is the
    binding non-ideality at that operating point. This is the artifact compared to the ionic table."""
    def row(label, cfg):
        r = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds))
        return {"cond": label, "sep_mean": r["sep_mean"], "final_mean": r["final_mean"],
                "frac_pass": r["frac_pass"], "n": len(list(seeds))}
    rows = [row("full device (hard)", hard_cfg)]
    for gate in _GATES:
        cfg = dataclasses.replace(hard_cfg, **{gate: getattr(IDEAL, gate)})
        rows.append(row(f"- {gate}", cfg))
    return rows


def phi_vs_neuron(topo_mono, topo_tiled, X, y, cfg, V_drive, a_values, n_epochs, seeds):
    """Monolithic (nonlinearity = device read curvature) vs tiled (nonlinearity = periphery neuron),
    swept over a -> 0. The monolithic net is expected to foreclose as a -> 0; the tiled net is not."""
    rows = []
    for a in a_values:
        phi, dphi = make_read_nonlinearity(a)
        m = _sweep(cfg, topo_mono, X, y, phi, dphi, V_drive, n_epochs, list(seeds))
        t = _sweep(cfg, topo_tiled, X, y, phi, dphi, V_drive, n_epochs, list(seeds),
                   forward_fn=tiled_forward, grad_fn=tiled_gradient)
        rows.append({"a": a, "mono_frac": m["frac_pass"], "mono_sep": m["sep_mean"],
                     "tiled_frac": t["frac_pass"], "tiled_sep": t["sep_mean"]})
    return rows


def load_ionic(path):
    """Read the ionic device_ablation.json as data (read-only, never import upstream code).
    Returns None if absent so the driver degrades gracefully."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ablation.py -q`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add ablation.py tests/test_ablation.py
git commit -m "$(printf 'Add subtractive table, phi-vs-neuron row, ionic loader (Stage 3b)\n\nLeave-one-out at a calibrated-hard baseline; monolithic-vs-tiled sweep\nover a; read-only ionic JSON loader that tolerates a missing file.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 8: Driver `main()` + Verdict #2 artifact

**Files:**
- Modify: `ablation.py` (add `run_ablation` + `main`)
- Test: `tests/test_ablation.py` (tiny end-to-end shape test)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `run_ablation(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10), hard_cfg=None, sweep_specs=None, a_values=None, ionic_path=...) -> dict` with keys `{"sweeps", "subtractive", "phi_vs_neuron", "ceiling", "ionic", "audit"}`.
  - `main()` prints tables and dumps `ablation_parity3.json`.

The default `hard_cfg` is an initial guess near the expected sweep knees; the driver records it in the JSON. After the first real run, retune it (per the spec, §4.2) so the `full device (hard)` row is not all-PASS — this is a driver-tuning step, not a code change.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_ablation.py
def test_run_ablation_tiny_shape():
    res = ablation.run_ablation(H=4, n_epochs=15, seeds=range(2),
                                sweep_specs={"sigma_write": [0.0, 0.3]},
                                a_values=[0.4, 0.0], ceiling_seeds=range(1),
                                ionic_path="F:/nope/device_ablation.json")
    assert set(("sweeps", "subtractive", "phi_vs_neuron", "ceiling", "ionic", "audit")) <= set(res)
    assert res["audit"]["error_site"] == "off_array_cpu"
    assert "sigma_write" in res["sweeps"]
    assert res["ionic"] is None                                   # missing file tolerated
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ablation.py::test_run_ablation_tiny_shape -q`
Expected: FAIL with `AttributeError: module 'ablation' has no attribute 'run_ablation'`.

- [ ] **Step 3: Implement `run_ablation` + `main` in `ablation.py`**

```python
_DEFAULT_SWEEPS = {
    "nonlin": [0.0, 1.0, 2.0, 4.0, 8.0],
    "asym": [1.0, 0.7, 0.5, 0.3, 0.1],
    "n_levels": [0, 64, 32, 16, 8, 4],
    "sigma_write": [0.0, 0.02, 0.05, 0.1, 0.2, 0.4],
    "sigma_read": [0.0, 0.01, 0.02, 0.05, 0.1, 0.2],
    "drift": [0.0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "onoff": [100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.1],
    "a": [0.4, 0.2, 0.1, 0.05, 0.0],
}
# initial guess near the expected knees; retune after the first run so the row is not all-PASS (spec 4.2)
_DEFAULT_HARD = DeviceConfig(nonlin=6.0, asym=0.2, n_levels=8, sigma_write=0.2, sigma_read=0.1, drift=0.02)
_IONIC_PATH = r"F:\science-projects\self-assembly\device_ablation.json"


def run_ablation(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10), hard_cfg=None,
                 sweep_specs=None, a_values=None, ceiling_seeds=range(4), ionic_path=_IONIC_PATH):
    """Stage-3 Verdict #2 harness. Outcome recorded, not asserted."""
    from ceilings import jacobian_ceiling                       # local import: heavy SciPy path
    cfg = DeviceConfig()
    hard_cfg = _DEFAULT_HARD if hard_cfg is None else hard_cfg
    sweep_specs = _DEFAULT_SWEEPS if sweep_specs is None else sweep_specs
    a_values = _DEFAULT_SWEEPS["a"] if a_values is None else a_values
    X, y = parity3_data()
    topo = build_full_diff(H)
    topo_t = build_tiled_periphery(H)
    phi, dphi = make_read_nonlinearity(a)
    seeds = list(seeds)

    sweeps = {ax: sweep_axis(ax, vals, cfg, topo, X, y, V_drive, n_epochs, seeds, a_base=a)
              for ax, vals in sweep_specs.items()}
    subtractive = subtractive_table(hard_cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds)
    pvn = phi_vs_neuron(topo, topo_t, X, y, cfg, V_drive, a_values, n_epochs, seeds)
    ceil = jacobian_ceiling(topo, X, y, cfg.g_min, cfg.g_max, phi, dphi, V_drive, seeds=ceiling_seeds)
    ionic = load_ionic(ionic_path)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return {"H": H, "a": a, "n_epochs": n_epochs, "n_seeds": len(seeds),
            "hard_cfg": dataclasses.asdict(hard_cfg), "sweeps": sweeps, "subtractive": subtractive,
            "phi_vs_neuron": pvn, "ceiling": ceil["separation"], "ceiling_params_n": int(ceil["params"].size),
            "ionic": ionic, "audit": audit}


def main():
    res = run_ablation()
    print("=" * 72)
    print("STAGE 3 -- non-ideality ablation on parity-3 (Verdict #2)")
    print("=" * 72)
    print(f"audit: error={res['audit']['error_site']}  increment={res['audit']['increment_site']}")
    print(f"Jacobian representability ceiling (separation): {res['ceiling']:.4f}")
    print("\n-- subtractive table (frac_pass | sep_mean) --")
    for r in res["subtractive"]:
        print(f"  {r['cond']:<22}{r['frac_pass']:>6.2f} | {r['sep_mean']:>8.4f}")
    print("\n-- phi vs periphery neuron (frac_pass) --")
    print(f"  {'a':>6}{'monolithic':>14}{'tiled':>10}")
    for r in res["phi_vs_neuron"]:
        print(f"  {r['a']:>6.2f}{r['mono_frac']:>14.2f}{r['tiled_frac']:>10.2f}")
    print("\n-- per-gate sweeps: first foreclosure (frac_pass < 0.5) --")
    for ax, rows in res["sweeps"].items():
        knee = next((r["value"] for r in rows if r["frac_pass"] < 0.5), None)
        print(f"  {ax:<12} cliff at value={knee}")
    if res["ionic"] is not None:
        print(f"\nionic full-device frac_solved: "
              f"{next((r['frac_solved'] for r in res['ionic']['rows'] if r['cond']=='full device'), None)}")
    with open("ablation_parity3.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nraw numbers -> ablation_parity3.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tiny shape test, then the full suite**

Run: `python -m pytest tests/test_ablation.py -q`
Expected: PASS (5 tests).
Run: `python -m pytest -q`
Expected: PASS (all modules; suite well under ~90 s — tests use tiny seed/epoch/sweep counts).

- [ ] **Step 5: Commit**

```bash
git add ablation.py tests/test_ablation.py
git commit -m "$(printf 'Add Stage-3 ablation driver + Verdict #2 artifact (Stage 3b)\n\nrun_ablation + main(): per-gate sweeps, subtractive table, phi-vs-neuron\nrow, Jacobian ceiling, ionic comparison -> ablation_parity3.json.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Task 9: Run the driver, retune the hard baseline, record Verdict #2

**Files:**
- Create: `ablation_parity3.json` (driver output — committed as the Verdict #2 artifact)
- Create: `docs/superpowers/findings/2026-06-19-stage3-ablation-findings.md`
- Possibly modify: `ablation.py` (`_DEFAULT_HARD` retune only, if the baseline is all-PASS)

This task is *measurement + reporting*, not new mechanics. No assertions on the outcome.

- [ ] **Step 1: Run the full driver**

Run: `python ablation.py`
Expected: prints the tables; writes `ablation_parity3.json`. Runtime is minutes (10 seeds × full sweeps × 400 epochs) — acceptable for a driver.

- [ ] **Step 2: Inspect the `full device (hard)` row**

Open `ablation_parity3.json`. If `subtractive[0]` (`full device (hard)`) has `frac_pass == 1.0` (baseline not actually hard), retune `_DEFAULT_HARD` toward the knees revealed by `res["sweeps"]` (e.g., push `nonlin`, `sigma_write`, `drift` past their cliff onsets), then re-run `python ablation.py`. Repeat until the baseline is informative (`frac_pass` meaningfully < 1, so leave-one-out can recover it). Record the final config (the driver already dumps `hard_cfg` into the JSON).

- [ ] **Step 3: Write the findings doc (Observed / Interpretation strictly separate)**

Create `docs/superpowers/findings/2026-06-19-stage3-ablation-findings.md` with:
- **Observed:** the per-gate cliffs (value at which `frac_pass` crosses 0.5), the subtractive table (which removal recovered the most `frac_pass`), the phi-vs-neuron table (does monolithic foreclose as `a→0`? does tiled hold?), the Jacobian ceiling value, and the ionic full-device/cliff numbers — all as dumped, with seed counts.
- **Interpretation:** name the **binding non-ideality** and its realistic-severity cliff; state the **phi-vs-neuron answer** (is the device's own nonlinearity sufficient at realistic `a`, or is a periphery neuron required?); the **Verdict #2** status; the head-to-head with the ionic budget *with the metric caveat* (ionic `frac_solved` is exact-accuracy; ours is SNR≥3-gated — qualitative comparison only); and the unchanged half-co-located audit.
- Keep the two sections labelled and unmixed (house convention).

- [ ] **Step 4: Verify the suite is still green**

Run: `python -m pytest -q`
Expected: PASS (all tests).

- [ ] **Step 5: Commit**

```bash
git add ablation_parity3.json docs/superpowers/findings/2026-06-19-stage3-ablation-findings.md ablation.py
git commit -m "$(printf 'Record Stage-3 ablation findings + Verdict #2 (ablation_parity3.json)\n\nBinding non-ideality + phi-vs-neuron answer; ionic head-to-head with the\nmetric caveat. Audit unchanged (half co-located).\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

## Self-Review

**1. Spec coverage:**
- §1 Q-A (binding non-ideality) → Tasks 6 (sweeps) + 7 (subtractive table) + 9 (verdict). ✓
- §1 Q-B (phi-vs-neuron) → Tasks 1–4 (tiled net + Ohmic contrast smoke) + 7 (`phi_vs_neuron`) + 9. ✓
- §2 metric (`frac_pass` SNR≥3 + sep_mean + final_separation; ionic caveat) → Task 3 (`final_separation`), `_sweep` carries `frac_pass`/`final_mean`; caveat recorded in Task 9 findings. ✓
- §3 tiled net (closed-form virtual-ground MAC, `tanh`, analytic backprop, audit unchanged, bias-free oddness) → Tasks 1–2; oddness test in Task 1; audit in Task 3. ✓
- §4.1 sweeps incl. `onoff` span guard and `a` axis → Task 6 (`apply_axis` floors ratio ≥ 1.1). ✓
- §4.2 calibrated-hard subtractive table → Task 7 + Task 9 retune step. ✓
- §4.3 phi-vs-neuron sweep → Task 7. ✓
- §4.4 ionic comparison read-only → Task 7 (`load_ionic`) + Task 8 (`main` prints) + Task 9. ✓
- §5 `jacobian_ceiling` replaces DE; test pins ceiling ≥ in-situ → Task 5. ✓
- §6 module layout (`crossbar`, `periphery`, `manhattan`, `ceilings`, `ablation`) → Tasks 1–8. ✓
- §7 tests (`test_periphery`, `test_ablation`, `test_ceilings` add, `test_manhattan` add; runtime bound) → Tasks 1–8. ✓
- §8 delivery split 3a (Tasks 1–4) / 3b (Tasks 5–9). ✓

**2. Placeholder scan:** No `TBD`/`TODO`/"handle edge cases"/"similar to Task N". Every code step shows complete code. The only deliberately data-driven value is `_DEFAULT_HARD`, which Task 9 retunes against real sweep output (a measurement step, not a code placeholder). ✓

**3. Type consistency:**
- `grad_fn(topo, g, X, y, phi, dphi, V_drive, target=...)` — same signature for `monolithic_grad` (Task 3) and `tiled_gradient` (Task 2). ✓
- `forward_fn(topo, g, X, phi, dphi, V_drive)` — same for `forward` and `tiled_forward` (Task 1; `dphi` accepted/unused). ✓
- Param block order `[g1p, g1n, g2p, g2n]` consistent between `tiled_unpack` (Task 1) and `tiled_gradient`'s concatenation (Task 2). ✓
- `_sweep(...)` returns `frac_pass`, `sep_mean`, `final_mean` — consumed by `sweep_axis`/`subtractive_table`/`phi_vs_neuron` (Tasks 6–7). ✓
- `jacobian_ceiling(...)` returns `{"separation", "params"}` — consumed by `run_ablation` (Task 8, uses `ceil["separation"]`, `ceil["params"].size`). ✓
- `build_tiled_periphery(H)` → `TiledTopology` with `.n_params` consumed by `init_conductances` and `jacobian_ceiling`/`run_ablation`. ✓
