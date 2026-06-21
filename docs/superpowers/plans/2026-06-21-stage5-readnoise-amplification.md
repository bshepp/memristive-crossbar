# Stage 5 — Read-noise amplification under noisy training relaxations — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether the fully-co-located coupled rule binds on read noise *sooner* than the half-co-located Manhattan rule when the noise corrupts the **training** relaxations — the one place the audit could still show a divergence.

**Architecture:** A new `readnoise.py` composes the existing, verified clean-training primitives (`free_voltages`, `nudged_solve`, `monolithic_grad`, the device model) into noisy-training rule variants behind a default-off `train_sigma` knob. `manhattan.py` and `coupled.py` stay byte-identical; the only edit to a verified module is a backward-compatible `scale=1.0` on `memristor.apply_pulse` (the magnitude-pulse home). A driver mirrors the Stage-4.x pure-unit parallel pattern and emits three cliff tables.

**Tech Stack:** Python 3, NumPy, SciPy (transitively via `manhattan`→`ceilings`), `multiprocessing`, pytest. No new dependencies.

## Global Constraints

- **Run tests with `python -m pytest` from the project root** (no conftest/pyproject; tests import root modules). Bare `pytest` fails to import.
- **Self-containment:** write only inside `02-memristive-crossbar\`. Do not import from `self-assembly`. Vendored files (`solver.py`, `jacobian.py`, `task.py`, `crossbar.py`) are not edited.
- **Outcomes recorded, not asserted.** Tests assert *mechanics* + a low-bar smoke only. No test asserts a PASS/FORECLOSE verdict on the science.
- **Audit on every learning row:** Manhattan `error_site=off_array_cpu`; coupled `error_site=on_array_local`; `increment_site=physical_pulse` both.
- **Default-off contract:** at `train_sigma=0` (and `mode="sign"`) every new training function reproduces the existing clean-training function **bit-for-bit** for the same seed. This is a tested anchor, not a hope.
- **Co-author trailer on every commit:** `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Spec:** `docs/superpowers/specs/2026-06-21-stage5-readnoise-amplification-design.md` is the source of truth.

---

### Task 1: Backward-compatible `scale` on `apply_pulse` (the magnitude-pulse home)

**Files:**
- Modify: `memristor.py:34-49` (`apply_pulse`)
- Test: `tests/test_memristor.py` (append)

**Interfaces:**
- Consumes: nothing new.
- Produces: `apply_pulse(g, sign, cfg, rng, scale=1.0)` — `scale` is a scalar or per-element array broadcast over `g`, multiplying the deterministic step `dG`. `scale=1.0` reproduces current behavior bit-for-bit. Write noise is **not** scaled by `scale`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_memristor.py`:

```python
def test_scale_default_reproduces_current_pulse():
    # Default scale=1.0 must be bit-identical to an explicit scale=1.0 (and to no-scale behavior).
    cfg = _cfg(sigma_write=0.0)               # deterministic so rng streams can't differ
    g = np.array([2.0, 6.0, 9.0])
    a = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0))
    b = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=1.0)
    assert np.array_equal(a, b)


def test_scale_multiplies_deterministic_step():
    # IDEAL (linear, sigma_write=0): step is exactly dG0*span; scale must multiply it linearly.
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])
    step1 = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=1.0) - g
    step2 = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=2.0) - g
    assert np.allclose(step1, cfg.dG0 * span)
    assert np.allclose(step2, 2.0 * cfg.dG0 * span)


def test_scale_accepts_per_element_array():
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])
    scale = np.array([0.5, 3.0])
    step = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=scale) - g
    assert np.allclose(step, scale * cfg.dG0 * span)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_memristor.py -q -k scale`
Expected: FAIL — `apply_pulse() got an unexpected keyword argument 'scale'`.

- [ ] **Step 3: Add the `scale` parameter**

In `memristor.py`, change `apply_pulse` to:

```python
def apply_pulse(g, sign, cfg, rng, scale=1.0):
    """One programming pulse per element. sign>0 potentiate, sign<0 depress. `scale` (scalar or
    per-element array) multiplies the deterministic step magnitude; scale=1.0 is the nominal pulse and
    reproduces the fixed-amplitude behavior bit-for-bit. Cycle-to-cycle write noise is NOT scaled by
    `scale` (it models pulse-issue jitter, independent of amplitude). Returns the new g array."""
    g = np.asarray(g, float)
    G = (g - cfg.g_min) / _span(cfg)
    if sign > 0:
        dG = cfg.dG0 * scale * (1.0 - G) ** cfg.nonlin       # saturating potentiation
    else:
        dG = -cfg.dG0 * scale * cfg.asym * G ** cfg.nonlin   # saturating, asymmetric depression
    if cfg.sigma_write > 0:
        dG = dG + cfg.sigma_write * cfg.dG0 * rng.normal(size=G.shape)
    g_new = cfg.g_min + (G + dG) * _span(cfg)
    np.clip(g_new, cfg.g_min, cfg.g_max, out=g_new)          # bounds (on/off ratio)
    if cfg.n_levels and cfg.n_levels > 0:
        levels = np.linspace(cfg.g_min, cfg.g_max, cfg.n_levels)
        g_new = levels[np.argmin(np.abs(g_new[..., None] - levels), axis=-1)]
    return g_new
```

- [ ] **Step 4: Run the full memristor suite to verify pass + no regression**

Run: `python -m pytest tests/test_memristor.py -q`
Expected: PASS (all, including the pre-existing gate-off contracts).

- [ ] **Step 5: Commit**

```bash
git add memristor.py tests/test_memristor.py
git commit -m "Add backward-compatible scale to apply_pulse (Stage-5 magnitude-pulse home)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: `noisy_read` + `manhattan_step_noisy`

**Files:**
- Create: `readnoise.py`
- Test: `tests/test_readnoise.py`

**Interfaces:**
- Consumes: `apply_pulse(scale=...)` (Task 1); `manhattan.monolithic_grad`, `manhattan.init_conductances`, `manhattan.evaluate_separation`; `memristor.apply_drift, DeviceConfig, IDEAL`; `crossbar.forward, build_full_diff, make_read_nonlinearity`; `task.parity3_data, separation, verdict`.
- Produces:
  - `noisy_read(g, sigma, cfg, rng) -> ndarray` — `g + sigma·span·N(0,1)`, clipped to `[g_min, g_max]`; `sigma<=0` returns a clean copy **without drawing from rng**.
  - `manhattan_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3, train_sigma=0.0) -> (g_new, audit)` — one noisy forward read for the off-array gradient, sign pulse on the true `g`. At `train_sigma=0` reproduces `manhattan.manhattan_step` bit-for-bit.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_readnoise.py`:

```python
import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity
from memristor import DeviceConfig
from task import parity3_data
from manhattan import manhattan_step
import readnoise as rn


def test_noisy_read_zero_sigma_is_clean_copy_no_rng_draw():
    cfg = DeviceConfig()
    g = np.array([0.5, 5.0, 9.0])
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    out = rn.noisy_read(g, 0.0, cfg, rng)
    assert np.array_equal(out, g)
    assert rng.bit_generator.state == before          # sigma<=0 must not consume the rng stream


def test_noisy_read_scale_and_bounds():
    cfg = DeviceConfig()
    span = cfg.g_max - cfg.g_min
    g = np.full(20000, 5.0)
    out = rn.noisy_read(g, 0.02, cfg, np.random.default_rng(0))
    assert abs(np.std(out) - 0.02 * span) < 0.01      # additive noise scaled by span
    assert np.all(out >= cfg.g_min - 1e-9) and np.all(out <= cfg.g_max + 1e-9)


def test_manhattan_step_noisy_reproduces_clean_at_zero_sigma():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    cfg = DeviceConfig()
    g0 = np.full(topo.n_params, 5.0)
    gA, aA = manhattan_step(topo, g0, X, y, phi, dphi, 1.5, cfg, np.random.default_rng(7))
    gB, aB = rn.manhattan_step_noisy(topo, g0, X, y, phi, dphi, 1.5, cfg,
                                     np.random.default_rng(7), train_sigma=0.0)
    assert np.array_equal(gA, gB)
    assert aB == aA == {"rule": "manhattan_sign", "error_site": "off_array_cpu",
                        "increment_site": "physical_pulse"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'readnoise'`.

- [ ] **Step 3: Create `readnoise.py` with the module docstring, imports, and the two functions**

```python
"""Stage 5 -- read-noise amplification under NOISY TRAINING relaxations. The first study to depart from
the clean-training convention of Verdicts #1-#3: read noise (train_sigma) is injected into the training
relaxations themselves, for BOTH rules, behind a default-off knob (train_sigma=0 reproduces the clean
rules bit-for-bit). Eval is held at cfg.sigma_read (clean-eval convention). Coupled draws TWO independent
noisy reads per step (free+nudged); Manhattan draws ONE (forward) -- faithful device physics, part of the
hypothesis. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-21-stage5-readnoise-amplification-design.md."""
import argparse
import json
import multiprocessing as mp

import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent, forward
from coupled import free_voltages, nudged_solve, _SIGMA
from manhattan import init_conductances, evaluate_separation, monolithic_grad
from memristor import apply_pulse, apply_drift, DeviceConfig
from task import parity3_data, separation, verdict


def noisy_read(g, sigma, cfg, rng):
    """A read-noise draw with an EXPLICIT sigma (the training read noise), independent of cfg.sigma_read
    (the eval read noise). g + sigma*span*N(0,1), clipped to bounds. sigma<=0 -> clean copy, no rng draw."""
    g = np.asarray(g, float)
    if sigma <= 0:
        return g.copy()
    span = cfg.g_max - cfg.g_min
    g_read = g + sigma * span * rng.normal(size=g.shape)
    return np.clip(g_read, cfg.g_min, cfg.g_max)


def manhattan_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3, train_sigma=0.0):
    """One Manhattan step with the OFF-ARRAY gradient computed from ONE noisy forward read; the sign pulse
    hits the TRUE g (read noise corrupts the measurement, not the state). train_sigma=0 == manhattan_step."""
    g_meas = noisy_read(g, train_sigma, cfg, rng)                 # one physical forward read
    grad = monolithic_grad(topo, g_meas, X, y, phi, dphi, V_drive, target=target)
    sign = np.sign(grad)
    g_new = g.copy()
    pot = sign < 0
    dep = sign > 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return g_new, audit
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add readnoise.py tests/test_readnoise.py
git commit -m "Add readnoise.noisy_read + manhattan_step_noisy (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: `coupled_step_noisy` (sign + magnitude modes)

**Files:**
- Modify: `readnoise.py`
- Test: `tests/test_readnoise.py` (append)

**Interfaces:**
- Consumes: `coupled.free_voltages, coupled.nudged_solve, coupled._SIGMA`; `crossbar.make_cocontent`; `noisy_read` (Task 2); `apply_pulse(scale=...)` (Task 1).
- Produces: `coupled_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta=0.1, target=0.3, train_sigma=0.0, mode="sign") -> (g_new, audit)` — two independent noisy reads (free + nudged); `mode="sign"` → sign pulse (reproduces `coupled.coupled_step` at `train_sigma=0`); `mode="magnitude"` → mean-normalized (cap 3×) per-edge step. Audit rule tag `coupled_learning` / `coupled_learning_mag`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_readnoise.py`:

```python
from crossbar import make_cocontent
from coupled import coupled_step


def test_coupled_step_noisy_sign_reproduces_clean_at_zero_sigma():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    cfg = DeviceConfig()
    g0 = np.full(topo.n_params, 5.0)
    gA, aA = coupled_step(topo, g0, X, y, phi, dphi, 1.5, cfg, np.random.default_rng(3), s_fn)
    gB, aB = rn.coupled_step_noisy(topo, g0, X, y, phi, dphi, 1.5, cfg, np.random.default_rng(3),
                                   s_fn, train_sigma=0.0, mode="sign")
    assert np.array_equal(gA, gB)
    assert aB == aA
    assert aB["error_site"] == "on_array_local"


def test_coupled_step_noisy_magnitude_audit_tag():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    cfg = DeviceConfig()
    g0 = np.full(topo.n_params, 5.0)
    _, audit = rn.coupled_step_noisy(topo, g0, X, y, phi, dphi, 1.5, cfg, np.random.default_rng(3),
                                     s_fn, train_sigma=0.0, mode="magnitude")
    assert audit["rule"] == "coupled_learning_mag"
    assert audit["error_site"] == "on_array_local"
    assert audit["increment_site"] == "physical_pulse"


def test_magnitude_scale_is_mean_normalized_and_capped():
    # Unit-test the scale rule directly: mean(scale over nonzero-step edges) ~ 1, max <= 3.
    dg = np.array([0.1, -0.2, 0.0, 5.0, -0.05])
    scale = rn._mag_scale(dg)
    m = np.abs(dg)
    assert np.allclose(scale, np.clip(m / np.mean(m), 0.0, 3.0))
    assert scale.max() <= 3.0 + 1e-12


def test_magnitude_scale_zero_vector_falls_back_to_ones():
    scale = rn._mag_scale(np.zeros(5))
    assert np.allclose(scale, 1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_readnoise.py -q -k coupled_step_noisy or magnitude_scale`
Expected: FAIL — `module 'readnoise' has no attribute 'coupled_step_noisy'` / `_mag_scale`.

- [ ] **Step 3: Add `_mag_scale` and `coupled_step_noisy` to `readnoise.py`**

```python
def _mag_scale(dg):
    """Mean-normalized, 3x-capped per-edge step magnitude (Effect B). Mean step == the sign rule's; only
    the per-edge distribution carries magnitude info. Zero vector -> all-ones (nominal step)."""
    m = np.abs(np.asarray(dg, float))
    denom = float(np.mean(m))
    if denom <= 1e-12:
        return np.ones_like(m)
    return np.clip(m / denom, 0.0, 3.0)


def coupled_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn, beta=0.1, target=0.3,
                       train_sigma=0.0, mode="sign"):
    """One coupled-learning step under noisy training. TWO independent physical reads: free over g_free,
    nudged over g_nudge (the nudge err uses the noisy free output). Local per-edge co-content difference
    dg = _SIGMA/beta * sum(s(dV^N) - s(dV^F)); no CPU gradient. mode='sign' -> fixed-amplitude sign pulse
    (== coupled.coupled_step at train_sigma=0). mode='magnitude' -> mean-normalized variable-amplitude pulse
    (Effect B). The pulse hits the TRUE g."""
    g_free = noisy_read(g, train_sigma, cfg, rng)                # read #1 (free relaxation)
    g_nudge = noisy_read(g, train_sigma, cfg, rng)               # read #2 (nudged relaxation, independent)
    Vf = free_voltages(topo, g_free, X, phi, dphi, V_drive)
    Vn = nudged_solve(topo, g_nudge, X, y, phi, dphi, V_drive, beta, target, Vf=Vf)
    dg = np.zeros(topo.n_params)
    for (a, b, idx) in topo.param_edges:
        sf = np.asarray(s_fn(Vf[:, a] - Vf[:, b]), float)
        sn = np.asarray(s_fn(Vn[:, a] - Vn[:, b]), float)
        dg[idx] = _SIGMA * float(np.sum(sn - sf)) / beta
    s = np.sign(dg)
    g_new = g.copy()
    pot = s > 0
    dep = s < 0
    scale = _mag_scale(dg) if mode == "magnitude" else None
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng, scale=(scale[pot] if scale is not None else 1.0))
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng, scale=(scale[dep] if scale is not None else 1.0))
    tag = "coupled_learning_mag" if mode == "magnitude" else "coupled_learning"
    audit = {"rule": tag, "error_site": "on_array_local", "increment_site": "physical_pulse"}
    return g_new, audit
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: PASS (7 tests total).

- [ ] **Step 5: Commit**

```bash
git add readnoise.py tests/test_readnoise.py
git commit -m "Add coupled_step_noisy (sign + mean-normalized magnitude modes) (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: `train_manhattan_noisy` + `train_coupled_noisy` (with clean-reproduction anchors)

**Files:**
- Modify: `readnoise.py`
- Test: `tests/test_readnoise.py` (append)

**Interfaces:**
- Consumes: `manhattan_step_noisy`, `coupled_step_noisy`, `init_conductances`, `evaluate_separation`, `apply_drift`, `forward`, `separation`, `make_cocontent`.
- Produces:
  - `train_manhattan_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, train_sigma=0.0) -> dict` with keys `{"g","separation","final_separation","curve","audit"}`. At `train_sigma=0` == `manhattan.train(seed=...)` bit-for-bit.
  - `train_coupled_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3, beta=0.1, s_fn=None, train_sigma=0.0, mode="sign") -> dict` (same keys). At `train_sigma=0, mode="sign"` == `coupled.train_coupled(seed=...)` bit-for-bit.

- [ ] **Step 1: Write the failing tests (the consistency anchors)**

Append to `tests/test_readnoise.py`:

```python
from manhattan import train as train_manhattan_clean
from coupled import train_coupled as train_coupled_clean


def test_train_manhattan_noisy_reproduces_clean_at_zero_sigma():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    cfg = DeviceConfig()
    a = train_manhattan_clean(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=5, seed=2)
    b = rn.train_manhattan_noisy(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=5, seed=2, train_sigma=0.0)
    assert np.array_equal(a["g"], b["g"])
    assert a["separation"] == b["separation"]
    assert a["final_separation"] == b["final_separation"]


def test_train_coupled_noisy_reproduces_clean_at_zero_sigma():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    cfg = DeviceConfig()
    a = train_coupled_clean(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=5, seed=1, s_fn=s_fn)
    b = rn.train_coupled_noisy(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=5, seed=1, s_fn=s_fn,
                               train_sigma=0.0, mode="sign")
    assert np.array_equal(a["g"], b["g"])
    assert a["separation"] == b["separation"]


def test_train_coupled_noisy_runs_with_noise_and_magnitude():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    cfg = DeviceConfig()
    r = rn.train_coupled_noisy(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=4, seed=0, s_fn=s_fn,
                               train_sigma=0.05, mode="magnitude")
    assert set(r) == {"g", "separation", "final_separation", "curve", "audit"}
    assert r["audit"]["rule"] == "coupled_learning_mag"
    assert len(r["curve"]) == 4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_readnoise.py -q -k train`
Expected: FAIL — `module 'readnoise' has no attribute 'train_manhattan_noisy'`.

- [ ] **Step 3: Add the two training functions to `readnoise.py`**

```python
def train_manhattan_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3,
                          train_sigma=0.0):
    """Full-batch Manhattan training with noisy training reads. Eval is CLEAN-convention (cfg.sigma_read).
    train_sigma=0 reproduces manhattan.train. Outcome reported, not asserted."""
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep, best_g = -np.inf, g.copy()
    for _ in range(n_epochs):
        g, audit = manhattan_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng,
                                        target=target, train_sigma=train_sigma)
        g = apply_drift(g, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward(topo, g, X, phi, dphi, V_drive), y)
        curve.append(ep_sep)
        if ep_sep > best_sep:
            best_sep, best_g = ep_sep, g.copy()
    sep_mean, _ = evaluate_separation(topo, best_g, X, y, phi, dphi, V_drive, cfg, rng)
    final_mean, _ = evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng)
    return {"g": best_g, "separation": float(sep_mean), "final_separation": float(final_mean),
            "curve": curve, "audit": audit}


def train_coupled_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3,
                        beta=0.1, s_fn=None, train_sigma=0.0, mode="sign"):
    """Full-batch coupled-learning training with noisy training reads (two per step). Eval is CLEAN-
    convention. train_sigma=0, mode='sign' reproduces coupled.train_coupled. Outcome reported, not asserted."""
    if s_fn is None:
        s_fn = make_cocontent(0.4)
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep, best_g = -np.inf, g.copy()
    for _ in range(n_epochs):
        g, audit = coupled_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, s_fn,
                                      beta=beta, target=target, train_sigma=train_sigma, mode=mode)
        g = apply_drift(g, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward(topo, g, X, phi, dphi, V_drive), y)
        curve.append(ep_sep)
        if ep_sep > best_sep:
            best_sep, best_g = ep_sep, g.copy()
    sep_mean, _ = evaluate_separation(topo, best_g, X, y, phi, dphi, V_drive, cfg, rng)
    final_mean, _ = evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng)
    return {"g": best_g, "separation": float(sep_mean), "final_separation": float(final_mean),
            "curve": curve, "audit": audit}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: PASS (10 tests total).

- [ ] **Step 5: Commit**

```bash
git add readnoise.py tests/test_readnoise.py
git commit -m "Add train_{manhattan,coupled}_noisy with clean-reproduction anchors (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: pure-unit sweep + `run_readnoise` (work-list, parallel, reassembly)

**Files:**
- Modify: `readnoise.py`
- Test: `tests/test_readnoise.py` (append)

**Interfaces:**
- Consumes: `train_manhattan_noisy`, `train_coupled_noisy`, `evaluate_separation`, `verdict`, `build_full_diff`, `parity3_data`, `make_read_nonlinearity`, `make_cocontent`, `DeviceConfig`.
- Produces:
  - `_readnoise_sweep(rule, mode, cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn, beta, target, train_sigma) -> {"sep_mean","sep_per_seed","final_mean","frac_pass","audit"}` (constant eval seed 12345; pure).
  - `_unit_result(rule, mode, train_sigma, beta, H, a, V_drive, n_epochs, seeds, target) -> row` — picklable, primitives only; rebuilds topo/task/cfg/phi/s_fn.
  - `_run_unit(spec) -> _unit_result(**spec)` (top-level Pool worker).
  - `DEFAULT_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]`, `DEFAULT_BETAS = [0.02, 0.05, 0.1, 0.2, 0.5]`.
  - `run_readnoise(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3, sigmas=None, betas=None, nproc=1) -> dict` with keys `{"H","a","n_epochs","n_seeds","beta","sigmas","betas","head_to_head","grid","audit"}`. `head_to_head` keys: `manhattan_sign`, `coupled_sign`, `coupled_magnitude` (each a list of σ-ordered rows at default β). `grid` keys: `sign`, `magnitude` (each a list of rows over β×σ). Each row carries `rule, mode, train_sigma, beta` + the sweep keys. `nproc=2` is bit-identical to `nproc=1`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_readnoise.py`:

```python
import json


def test_readnoise_sweep_keys_and_audit():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    r = rn._readnoise_sweep("coupled", "sign", DeviceConfig(), topo, X, y, phi, dphi, 1.5,
                            4, [0, 1], s_fn, 0.1, 0.3, 0.05)
    assert set(r) == {"sep_mean", "sep_per_seed", "final_mean", "frac_pass", "audit"}
    assert r["audit"]["error_site"] == "on_array_local"
    assert len(r["sep_per_seed"]) == 2


def test_unit_result_deterministic_and_tagged():
    kw = dict(rule="coupled", mode="magnitude", train_sigma=0.05, beta=0.1, H=4, a=0.4, V_drive=1.5,
              n_epochs=3, seeds=[0, 1], target=0.3)
    a = rn._unit_result(**kw)
    b = rn._unit_result(**kw)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["rule"] == "coupled" and a["mode"] == "magnitude" and a["train_sigma"] == 0.05


def test_run_readnoise_structure_and_parallel_determinism():
    sig = [0.0, 0.1]
    bet = [0.05, 0.1]
    r1 = rn.run_readnoise(H=4, n_epochs=3, seeds=range(2), beta=0.1, sigmas=sig, betas=bet, nproc=1)
    assert set(r1["head_to_head"]) == {"manhattan_sign", "coupled_sign", "coupled_magnitude"}
    assert set(r1["grid"]) == {"sign", "magnitude"}
    # manhattan: one row per sigma; coupled grid: |modes| handled separately, |betas|*|sigmas| each
    assert [row["train_sigma"] for row in r1["head_to_head"]["manhattan_sign"]] == sig
    assert len(r1["grid"]["sign"]) == len(bet) * len(sig)
    # head_to_head coupled columns are the grid sliced at default beta
    assert all(row["beta"] == 0.1 for row in r1["head_to_head"]["coupled_sign"])
    assert [row["train_sigma"] for row in r1["head_to_head"]["coupled_sign"]] == sig
    assert r1["audit"]["coupled_sign"]["error_site"] == "on_array_local"
    assert r1["audit"]["manhattan_sign"]["error_site"] == "off_array_cpu"

    r2 = rn.run_readnoise(H=4, n_epochs=3, seeds=range(2), beta=0.1, sigmas=sig, betas=bet, nproc=2)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)  # parallel == serial
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_readnoise.py -q -k "sweep_keys or unit_result_det or run_readnoise"`
Expected: FAIL — `module 'readnoise' has no attribute '_readnoise_sweep'`.

- [ ] **Step 3: Add the sweep, unit, and driver to `readnoise.py`**

```python
DEFAULT_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]      # training read-noise fraction of span
DEFAULT_BETAS = [0.02, 0.05, 0.1, 0.2, 0.5]


def _readnoise_sweep(rule, mode, cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn,
                     beta, target, train_sigma):
    """Run one rule/mode over seeds at fixed (beta, train_sigma); clean-eval each via evaluate_separation;
    count SNR>=3 PASSes. Fresh constant-seed eval RNG -> pure function (determinism + safe parallelism)."""
    seps, finals, hits = [], [], 0
    rng = np.random.default_rng(12345)
    audit = None
    seeds = list(seeds)
    for s in seeds:
        if rule == "manhattan":
            res = train_manhattan_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs,
                                        seed=int(s), target=target, train_sigma=train_sigma)
        elif rule == "coupled":
            res = train_coupled_noisy(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs,
                                      seed=int(s), target=target, beta=beta, s_fn=s_fn,
                                      train_sigma=train_sigma, mode=mode)
        else:
            raise ValueError(f"unknown rule {rule!r}")
        audit = res["audit"]
        finals.append(res["final_separation"])
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            hits += 1
    return {"sep_mean": float(np.mean(seps)), "sep_per_seed": [float(v) for v in seps],
            "final_mean": float(np.mean(finals)), "frac_pass": hits / len(seeds), "audit": audit}


def _unit_result(rule, mode, train_sigma, beta, H, a, V_drive, n_epochs, seeds, target):
    """ONE sweep unit -- a pure function of PRIMITIVES ONLY (picklable; Windows-spawn-safe). Rebuilds
    topo/task/cfg/phi/s_fn and runs one (rule, mode, train_sigma, beta) column. Returns a tagged row."""
    topo = build_full_diff(H)
    X, y = parity3_data()
    cfg = DeviceConfig()
    phi, dphi = make_read_nonlinearity(a)
    s_fn = make_cocontent(a)
    sw = _readnoise_sweep(rule, mode, cfg, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds),
                          s_fn, beta, target, train_sigma)
    return {"rule": rule, "mode": mode, "train_sigma": train_sigma, "beta": beta, **sw}


def _run_unit(spec):
    """Top-level Pool worker: unpack a spec dict into _unit_result (picklable boundary)."""
    return _unit_result(**spec)


def run_readnoise(H=8, a=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3,
                  sigmas=None, betas=None, nproc=1):
    """Stage-5: read-noise-in-training head-to-head (Manhattan vs coupled, both sign-pulse) + the coupled
    sigma x beta grid (Effect A) + a coupled magnitude-pulse variant (Effect B). Outcome recorded, not
    asserted. nproc>1 runs the pure units across processes; the result is bit-identical to nproc=1."""
    sigmas = DEFAULT_SIGMAS if sigmas is None else list(sigmas)
    betas = DEFAULT_BETAS if betas is None else list(betas)
    if beta not in betas:
        betas = sorted(set(betas) | {beta})
    seeds = list(seeds)
    shared = dict(H=H, a=a, V_drive=V_drive, n_epochs=n_epochs, seeds=seeds, target=target)

    work = []
    for s in sigmas:                                       # manhattan: one column (no beta dependence)
        work.append({"rule": "manhattan", "mode": "sign", "train_sigma": s, "beta": beta, **shared})
    for mode in ("sign", "magnitude"):                     # coupled grid: mode x beta x sigma
        for b in betas:
            for s in sigmas:
                work.append({"rule": "coupled", "mode": mode, "train_sigma": s, "beta": b, **shared})

    if nproc and nproc > 1:
        with mp.Pool(nproc) as pool:
            results = pool.map(_run_unit, work)            # Pool.map preserves input order
    else:
        results = [_run_unit(w) for w in work]

    man = [r for r in results if r["rule"] == "manhattan"]
    grid = {"sign": [r for r in results if r["rule"] == "coupled" and r["mode"] == "sign"],
            "magnitude": [r for r in results if r["rule"] == "coupled" and r["mode"] == "magnitude"]}
    head = {"manhattan_sign": man,
            "coupled_sign": [r for r in grid["sign"] if r["beta"] == beta],
            "coupled_magnitude": [r for r in grid["magnitude"] if r["beta"] == beta]}
    audit = {k: (v[0]["audit"] if v else None) for k, v in head.items()}
    return {"H": H, "a": a, "n_epochs": n_epochs, "n_seeds": len(seeds), "beta": beta,
            "sigmas": sigmas, "betas": betas, "head_to_head": head, "grid": grid, "audit": audit}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: PASS (13 tests total).

- [ ] **Step 5: Commit**

```bash
git add readnoise.py tests/test_readnoise.py
git commit -m "Add run_readnoise: pure-unit work-list, parallel map, reassembly (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: cliff tables + `main`/CLI + `--quick`

**Files:**
- Modify: `readnoise.py`
- Test: `tests/test_readnoise.py` (append)

**Interfaces:**
- Consumes: the `run_readnoise` result dict (Task 5).
- Produces:
  - `_first_foreclosure(rows, thresh=0.5, key="train_sigma")` — first row whose `frac_pass < thresh`, returns `row[key]` or `None`.
  - `cliff_table(result) -> {"manhattan_sign_cliff","coupled_sign_cliff","coupled_magnitude_cliff","coupled_over_manhattan"}` (the headline ratio; `None` if either cliff is `None`/0).
  - `beta_scaling_table(result) -> [{"beta","coupled_sign_cliff"}]` (Effect A signature).
  - `mode_table(result) -> [{"train_sigma","sign_frac","mag_frac","sign_sep","mag_sep"}]` at default β (Effect B).
  - `main(argv=None)` — argparse `--nproc/--out/--epochs/--seeds/--quick`; default out `readnoise_parity3.json`. `--quick` uses `_QUICK`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_readnoise.py`:

```python
def test_cliff_table_ratio_and_foreclosure():
    result = {"beta": 0.1, "sigmas": [0.0, 0.05, 0.1], "betas": [0.1], "head_to_head": {
        "manhattan_sign": [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 1.0},
                           {"train_sigma": 0.1, "frac_pass": 0.0}],
        "coupled_sign":   [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 0.0},
                           {"train_sigma": 0.1, "frac_pass": 0.0}],
        "coupled_magnitude": [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 0.0},
                              {"train_sigma": 0.1, "frac_pass": 0.0}]}}
    ct = rn.cliff_table(result)
    assert ct["manhattan_sign_cliff"] == 0.1
    assert ct["coupled_sign_cliff"] == 0.05
    assert abs(ct["coupled_over_manhattan"] - 0.5) < 1e-12     # coupled forecloses at half the sigma


def test_beta_scaling_table_reads_grid_per_beta():
    result = {"beta": 0.1, "sigmas": [0.0, 0.05], "betas": [0.05, 0.1], "grid": {"sign": [
        {"beta": 0.05, "train_sigma": 0.0, "frac_pass": 1.0}, {"beta": 0.05, "train_sigma": 0.05, "frac_pass": 0.0},
        {"beta": 0.1, "train_sigma": 0.0, "frac_pass": 1.0}, {"beta": 0.1, "train_sigma": 0.05, "frac_pass": 1.0}]}}
    bt = {row["beta"]: row["coupled_sign_cliff"] for row in rn.beta_scaling_table(result)}
    assert bt[0.05] == 0.05      # smaller beta -> forecloses earlier
    assert bt[0.1] is None       # larger beta -> no foreclosure in this toy grid


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "q.json"
    rn.main(["--quick", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data["head_to_head"]) == {"manhattan_sign", "coupled_sign", "coupled_magnitude"}
    assert data["audit"]["coupled_sign"]["error_site"] == "on_array_local"
    assert data["audit"]["manhattan_sign"]["error_site"] == "off_array_cpu"
    # low bar: structure only -- no PASS/FORECLOSE assertion (outcomes recorded, not asserted)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_readnoise.py -q -k "cliff_table or beta_scaling or main_quick"`
Expected: FAIL — `module 'readnoise' has no attribute 'cliff_table'`.

- [ ] **Step 3: Add the tables and `main` to `readnoise.py`**

```python
def _first_foreclosure(rows, thresh=0.5, key="train_sigma"):
    """The first row whose frac_pass falls below `thresh` (the foreclosure cliff), or None."""
    return next((r[key] for r in rows if r["frac_pass"] < thresh), None)


def cliff_table(result):
    """Headline: first-foreclosure train_sigma for each series at default beta, plus the coupled/Manhattan
    ratio (<<1 => coupled binds sooner => CONFIRMED; ~1 => REFUTED). Pure post-processing; recorded, not
    asserted."""
    h = result["head_to_head"]
    m = _first_foreclosure(h["manhattan_sign"])
    cs = _first_foreclosure(h["coupled_sign"])
    cm = _first_foreclosure(h["coupled_magnitude"])
    ratio = (cs / m) if (m and cs) else None
    return {"manhattan_sign_cliff": m, "coupled_sign_cliff": cs,
            "coupled_magnitude_cliff": cm, "coupled_over_manhattan": ratio}


def beta_scaling_table(result):
    """Effect A signature: coupled-sign first-foreclosure train_sigma as a function of beta (smaller beta
    should foreclose earlier if the beta/sigma sign-SNR mechanism holds)."""
    out = []
    rows = result["grid"]["sign"]
    for b in result["betas"]:
        col = sorted([r for r in rows if r["beta"] == b], key=lambda r: r["train_sigma"])
        out.append({"beta": b, "coupled_sign_cliff": _first_foreclosure(col)})
    return out


def mode_table(result):
    """Effect B: coupled sign vs magnitude at default beta, per train_sigma."""
    h = result["head_to_head"]
    sign = {r["train_sigma"]: r for r in h["coupled_sign"]}
    mag = {r["train_sigma"]: r for r in h["coupled_magnitude"]}
    return [{"train_sigma": s, "sign_frac": sign[s]["frac_pass"], "mag_frac": mag[s]["frac_pass"],
             "sign_sep": sign[s]["sep_mean"], "mag_sep": mag[s]["sep_mean"]} for s in sorted(sign)]


# A tiny subset for --quick: a clean point + one noisy point, two betas, so a local end-to-end smoke runs
# in seconds before paying for the full EC2 sweep.
_QUICK = {"sigmas": [0.0, 0.1], "betas": [0.05, 0.1]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-noise amplification under noisy training (Stage-5).")
    ap.add_argument("--nproc", type=int, default=1, help="parallel worker processes (units are pure)")
    ap.add_argument("--out", default="readnoise_parity3.json")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke (few sigmas/betas/seeds/epochs)")
    args = ap.parse_args(argv)

    if args.quick:
        res = run_readnoise(H=8, n_epochs=20, seeds=range(2), sigmas=_QUICK["sigmas"],
                            betas=_QUICK["betas"], nproc=args.nproc)
    else:
        res = run_readnoise(n_epochs=args.epochs, seeds=range(args.seeds), nproc=args.nproc)

    ct = cliff_table(res)
    print("=" * 78)
    print("STAGE 5 -- read-noise amplification under noisy training relaxations (parity-3)")
    print("=" * 78)
    print(f"manhattan: {res['audit']['manhattan_sign']['error_site']}    "
          f"coupled: {res['audit']['coupled_sign']['error_site']}    "
          f"n_seeds={res['n_seeds']} n_epochs={res['n_epochs']} default_beta={res['beta']}")
    print("\n-- head-to-head first foreclosure in train_sigma (frac_pass<0.5), default beta --")
    print(f"  manhattan_sign      cliff = {ct['manhattan_sign_cliff']}")
    print(f"  coupled_sign        cliff = {ct['coupled_sign_cliff']}")
    print(f"  coupled_magnitude   cliff = {ct['coupled_magnitude_cliff']}")
    print(f"  coupled/manhattan ratio   = {ct['coupled_over_manhattan']}  (<<1 => coupled binds sooner)")
    print("\n-- Effect A: coupled-sign cliff vs beta (smaller beta should foreclose earlier) --")
    for row in beta_scaling_table(res):
        print(f"  beta={row['beta']:<6} cliff(train_sigma) = {row['coupled_sign_cliff']}")
    print("\n-- Effect B: coupled sign vs magnitude at default beta (frac_pass) --")
    for row in mode_table(res):
        print(f"  train_sigma={row['train_sigma']:<6} sign={row['sign_frac']:.2f}  mag={row['mag_frac']:.2f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nraw numbers -> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the full readnoise suite to verify pass**

Run: `python -m pytest tests/test_readnoise.py -q`
Expected: PASS (16 tests total).

- [ ] **Step 5: Commit**

```bash
git add readnoise.py tests/test_readnoise.py
git commit -m "Add cliff/beta-scaling/mode tables + main/CLI with --quick (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 7: Point the EC2 infra at `readnoise.py`

**Files:**
- Modify: `infra/launch_study.py:27-34` (`JOB_NAME`, `MODULES`) + docstring
- Modify: `infra/userdata.sh` (script name + output filename; keep `nproc --all`)
- Modify: `tests/test_infra.py` (entry point + output guards)

**Interfaces:**
- Consumes: `readnoise.py` (Tasks 2–6) and its import closure (`coupled, manhattan, ceilings, crossbar, solver, jacobian, memristor, task`).
- Produces: infra that runs `python3 readnoise.py --nproc $(nproc --all) --out readnoise_parity3.json` on EC2 and uploads `readnoise_parity3.json` to S3.

- [ ] **Step 1: Update the test guards first (they encode the contract)**

In `tests/test_infra.py`:

Change `test_prefix_and_modules_exist` to require the new module:

```python
def test_prefix_and_modules_exist():
    mod = _load_launch()
    assert mod.PREFIX == "memristive-crossbar"
    assert "readnoise.py" in mod.MODULES
    for m in mod.MODULES:
        assert os.path.exists(os.path.join(ROOT, m)), f"missing runtime module {m}"
```

Change the import-closure BFS to start from the new entry point:

```python
def test_modules_cover_import_closure():
    mod = _load_launch()
    have = {m[:-3] for m in mod.MODULES}                 # strip .py
    seen, frontier = set(), {"readnoise"}
    while frontier:
        cur = frontier.pop()
        if cur in seen:
            continue
        seen.add(cur)
        frontier |= _local_imports(os.path.join(ROOT, cur + ".py"), ROOT)
    assert seen <= have, f"MODULES missing import-closure members: {seen - have}"
```

Change `test_userdata_runs_study_and_self_terminates` to the new script/output (keep the `nproc --all` guard):

```python
def test_userdata_runs_study_and_self_terminates():
    with open(os.path.join(ROOT, "infra", "userdata.sh"), encoding="utf-8") as f:
        ud = f.read()
    assert "pip3 install numpy scipy" in ud            # ceilings (via manhattan) needs scipy
    assert "OMP_NUM_THREADS" in ud
    assert "readnoise.py --nproc" in ud
    # Must use `nproc --all`, not bare `nproc`: GNU nproc honors OMP_NUM_THREADS=1 (set above for BLAS),
    # so bare `nproc` returns 1 and the sweep runs serially past the watchdog. Regression guard.
    assert "nproc --all" in ud
    assert "readnoise_parity3.json" in ud
    assert "shutdown -h now" in ud                     # self-terminate
    assert "sleep 3600" in ud                          # watchdog
```

- [ ] **Step 2: Run the infra tests to verify they fail**

Run: `python -m pytest tests/test_infra.py -q`
Expected: FAIL — `assert "readnoise.py" in mod.MODULES`, userdata assertions.

- [ ] **Step 3: Update `infra/launch_study.py`**

Change the constants block (lines ~27–34):

```python
JOB_NAME = "memristive-crossbar-readnoise-amplification"
BUCKET = "3body-compute-290318"
PREFIX = "memristive-crossbar"

# Runtime modules the study imports (uploaded flat to s3://BUCKET/PREFIX/code/). Superset of the full
# import closure of readnoise.py -- verified by tests/test_infra.py::test_modules_cover_import_closure.
MODULES = ["readnoise.py", "coupled_ablation.py", "coupled.py", "ablation.py", "manhattan.py",
           "ceilings.py", "crossbar.py", "solver.py", "jacobian.py", "memristor.py", "task.py",
           "periphery.py"]
```

And update the module docstring's first line to: `"""Launch one AWS spot instance to run the Stage-5 read-noise-amplification study (readnoise.py)."""` (leave the usage block intact).

- [ ] **Step 4: Update `infra/userdata.sh`**

Change the three references from the coupled-ablation script/output to readnoise (keep everything else — watchdog, streamer, scipy, `nproc --all`). The `cleanup()` and streamer `aws s3 cp` lines and the run line:

```bash
cleanup() {
  aws s3 cp /opt/ccab/readnoise_parity3.json s3://$BUCKET/$PREFIX/out/readnoise_parity3.json || true
  aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
```

```bash
( while true; do
    sleep 30
    aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log >/dev/null 2>&1 || true
    [ -f /opt/ccab/readnoise_parity3.json ] && \
      aws s3 cp /opt/ccab/readnoise_parity3.json s3://$BUCKET/$PREFIX/out/readnoise_parity3.json >/dev/null 2>&1 || true
  done ) &
```

```bash
# NOTE: `nproc --all` (installed CPUs), NOT bare `nproc`: GNU nproc honors OMP_NUM_THREADS, which we
# set to 1 above for BLAS, so bare `nproc` would return 1 and run the sweep serially (past the watchdog).
python3 readnoise.py --nproc $(nproc --all) --out readnoise_parity3.json
aws s3 cp /opt/ccab/readnoise_parity3.json s3://$BUCKET/$PREFIX/out/readnoise_parity3.json
```

- [ ] **Step 5: Run the infra tests + dry-run to verify pass**

Run: `python -m pytest tests/test_infra.py -q`
Expected: PASS (all infra tests).

Run: `python infra/launch_study.py --dry-run`
Expected: prints `[DRY RUN] would launch c6i.8xlarge (SPOT) for memristive-crossbar-readnoise-amplification` and makes no AWS call.

- [ ] **Step 6: Commit**

```bash
git add infra/launch_study.py infra/userdata.sh tests/test_infra.py
git commit -m "Point EC2 infra at readnoise.py (Stage-5)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Post-implementation (driver-run, done by the orchestrator, not a task subagent)

After all 7 tasks pass and the full suite is green (`python -m pytest`), the orchestrator:

1. Runs `python readnoise.py --quick` locally as an end-to-end smoke.
2. `python infra/launch_study.py --upload` (manual-approval gate; the data-exfiltration classifier blocks bulk private-code upload — the user approves).
3. `python infra/launch_study.py` (spot; fall back to `--on-demand` on capacity errors), watches S3, retrieves `readnoise_parity3.json`.
4. Commits the artifact.
5. Writes `docs/superpowers/findings/2026-06-21-stage5-readnoise-amplification-findings.md` (Observed/Interpretation split; report the cliff ratio, the β-scaling, sign-vs-magnitude; state the verdict per §6 of the spec — recorded, not asserted).
6. Updates `CLAUDE.md` Status with the Stage-5 paragraph.
7. Verifies all instances terminated.

These are run steps, not TDD tasks, so they live here rather than as plan tasks.

---

## Self-Review

**Spec coverage:**
- §2 `train_sigma` default-off + eval-held-fixed → Tasks 2/4 (`noisy_read`, `train_*_noisy` use `cfg` for eval) + reproduction anchors. ✅
- §2 two-read asymmetry (coupled 2, Manhattan 1) → Task 3 (`coupled_step_noisy` draws twice) vs Task 2 (`manhattan_step_noisy` draws once). ✅
- §3 Effect A (sign-SNR, σ×β) → Task 5 grid + Task 6 `beta_scaling_table`. ✅
- §3 Effect B (mean-normalized cap-3 magnitude) → Task 1 (`scale`) + Task 3 (`_mag_scale`) + Task 6 `mode_table`. ✅
- §4.5 `apply_pulse(scale=1.0)` write-noise-not-scaled → Task 1. ✅
- §4.9 three tables → Task 6. ✅
- §4.10 CLI/`--quick` → Task 6. ✅
- §7 infra reuse (`nproc --all`, MODULES, out key) → Task 7. ✅
- §8 deliverables: code/tests/infra all covered by Tasks 1–7; artifact/findings/CLAUDE.md in Post-implementation. ✅

**Placeholder scan:** No TBD/TODO; every code step shows complete code; every test shows full assertions. ✅

**Type consistency:** `train_sigma` (float), `mode` ∈ {"sign","magnitude"}, row keys `{rule,mode,train_sigma,beta,sep_mean,sep_per_seed,final_mean,frac_pass,audit}` consistent across Tasks 5/6; `_first_foreclosure(key="train_sigma")` matches the row key; `head_to_head`/`grid` keys consistent between `run_readnoise` (Task 5) and the tables (Task 6); audit tags `coupled_learning`/`coupled_learning_mag`/`manhattan_sign` consistent Tasks 2/3 ↔ tests. ✅
