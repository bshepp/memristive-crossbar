# Coupled-Column Non-Ideality Ablation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a head-to-head per-gate non-ideality ablation of the fully-local coupled-learning rule vs the half-co-located Manhattan rule on parity-3, plus the AWS infra to run it at scale.

**Architecture:** A new `coupled_ablation.py` driver imports Stage-3's rule-agnostic ablation pieces (`apply_axis`, `_GATES`, `_DEFAULT_SWEEPS`, `_DEFAULT_HARD`) and runs both rules over the full 8-axis sweep + leave-one-out table as a flat list of **pure, self-seeded work-units** (one per `(rule, axis, value)`) that take primitives only, so `multiprocessing.Pool` reproduces serial numbers bit-for-bit. `infra/` ports the 05-CRN house AWS pattern to run the both-rules sweep on a c6i.8xlarge spot instance.

**Tech Stack:** Python 3, NumPy, SciPy (pulled at import time via `manhattan → ceilings`), pytest, `multiprocessing`, AWS CLI (EC2 spot + S3).

## Global Constraints

- Python 3 + NumPy + SciPy + pytest only. No build step, no new dependencies.
- Run the suite as `python -m pytest` **from the project root** (NOT bare `pytest`; there is no conftest/pyproject and modules import by root name).
- **Self-containment:** create files only inside `02-memristive-crossbar\`. `ablation.py`, `coupled.py`, `manhattan.py`, and all vendored files (`solver.py`, `jacobian.py`, `task.py`) are **imported, never edited**.
- **House pattern:** small focused module; functions return numbers/arrays; `main()` prints a table and dumps JSON; sibling `tests/test_X.py`.
- **Outcomes recorded, not asserted.** Tests assert mechanics + a low-bar smoke only. No PASS/FORECLOSE verdict is ever asserted.
- **§2.3 caveat (carry into code comments + findings):** `sigma_read` is **evaluation-only** — it enters `evaluate_separation`, not the relaxations — so on that axis the head-to-head compares learned-config robustness, not training-signal corruption. Do not over-read it.
- **AWS shared resources (verbatim, reused by authorization; account <account-id>, region us-east-1):** AMI `resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64`, key `3body-compute2`, security group `sg-01db2d9932427a00a`, IAM instance profile `3body-profile`, bucket `3body-compute-290318`, **our prefix `memristive-crossbar`**, instance type `c6i.8xlarge`.
- **Commit trailer on every commit:** `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## File Structure

| file | responsibility |
|---|---|
| `coupled_ablation.py` (new) | both-rules ablation: `_coupled_sweep`, `_unit_cocontent`, `_unit_result`, `_run_unit`, `run_ablation`, `_first_foreclosure`, `cliff_table`, `main` |
| `tests/test_coupled_ablation.py` (new) | mechanics + `--quick` smoke |
| `infra/launch_study.py` (new) | spot launcher (`--upload`/`--dry-run`/`--on-demand`) |
| `infra/userdata.sh` (new) | instance bootstrap: deps → run → stream → self-terminate |
| `tests/test_infra.py` (new) | infra static checks (no AWS calls) |

---

### Task 1: `_coupled_sweep` — the coupled-rule per-config evaluator

**Files:**
- Create: `coupled_ablation.py`
- Test: `tests/test_coupled_ablation.py`

**Interfaces:**
- Consumes: `coupled.train_coupled`, `manhattan.evaluate_separation`, `task.verdict`, `crossbar.{build_full_diff, make_read_nonlinearity, make_cocontent}`, `task.parity3_data`, `memristor.DeviceConfig`.
- Produces: `_coupled_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn, beta=0.1, target=0.3) -> {"sep_mean","sep_per_seed","final_mean","frac_pass","audit"}` — same key set as `manhattan._sweep`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_coupled_ablation.py
import dataclasses
import json

import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent
from memristor import DeviceConfig
from task import parity3_data
import coupled_ablation as ca


def test_coupled_sweep_keys_and_audit():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    r = ca._coupled_sweep(DeviceConfig(), topo, X, y, phi, dphi, 1.5, 5, [0, 1], s_fn)
    assert set(r) == {"sep_mean", "sep_per_seed", "final_mean", "frac_pass", "audit"}
    assert r["audit"]["error_site"] == "on_array_local"
    assert r["audit"]["increment_site"] == "physical_pulse"
    assert len(r["sep_per_seed"]) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_ablation.py::test_coupled_sweep_keys_and_audit -v`
Expected: FAIL — `AttributeError: module 'coupled_ablation' has no attribute '_coupled_sweep'` (or ImportError: no module `coupled_ablation`).

- [ ] **Step 3: Write minimal implementation**

```python
# coupled_ablation.py
"""Stage-4.x coupled-column non-ideality ablation: the fully-local coupled-learning rule vs the
half-co-located Manhattan rule, per-gate, on parity-3 -- does on-array learning bind on a different
non-ideality (or sooner) than the half-co-located baseline? Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-20-stage4-coupled-column-ablation-design.md.

NOTE (spec sec 2.3): sigma_read is EVALUATION-ONLY for both rules (it enters evaluate_separation, not
the free/nudged relaxations), so on that axis the head-to-head compares learned-config robustness, not
training-signal corruption. Do not over-read that axis."""
import argparse
import dataclasses
import json
import multiprocessing as mp

import numpy as np

from ablation import apply_axis, _GATES, _DEFAULT_SWEEPS, _DEFAULT_HARD
from coupled import train_coupled
from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent
from manhattan import _sweep, evaluate_separation
from memristor import DeviceConfig, IDEAL
from task import parity3_data, verdict


def _coupled_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn, beta=0.1, target=0.3):
    """Coupled-rule analogue of manhattan._sweep. Same return keys. Fresh constant-seed RNG so the call
    is a pure function of its inputs (determinism + safe parallelism)."""
    seps, finals, snr_hits = [], [], 0
    rng = np.random.default_rng(12345)
    audit = None
    for s in seeds:
        res = train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs, seed=int(s),
                            target=target, beta=beta, s_fn=s_fn)
        audit = res["audit"]
        finals.append(res["final_separation"])
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            snr_hits += 1
    return {"sep_mean": float(np.mean(seps)), "sep_per_seed": [float(v) for v in seps],
            "final_mean": float(np.mean(finals)), "frac_pass": snr_hits / len(list(seps)), "audit": audit}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_coupled_ablation.py::test_coupled_sweep_keys_and_audit -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add coupled_ablation.py tests/test_coupled_ablation.py
git commit -m "Add _coupled_sweep coupled-rule per-config evaluator (Stage-4.x ablation)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: `_unit_cocontent` + `_unit_result` — the pure parallel unit

**Files:**
- Modify: `coupled_ablation.py`
- Test: `tests/test_coupled_ablation.py`

**Interfaces:**
- Consumes: `_coupled_sweep` (Task 1), `manhattan._sweep`, `ablation.apply_axis`, `crossbar.{build_full_diff, make_read_nonlinearity, make_cocontent}`, `memristor.DeviceConfig`, `task.parity3_data`.
- Produces:
  - `_unit_cocontent(axis, value, a_base) -> callable` — `make_cocontent(value)` on `axis=="a"`, else `make_cocontent(a_base)`.
  - `_unit_result(rule, axis, value, H, a_base, V_drive, n_epochs, seeds, beta, target, base_cfg_kw) -> {"rule","axis","value", **sweep_result}`. `axis=="_identity"` runs `DeviceConfig(**base_cfg_kw)` as-is (for leave-one-out rows); else `apply_axis` modifies `base_cfg`. `rule` is `"manhattan"` or `"coupled"`.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_coupled_ablation.py
from ablation import apply_axis, _DEFAULT_HARD


def test_unit_cocontent_tracks_a_axis_only():
    s_swept = ca._unit_cocontent("a", 0.2, 0.4)
    s_fixed = ca._unit_cocontent("drift", 0.05, 0.4)
    u = 0.7
    assert s_swept(u) == make_cocontent(0.2)(u)     # 'a' axis -> co-content tracks the swept a
    assert s_fixed(u) == make_cocontent(0.4)(u)     # other axes -> held at a_base
    assert s_swept(u) != make_cocontent(0.4)(u)     # and differs from the a_base co-content


def test_apply_axis_does_not_mutate_base():
    base = DeviceConfig()
    before = dataclasses.asdict(base)
    apply_axis("n_levels", 16, base)
    assert dataclasses.asdict(base) == before        # apply_axis is pure (dataclasses.replace)


def test_unit_result_deterministic():
    kw = dict(rule="coupled", axis="drift", value=0.005, H=4, a_base=0.4, V_drive=1.5,
              n_epochs=3, seeds=[0, 1], beta=0.1, target=0.3, base_cfg_kw={})
    a = ca._unit_result(**kw)
    b = ca._unit_result(**kw)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["rule"] == "coupled" and a["axis"] == "drift" and a["value"] == 0.005


def test_unit_result_identity_runs_base_cfg():
    r = ca._unit_result("manhattan", "_identity", "full device (hard)", H=4, a_base=0.4, V_drive=1.5,
                        n_epochs=3, seeds=[0], beta=0.1, target=0.3,
                        base_cfg_kw=dataclasses.asdict(_DEFAULT_HARD))
    assert r["rule"] == "manhattan" and r["axis"] == "_identity" and r["value"] == "full device (hard)"
    assert set(r) >= {"sep_mean", "final_mean", "frac_pass", "sep_per_seed", "audit"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_coupled_ablation.py -v -k "unit_cocontent or apply_axis_does_not or unit_result"`
Expected: FAIL — `_unit_cocontent` / `_unit_result` not defined.

- [ ] **Step 3: Write minimal implementation**

```python
# append to coupled_ablation.py
def _unit_cocontent(axis, value, a_base):
    """The co-content density for a unit: tracks the swept `a` on the 'a' axis, else fixed at a_base.
    (The coupled rule's local quantity must match the physics' read-nonlinearity.)"""
    return make_cocontent(value if axis == "a" else a_base)


def _unit_result(rule, axis, value, H, a_base, V_drive, n_epochs, seeds, beta, target, base_cfg_kw):
    """ONE ablation unit -- a pure function of PRIMITIVES ONLY (picklable; Windows-spawn-safe). Rebuilds
    topo/task/cfg/phi/s_fn, runs one rule's per-config sweep, returns a tagged row.
    axis=='_identity' runs DeviceConfig(**base_cfg_kw) as-is (leave-one-out rows)."""
    topo = build_full_diff(H)
    X, y = parity3_data()
    base_cfg = DeviceConfig(**base_cfg_kw)
    if axis == "_identity":
        cfg, (phi, dphi) = base_cfg, make_read_nonlinearity(a_base)
    else:
        cfg, phi, dphi = apply_axis(axis, value, base_cfg, a_base=a_base)
    s_fn = _unit_cocontent(axis, value, a_base)
    seeds = list(seeds)
    if rule == "manhattan":
        sw = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds)
    elif rule == "coupled":
        sw = _coupled_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn,
                            beta=beta, target=target)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return {"rule": rule, "axis": axis, "value": value, **sw}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_coupled_ablation.py -v -k "unit_cocontent or apply_axis_does_not or unit_result"`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add coupled_ablation.py tests/test_coupled_ablation.py
git commit -m "Add pure-primitive ablation unit + a-axis co-content tracking (Stage-4.x)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: `run_ablation` — work-list, parallel map, reassembly

**Files:**
- Modify: `coupled_ablation.py`
- Test: `tests/test_coupled_ablation.py`

**Interfaces:**
- Consumes: `_unit_result` (Task 2), `ablation.{_GATES, _DEFAULT_SWEEPS, _DEFAULT_HARD}`, `memristor.IDEAL`, `multiprocessing`.
- Produces:
  - `_run_unit(spec) -> dict` — top-level Pool worker; `spec` is a dict of `_unit_result` kwargs.
  - `run_ablation(H=8, a_base=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3, sweep_specs=None, hard_cfg=None, nproc=1) -> {"H","a_base","n_epochs","n_seeds","beta","sweeps":{rule:{axis:[rows]}},"subtractive":{rule:[rows]},"audit":{rule:audit}}`. Each sweep row: `{"value","sep_mean","final_mean","frac_pass"}`. Each subtractive row: `{"cond","sep_mean","final_mean","frac_pass"}`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_coupled_ablation.py
def test_run_ablation_structure_and_parallel_determinism():
    specs = {"drift": [0.0, 0.05]}
    r1 = ca.run_ablation(H=4, n_epochs=3, seeds=range(2), sweep_specs=specs, nproc=1)
    assert set(r1["sweeps"]) == {"manhattan", "coupled"}
    assert len(r1["sweeps"]["coupled"]["drift"]) == 2
    assert [row["value"] for row in r1["sweeps"]["coupled"]["drift"]] == [0.0, 0.05]  # order preserved
    assert r1["subtractive"]["coupled"][0]["cond"] == "full device (hard)"
    assert len(r1["subtractive"]["manhattan"]) == 1 + 6                  # full + 6 leave-one-out gates
    assert r1["audit"]["coupled"]["error_site"] == "on_array_local"
    assert r1["audit"]["manhattan"]["error_site"] == "off_array_cpu"

    r2 = ca.run_ablation(H=4, n_epochs=3, seeds=range(2), sweep_specs=specs, nproc=2)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)  # parallel == serial
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_ablation.py::test_run_ablation_structure_and_parallel_determinism -v`
Expected: FAIL — `run_ablation` not defined.

- [ ] **Step 3: Write minimal implementation**

```python
# append to coupled_ablation.py
_RULES = ("manhattan", "coupled")


def _run_unit(spec):
    """Top-level Pool worker: unpack a spec dict into _unit_result (picklable boundary)."""
    return _unit_result(**spec)


def run_ablation(H=8, a_base=0.4, V_drive=1.5, n_epochs=300, seeds=range(10), beta=0.1, target=0.3,
                 sweep_specs=None, hard_cfg=None, nproc=1):
    """Both-rules per-gate ablation + leave-one-out table on parity-3. Outcome recorded, not asserted.
    nproc>1 runs the pure units across processes; the result is bit-identical to nproc=1."""
    sweep_specs = _DEFAULT_SWEEPS if sweep_specs is None else sweep_specs
    hard_cfg = _DEFAULT_HARD if hard_cfg is None else hard_cfg
    seeds = list(seeds)
    shared = dict(H=H, a_base=a_base, V_drive=V_drive, n_epochs=n_epochs, seeds=seeds,
                  beta=beta, target=target)

    # leave-one-out configs: hard baseline, then hard minus each non-ideality (gate -> IDEAL)
    sub_specs = [("full device (hard)", dataclasses.asdict(hard_cfg))]
    for gate in _GATES:
        cfgkw = dataclasses.asdict(dataclasses.replace(hard_cfg, **{gate: getattr(IDEAL, gate)}))
        sub_specs.append((f"- {gate}", cfgkw))

    work = []
    for rule in _RULES:
        for axis, vals in sweep_specs.items():
            for v in vals:
                work.append({"rule": rule, "axis": axis, "value": v, "base_cfg_kw": {}, **shared})
        for label, cfgkw in sub_specs:
            work.append({"rule": rule, "axis": "_identity", "value": label, "base_cfg_kw": cfgkw, **shared})

    if nproc and nproc > 1:
        with mp.Pool(nproc) as pool:
            results = pool.map(_run_unit, work)            # Pool.map preserves input order
    else:
        results = [_run_unit(w) for w in work]

    sweeps = {rule: {axis: [] for axis in sweep_specs} for rule in _RULES}
    subtractive = {rule: [] for rule in _RULES}
    audit = {}
    for r in results:
        rule, axis = r["rule"], r["axis"]
        audit[rule] = r["audit"]
        if axis == "_identity":
            subtractive[rule].append({"cond": r["value"], "sep_mean": r["sep_mean"],
                                      "final_mean": r["final_mean"], "frac_pass": r["frac_pass"]})
        else:
            sweeps[rule][axis].append({"value": r["value"], "sep_mean": r["sep_mean"],
                                       "final_mean": r["final_mean"], "frac_pass": r["frac_pass"]})
    return {"H": H, "a_base": a_base, "n_epochs": n_epochs, "n_seeds": len(seeds), "beta": beta,
            "sweeps": sweeps, "subtractive": subtractive, "audit": audit}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_coupled_ablation.py::test_run_ablation_structure_and_parallel_determinism -v`
Expected: PASS. (The `nproc=2` leg spawns 2 worker processes; allow a few seconds.)

- [ ] **Step 5: Commit**

```bash
git add coupled_ablation.py tests/test_coupled_ablation.py
git commit -m "Add run_ablation: pure-unit work-list, parallel map, reassembly (Stage-4.x)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: `cliff_table` — per-axis foreclosure comparison

**Files:**
- Modify: `coupled_ablation.py`
- Test: `tests/test_coupled_ablation.py`

**Interfaces:**
- Consumes: a `run_ablation` result dict (Task 3).
- Produces:
  - `_first_foreclosure(rows, thresh=0.5) -> value|None` — first `row["value"]` where `frac_pass < thresh`.
  - `cliff_table(result) -> [{"axis","manhattan_cliff","coupled_cliff","same"}]`; `same` is `True` when both cliffs are equal (including both `None` = neither forecloses).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_coupled_ablation.py
def test_cliff_table_finds_foreclosure_and_same_flag():
    result = {"sweeps": {
        "manhattan": {"n_levels": [{"value": 0, "frac_pass": 1.0},
                                   {"value": 16, "frac_pass": 0.0}],
                      "asym": [{"value": 1.0, "frac_pass": 1.0},
                               {"value": 0.1, "frac_pass": 1.0}]},
        "coupled":   {"n_levels": [{"value": 0, "frac_pass": 1.0},
                                   {"value": 16, "frac_pass": 0.3}],
                      "asym": [{"value": 1.0, "frac_pass": 1.0},
                               {"value": 0.1, "frac_pass": 0.0}]}}}
    ct = {row["axis"]: row for row in ca.cliff_table(result)}
    assert ct["n_levels"]["manhattan_cliff"] == 16
    assert ct["n_levels"]["coupled_cliff"] == 16
    assert ct["n_levels"]["same"] is True            # both foreclose at 16
    assert ct["asym"]["manhattan_cliff"] is None     # manhattan never forecloses on asym here
    assert ct["asym"]["coupled_cliff"] == 0.1        # coupled does
    assert ct["asym"]["same"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_ablation.py::test_cliff_table_finds_foreclosure_and_same_flag -v`
Expected: FAIL — `cliff_table` not defined.

- [ ] **Step 3: Write minimal implementation**

```python
# append to coupled_ablation.py
def _first_foreclosure(rows, thresh=0.5):
    """The first swept value whose frac_pass falls below `thresh` (the foreclosure cliff), or None."""
    return next((r["value"] for r in rows if r["frac_pass"] < thresh), None)


def cliff_table(result):
    """Per-axis foreclosure comparison: Manhattan vs coupled first-foreclosure value, and whether the
    binding (first-foreclosure) point is the same. Pure post-processing; outcome recorded, not asserted."""
    out = []
    for axis in result["sweeps"]["manhattan"]:
        m = _first_foreclosure(result["sweeps"]["manhattan"][axis])
        c = _first_foreclosure(result["sweeps"]["coupled"][axis])
        out.append({"axis": axis, "manhattan_cliff": m, "coupled_cliff": c, "same": m == c})
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_coupled_ablation.py::test_cliff_table_finds_foreclosure_and_same_flag -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add coupled_ablation.py tests/test_coupled_ablation.py
git commit -m "Add cliff_table per-axis foreclosure comparison (Stage-4.x)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: `main` + CLI + `--quick` smoke

**Files:**
- Modify: `coupled_ablation.py`
- Test: `tests/test_coupled_ablation.py`

**Interfaces:**
- Consumes: `run_ablation` (Task 3), `cliff_table` (Task 4).
- Produces: `main(argv=None)` — argparse `--nproc` (int, 1), `--out` (str, `coupled_ablation_parity3.json`), `--epochs` (int, 300), `--seeds` (int, 10), `--quick` (flag). Prints the cliff-comparison + subtractive tables; dumps the result JSON to `--out`. Module guarded by `if __name__ == "__main__":`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_coupled_ablation.py
def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "q.json"
    ca.main(["--quick", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data["sweeps"]) == {"manhattan", "coupled"}
    assert data["audit"]["coupled"]["error_site"] == "on_array_local"
    assert data["audit"]["manhattan"]["error_site"] == "off_array_cpu"
    # low bar: structure only -- no PASS/FORECLOSE assertion (outcomes recorded, not asserted)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_ablation.py::test_main_quick_writes_json -v`
Expected: FAIL — `main` not defined.

- [ ] **Step 3: Write minimal implementation**

```python
# append to coupled_ablation.py
# A small, fast subset for --quick: the Stage-3 top binder (quantization) + one benign axis, so a local
# end-to-end smoke runs in seconds before paying for the full EC2 sweep.
_QUICK_SPECS = {"n_levels": [0, 16], "drift": [0.0, 0.05]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Coupled-column non-ideality ablation (Stage-4.x).")
    ap.add_argument("--nproc", type=int, default=1, help="parallel worker processes (units are pure)")
    ap.add_argument("--out", default="coupled_ablation_parity3.json")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke (few axes/seeds/epochs)")
    args = ap.parse_args(argv)

    if args.quick:
        res = run_ablation(H=8, n_epochs=20, seeds=range(2), sweep_specs=_QUICK_SPECS, nproc=args.nproc)
    else:
        res = run_ablation(n_epochs=args.epochs, seeds=range(args.seeds), nproc=args.nproc)

    print("=" * 78)
    print("STAGE 4.x -- coupled-column non-ideality ablation on parity-3 (audit x budget)")
    print("=" * 78)
    print(f"manhattan: {res['audit']['manhattan']['error_site']}    "
          f"coupled: {res['audit']['coupled']['error_site']}    "
          f"n_seeds={res['n_seeds']} n_epochs={res['n_epochs']} beta={res['beta']}")
    print("\n-- per-gate first foreclosure (frac_pass<0.5): Manhattan vs coupled --")
    print(f"  {'axis':<12}{'manhattan':>12}{'coupled':>12}   same binder?")
    for row in cliff_table(res):
        print(f"  {row['axis']:<12}{str(row['manhattan_cliff']):>12}{str(row['coupled_cliff']):>12}"
              f"   {'yes' if row['same'] else 'NO'}")
    print("\n-- leave-one-out (frac_pass | sep_mean): Manhattan vs coupled --")
    man = {r["cond"]: r for r in res["subtractive"]["manhattan"]}
    cou = {r["cond"]: r for r in res["subtractive"]["coupled"]}
    for cond in man:
        m, c = man[cond], cou[cond]
        print(f"  {cond:<22}{m['frac_pass']:>5.2f} | {m['sep_mean']:>8.4f}    "
              f"{c['frac_pass']:>5.2f} | {c['sep_mean']:>8.4f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nraw numbers -> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test + full module suite to verify they pass**

Run: `python -m pytest tests/test_coupled_ablation.py -v`
Expected: PASS (all tests in the file).

- [ ] **Step 5: Commit**

```bash
git add coupled_ablation.py tests/test_coupled_ablation.py
git commit -m "Add main/CLI with --quick smoke + cliff/subtractive tables (Stage-4.x)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: AWS infra — `launch_study.py` + `userdata.sh` + `test_infra.py`

**Files:**
- Create: `infra/launch_study.py`, `infra/userdata.sh`, `tests/test_infra.py`

**Interfaces:**
- Consumes: the runtime modules on disk; AWS CLI at run time (never in tests).
- Produces: `launch_study.MODULES` (list[str]) covering the `coupled_ablation` import closure; `launch_study.PREFIX == "memristive-crossbar"`; `launch_study.main()` with `--upload`/`--dry-run`/`--on-demand`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_infra.py
import ast
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_launch():
    spec = importlib.util.spec_from_file_location(
        "launch_study", os.path.join(ROOT, "infra", "launch_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _local_imports(path, root):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                names.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return {n for n in names if os.path.exists(os.path.join(root, n + ".py"))}


def test_prefix_and_modules_exist():
    mod = _load_launch()
    assert mod.PREFIX == "memristive-crossbar"
    assert "coupled_ablation.py" in mod.MODULES
    for m in mod.MODULES:
        assert os.path.exists(os.path.join(ROOT, m)), f"missing runtime module {m}"


def test_modules_cover_import_closure():
    mod = _load_launch()
    have = {m[:-3] for m in mod.MODULES}                 # strip .py
    seen, frontier = set(), {"coupled_ablation"}
    while frontier:
        cur = frontier.pop()
        if cur in seen:
            continue
        seen.add(cur)
        frontier |= _local_imports(os.path.join(ROOT, cur + ".py"), ROOT)
    assert seen <= have, f"MODULES missing import-closure members: {seen - have}"


def test_dry_run_makes_no_aws_call():
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "infra", "launch_study.py"), "--dry-run"],
        capture_output=True, text=True)
    assert res.returncode == 0
    assert "DRY RUN" in res.stdout


def test_userdata_runs_study_and_self_terminates():
    with open(os.path.join(ROOT, "infra", "userdata.sh"), encoding="utf-8") as f:
        ud = f.read()
    assert "pip3 install numpy scipy" in ud            # ceilings (via manhattan) needs scipy
    assert "OMP_NUM_THREADS" in ud
    assert "coupled_ablation.py --nproc" in ud
    assert "coupled_ablation_parity3.json" in ud
    assert "shutdown -h now" in ud                     # self-terminate
    assert "sleep 3600" in ud                          # watchdog
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_infra.py -v`
Expected: FAIL — `infra/launch_study.py` / `infra/userdata.sh` do not exist (FileNotFoundError / import error).

- [ ] **Step 3: Write the infra files**

```python
# infra/launch_study.py
#!/usr/bin/env python3
"""Launch one AWS spot instance to run the coupled-column non-ideality ablation (both rules, full
8-axis sweep + leave-one-out). Ported + adapted from 05-chemical-reaction-network/infra/launch_study.py
(house AWS pattern); reuses the siblings' shared resources (bucket/IAM/SG/key) by user authorization.

Usage:
    python infra/launch_study.py --upload      # sync runtime modules to S3
    python infra/launch_study.py --dry-run     # show planned launch, do nothing
    python infra/launch_study.py               # spot launch (default)
    python infra/launch_study.py --on-demand
"""
import argparse
import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "userdata.sh")

AMI = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
KEY_NAME = "3body-compute2"
SECURITY_GROUP = "sg-01db2d9932427a00a"
IAM_PROFILE = "3body-profile"
INSTANCE_TYPE = "c6i.8xlarge"             # 32 vCPU compute-optimized; CPU-bound numpy/scipy
JOB_NAME = "memristive-crossbar-coupled-column-ablation"
BUCKET = "3body-compute-290318"
PREFIX = "memristive-crossbar"

# Runtime modules the study imports (uploaded flat to s3://BUCKET/PREFIX/code/). This is the full
# import closure of coupled_ablation.py -- verified by tests/test_infra.py::test_modules_cover_import_closure.
MODULES = ["coupled_ablation.py", "coupled.py", "ablation.py", "manhattan.py", "ceilings.py",
           "crossbar.py", "solver.py", "jacobian.py", "memristor.py", "task.py", "periphery.py"]


def upload_code():
    for m in MODULES:
        src = os.path.join(ROOT, m)
        dst = f"s3://{BUCKET}/{PREFIX}/code/{m}"
        print(f"upload {m} -> {dst}")
        subprocess.run(["aws", "s3", "cp", src, dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="sync runtime modules to S3, then exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-demand", action="store_true", help="on-demand instead of spot")
    args = ap.parse_args()

    if args.upload:
        upload_code()
        return

    with open(TEMPLATE, "r", encoding="utf-8") as f:
        userdata = f.read()
    ud_b64 = base64.b64encode(userdata.encode("utf-8")).decode("ascii")

    cmd = [
        "aws", "ec2", "run-instances",
        "--image-id", AMI,
        "--instance-type", INSTANCE_TYPE,
        "--key-name", KEY_NAME,
        "--security-group-ids", SECURITY_GROUP,
        "--iam-instance-profile", f"Name={IAM_PROFILE}",
        "--user-data", ud_b64,
        "--tag-specifications",
        f"ResourceType=instance,Tags=[{{Key=Name,Value={JOB_NAME}}}]",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if not args.on_demand:
        cmd.extend(["--instance-market-options", json.dumps({
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate"},
        })])

    if args.dry_run:
        market = "on-demand" if args.on_demand else "SPOT"
        print(f"[DRY RUN] would launch {INSTANCE_TYPE} ({market}) for {JOB_NAME}")
        print(f"  userdata = {len(userdata)} bytes; results -> s3://{BUCKET}/{PREFIX}/out/")
        return

    market = "on-demand" if args.on_demand else "SPOT"
    print(f"Launching {INSTANCE_TYPE} ({market}) for {JOB_NAME}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: {res.stderr.strip()}")
        raise SystemExit(1)
    iid = res.stdout.strip()
    print(f"Instance: {iid}")
    print(f"Watch:  aws ec2 describe-instances --instance-ids {iid} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text")
    print(f"Result: aws s3 ls s3://{BUCKET}/{PREFIX}/out/")


if __name__ == "__main__":
    main()
```

```bash
# infra/userdata.sh
#!/bin/bash
# Ported + adapted from 05-chemical-reaction-network/infra/userdata.sh (house AWS pattern).
# This study needs scipy (manhattan -> ceilings imports scipy at import time) + numpy; runs
# coupled_ablation.py across all cores.
set -x
exec > /var/log/cc-ablation.log 2>&1

# Hard watchdog: terminate within 1 h no matter what (the sweep finishes in minutes on 32 cores).
( sleep 3600; shutdown -h now ) &

# One numpy/BLAS thread per pool worker -- avoid oversubscription.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUCKET=3body-compute-290318
PREFIX=memristive-crossbar

# Upload results (if any) AND the log on ANY exit, then terminate -- a partial JSON survives interruption.
cleanup() {
  aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json || true
  aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
trap cleanup EXIT

# Live observability: stream the log (+ partial JSON) to S3 every 30 s.
( while true; do
    sleep 30
    aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log >/dev/null 2>&1 || true
    [ -f /opt/ccab/coupled_ablation_parity3.json ] && \
      aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json >/dev/null 2>&1 || true
  done ) &

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/ccab && cd /opt/ccab
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

python3 coupled_ablation.py --nproc $(nproc) --out coupled_ablation_parity3.json
aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json
# trap(EXIT) + 30s streamer upload the log/results; instance self-terminates.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_infra.py -v`
Expected: PASS (4 tests). The closure test confirms `MODULES` covers every local module `coupled_ablation` transitively imports.

- [ ] **Step 5: Commit**

```bash
git add infra/launch_study.py infra/userdata.sh tests/test_infra.py
git commit -m "Add EC2 spot infra for the coupled-column ablation (Stage-4.x)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Final verification (after all tasks)

- [ ] Run the whole suite from the project root: `python -m pytest -q`. Expected: all prior tests still pass + the new `test_coupled_ablation.py` and `test_infra.py`.
- [ ] Local end-to-end smoke: `python coupled_ablation.py --quick`. Expected: prints the cliff + leave-one-out tables, writes `coupled_ablation_parity3.json` (a smoke artifact — do NOT commit the quick JSON; the committed artifact comes from the EC2 run).
- [ ] `python infra/launch_study.py --dry-run`. Expected: `[DRY RUN] would launch c6i.8xlarge (SPOT) ...`.

## Production run (separate, post-implementation — gated on user go-ahead)

1. `python infra/launch_study.py --upload`
2. `python infra/launch_study.py` (spot)
3. Watch: `aws s3 cp s3://3body-compute-290318/memristive-crossbar/out/run.log -` periodically.
4. Retrieve: `aws s3 cp s3://3body-compute-290318/memristive-crossbar/out/coupled_ablation_parity3.json .`
5. Commit the artifact, then write the findings doc (`docs/superpowers/findings/2026-06-20-stage4x-coupled-column-ablation-findings.md`): Observed / Interpretation strictly separate, restate the §2.3 `sigma_read` caveat, every result carries its audit record, the binding-non-ideality comparison is recorded, not asserted.

## Self-Review (completed by author)

- **Spec coverage:** §3.1 functions → Tasks 1–5; §3.2 `_identity` subtractive → Task 2/3 (`test_unit_result_identity_runs_base_cfg`, `subtractive` reassembly); §3.4 determinism/parallelism → Task 3 (`nproc=2==nproc=1`); §4 infra → Task 6; §5 test plan → all 6 tasks' tests; §2.3 caveat → module docstring + Global Constraints + findings step. No gaps.
- **Placeholder scan:** every code step contains complete runnable code; no TBD/TODO/"add error handling".
- **Type consistency:** `_coupled_sweep` returns the same 5 keys as `manhattan._sweep` (verified against source); `_unit_result` keys (`rule/axis/value/**sweep`) consumed consistently by `run_ablation`; `cliff_table` row keys (`axis/manhattan_cliff/coupled_cliff/same`) match the Task-4 test and Task-5 printer; `MODULES` matches the import closure confirmed empirically (`manhattan → ceilings → scipy`).
