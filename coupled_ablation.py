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
