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
