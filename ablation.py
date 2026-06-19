"""Stage-3 non-ideality ablation harness (Verdict #2). Per-gate severity sweeps locate each foreclosure
cliff; a calibrated-hard leave-one-out table names the binding non-ideality; a monolithic-vs-tiled sweep
over the read-nonlinearity strength `a` answers whether the device's own nonlinearity suffices; a read-only
comparison to the ionic device_ablation.json closes the head-to-head. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-19-stage3-ablation-design.md."""
import dataclasses
import json

from crossbar import build_full_diff, build_tiled_periphery, tiled_forward, make_read_nonlinearity
from manhattan import _sweep
from memristor import DeviceConfig, IDEAL
from periphery import tiled_gradient
from task import parity3_data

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
