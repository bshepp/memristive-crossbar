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

_DEFAULT_A_VALUES = [0.4, 0.2, 0.1, 0.05, 0.0]

_DEFAULT_SWEEPS = {
    "nonlin": [0.0, 1.0, 2.0, 4.0, 8.0],
    "asym": [1.0, 0.7, 0.5, 0.3, 0.1],
    "n_levels": [0, 64, 32, 16, 8, 4],
    "sigma_write": [0.0, 0.02, 0.05, 0.1, 0.2, 0.4],
    "sigma_read": [0.0, 0.01, 0.02, 0.05, 0.1, 0.2],
    "drift": [0.0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "onoff": [100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.1],
    "a": _DEFAULT_A_VALUES,
}
# Near-cliff combined baseline, retuned from the Task-9 sweep diagnostics: the default device PASSES and
# any all-harsh combination overshoots to full foreclosure (non-idealities compound), so the leave-one-out
# is most informative just past the cliff. The DEFAULT device is the realistic "full device" (Verdict #1);
# this HARD baseline stacks moderate non-idealities so removing the binding one moves sep_mean the most.
_DEFAULT_HARD = DeviceConfig(nonlin=3.0, asym=0.4, n_levels=16, sigma_write=0.05, sigma_read=0.025, drift=0.002)
_IONIC_PATH = r"F:\science-projects\self-assembly\device_ablation.json"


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
    seeds = list(seeds)
    def row(label, cfg):
        r = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds)
        return {"cond": label, "sep_mean": r["sep_mean"], "final_mean": r["final_mean"],
                "frac_pass": r["frac_pass"], "n": len(seeds)}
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


def run_ablation(H=8, a=0.4, V_drive=1.5, n_epochs=400, seeds=range(10), hard_cfg=None,
                 sweep_specs=None, a_values=None, ceiling_seeds=range(4), ionic_path=_IONIC_PATH):
    """Stage-3 Verdict #2 harness. Outcome recorded, not asserted."""
    from ceilings import jacobian_ceiling                       # local import: heavy SciPy path
    cfg = DeviceConfig()
    hard_cfg = _DEFAULT_HARD if hard_cfg is None else hard_cfg
    sweep_specs = _DEFAULT_SWEEPS if sweep_specs is None else sweep_specs
    a_values = _DEFAULT_A_VALUES if a_values is None else a_values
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
    # n_epochs=300: the in-situ separation plateaus well before 300 (Verdict #1 curve), and the full
    # 46-point multi-axis sweep at 10 seeds stays tractable. 10 seeds matches Verdict #1's reliability res.
    res = run_ablation(n_epochs=300)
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
