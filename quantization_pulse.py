"""Stage 3.x co-design sweep: does a flatter update-nonlinearity (nu -> 0) push the conductance-RESOLUTION
wall coarser? Stage 3.x (2026-06-19) found the 64-level foreclosure was a fixed-PULSE/grid mismatch
(snap-back freezing) recoverable by a larger pulse, but >=16 levels looked like a hard resolution wall at
the default update-nonlinearity nu=2. The per-pulse mid-range step is dG0*(0.5)^nu, so nu->0 gives a larger
effective step (clears coarser grids) -- this sweep tests whether that pushes the coarsest LEARNABLE
n_levels below 16, jointly co-designing (n_levels, nu, dG0).

Manhattan rule only: this is a device/pulse question (half co-located, error_site=off_array_cpu); Stage 4.x
established the non-ideality budget is rule-independent, so the result transfers to the coupled rule.
Default device otherwise (a=0.4, H=8). Outcomes recorded, not asserted.
See docs/superpowers/findings/2026-06-19-stage3x-quantization-pulse-findings.md."""
import argparse
import json
import multiprocessing as mp

import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity
from manhattan import _sweep
from memristor import DeviceConfig
from task import parity3_data


DEFAULT_LEVELS = [8, 16, 32, 64, 128]      # conductance quantization levels (resolution axis)
DEFAULT_NU = [0.0, 0.5, 1.0, 2.0]          # update-nonlinearity exponent (flat -> default pulse profile)
DEFAULT_DG0 = [0.05, 0.1, 0.2]             # per-pulse step in normalized G (co-designed: best per device)


def _unit_result(n_levels, nu, dG0, H, a, V_drive, n_epochs, seeds):
    """ONE co-design cell -- a pure function of PRIMITIVES ONLY (picklable; Windows-spawn-safe). Rebuilds
    topo/task/phi and a DeviceConfig with the swept (n_levels, nu=nonlin, dG0); default device otherwise."""
    topo = build_full_diff(H)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(a)
    cfg = DeviceConfig(n_levels=n_levels, nonlin=nu, dG0=dG0)
    sw = _sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, list(seeds))
    return {"n_levels": n_levels, "nu": nu, "dG0": dG0, "sep_mean": sw["sep_mean"],
            "final_mean": sw["final_mean"], "frac_pass": sw["frac_pass"], "audit": sw["audit"]}


def _run_unit(spec):
    """Top-level Pool worker: unpack a spec dict into _unit_result (picklable boundary)."""
    return _unit_result(**spec)


def run_quant_pulse(levels=None, nus=None, dg0s=None, H=8, a=0.4, V_drive=1.5, n_epochs=300,
                    seeds=range(10), nproc=1):
    """Sweep the co-design grid (n_levels x nu x dG0) on the Manhattan rule. Outcome recorded, not asserted.
    nproc>1 runs the pure cells across processes; the result is bit-identical to nproc=1."""
    levels = DEFAULT_LEVELS if levels is None else list(levels)
    nus = DEFAULT_NU if nus is None else list(nus)
    dg0s = DEFAULT_DG0 if dg0s is None else list(dg0s)
    seeds = list(seeds)
    shared = dict(H=H, a=a, V_drive=V_drive, n_epochs=n_epochs, seeds=seeds)
    work = [{"n_levels": L, "nu": nu, "dG0": d, **shared}
            for nu in nus for L in levels for d in dg0s]

    if nproc and nproc > 1:
        with mp.Pool(nproc) as pool:
            results = pool.map(_run_unit, work)            # Pool.map preserves input order
    else:
        results = [_run_unit(w) for w in work]

    return {"H": H, "a": a, "n_epochs": n_epochs, "n_seeds": len(seeds),
            "levels": levels, "nus": nus, "dg0s": dg0s, "rows": results,
            "audit": results[0]["audit"] if results else None}


def codesign_table(result):
    """For each (nu, n_levels): the best frac_pass over the dG0 set and the dG0 achieving it (the
    co-designed pulse). Ties on frac_pass broken by sep_mean. Pure post-processing; recorded, not asserted."""
    out = {}
    for nu in result["nus"]:
        out[nu] = {}
        for L in result["levels"]:
            cells = [r for r in result["rows"] if r["nu"] == nu and r["n_levels"] == L]
            best = max(cells, key=lambda r: (r["frac_pass"], r["sep_mean"]))
            out[nu][L] = {"best_frac": best["frac_pass"], "best_dG0": best["dG0"],
                          "best_sep": best["sep_mean"]}
    return out


def wall_table(result, thresh=0.5):
    """For each nu: the COARSEST n_levels (fewest levels) that still passes (best co-designed frac >= thresh).
    A smaller number at smaller nu means the flatter pulse pushed the resolution wall coarser (better)."""
    cd = codesign_table(result)
    out = []
    for nu in result["nus"]:
        passing = [L for L in sorted(result["levels"]) if cd[nu][L]["best_frac"] >= thresh]
        out.append({"nu": nu, "coarsest_passing_levels": (min(passing) if passing else None)})
    return out


_QUICK = {"levels": [16, 64], "nus": [0.0, 2.0], "dg0s": [0.05, 0.1]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 3.x nu->0 quantization-pulse co-design sweep.")
    ap.add_argument("--nproc", type=int, default=1, help="parallel worker processes (cells are pure)")
    ap.add_argument("--out", default="quantization_pulse_parity3.json")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke (few cells/seeds/epochs)")
    args = ap.parse_args(argv)

    if args.quick:
        res = run_quant_pulse(levels=_QUICK["levels"], nus=_QUICK["nus"], dg0s=_QUICK["dg0s"],
                              H=8, n_epochs=20, seeds=range(2), nproc=args.nproc)
    else:
        res = run_quant_pulse(n_epochs=args.epochs, seeds=range(args.seeds), nproc=args.nproc)

    cd = codesign_table(res)
    print("=" * 80)
    print("STAGE 3.x -- nu->0 quantization-pulse co-design on parity-3 (Manhattan; audit x budget)")
    print("=" * 80)
    print(f"audit: {res['audit']['error_site']}   n_seeds={res['n_seeds']} n_epochs={res['n_epochs']}  "
          f"co-designed pulse = best frac_pass over dG0 in {res['dg0s']}")
    print("\n-- best co-designed frac_pass (rows=nu, cols=n_levels) --")
    print("  nu \\ levels   " + "".join(f"{L:>8}" for L in res["levels"]))
    for nu in res["nus"]:
        print(f"  nu={nu:<10}" + "".join(f"{cd[nu][L]['best_frac']:>8.2f}" for L in res["levels"]))
    print("\n-- coarsest LEARNABLE n_levels vs nu (the resolution wall; smaller = flatter pulse helps) --")
    for row in wall_table(res):
        print(f"  nu={row['nu']:<6} coarsest passing n_levels = {row['coarsest_passing_levels']}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nraw numbers -> {args.out}")


if __name__ == "__main__":
    main()
