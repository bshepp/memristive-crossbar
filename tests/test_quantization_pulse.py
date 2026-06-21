import json

import quantization_pulse as qp


def test_unit_result_keys_audit_and_deterministic():
    kw = dict(n_levels=64, nu=0.0, dG0=0.1, H=4, a=0.4, V_drive=1.5, n_epochs=3, seeds=[0, 1])
    a = qp._unit_result(**kw)
    b = qp._unit_result(**kw)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)        # pure function
    assert set(a) >= {"n_levels", "nu", "dG0", "sep_mean", "final_mean", "frac_pass", "audit"}
    assert a["n_levels"] == 64 and a["nu"] == 0.0 and a["dG0"] == 0.1
    assert a["audit"]["error_site"] == "off_array_cpu"                            # Manhattan / half co-located


def test_run_structure_and_parallel_determinism():
    r1 = qp.run_quant_pulse(levels=[16, 64], nus=[0.0, 2.0], dg0s=[0.05, 0.1],
                            H=4, n_epochs=3, seeds=range(2), nproc=1)
    assert set(r1) >= {"levels", "nus", "dg0s", "rows", "audit"}
    assert len(r1["rows"]) == 2 * 2 * 2                                           # |levels|*|nus|*|dg0s|
    assert {(row["nu"], row["n_levels"], row["dG0"]) for row in r1["rows"]} == \
        {(nu, L, d) for nu in [0.0, 2.0] for L in [16, 64] for d in [0.05, 0.1]}
    r2 = qp.run_quant_pulse(levels=[16, 64], nus=[0.0, 2.0], dg0s=[0.05, 0.1],
                            H=4, n_epochs=3, seeds=range(2), nproc=2)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)       # parallel == serial


def test_codesign_table_picks_best_dG0_over_pulse_set():
    # Synthetic: at nu=0, L=16, dG0=0.2 passes (frac 1.0) while dG0=0.05 forecloses -> co-design picks 0.2.
    result = {"nus": [0.0], "levels": [16], "rows": [
        {"nu": 0.0, "n_levels": 16, "dG0": 0.05, "frac_pass": 0.0, "sep_mean": -0.02},
        {"nu": 0.0, "n_levels": 16, "dG0": 0.2, "frac_pass": 1.0, "sep_mean": 0.06}]}
    cd = qp.codesign_table(result)
    assert cd[0.0][16]["best_frac"] == 1.0
    assert cd[0.0][16]["best_dG0"] == 0.2


def test_wall_table_finds_coarsest_passing():
    # nu=0 learns down to 16 levels; nu=2 only down to 64 -> the flatter pulse pushes the wall coarser.
    result = {"nus": [0.0, 2.0], "levels": [16, 64, 128], "rows": [
        {"nu": 0.0, "n_levels": 16, "dG0": 0.2, "frac_pass": 1.0, "sep_mean": 0.05},
        {"nu": 0.0, "n_levels": 64, "dG0": 0.1, "frac_pass": 1.0, "sep_mean": 0.08},
        {"nu": 0.0, "n_levels": 128, "dG0": 0.05, "frac_pass": 1.0, "sep_mean": 0.09},
        {"nu": 2.0, "n_levels": 16, "dG0": 0.2, "frac_pass": 0.0, "sep_mean": -0.03},
        {"nu": 2.0, "n_levels": 64, "dG0": 0.1, "frac_pass": 1.0, "sep_mean": 0.07},
        {"nu": 2.0, "n_levels": 128, "dG0": 0.05, "frac_pass": 1.0, "sep_mean": 0.08}]}
    wt = {row["nu"]: row["coarsest_passing_levels"] for row in qp.wall_table(result)}
    assert wt[0.0] == 16        # flatter pulse learns the coarser grid
    assert wt[2.0] == 64        # default pulse needs a finer grid


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "q.json"
    qp.main(["--quick", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data) >= {"levels", "nus", "dg0s", "rows", "audit"}
    assert data["audit"]["error_site"] == "off_array_cpu"
    # low bar: structure only -- no PASS/FORECLOSE assertion (outcomes recorded, not asserted)
