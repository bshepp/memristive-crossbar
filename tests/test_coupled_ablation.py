import dataclasses
import json

import numpy as np

from ablation import apply_axis, _DEFAULT_HARD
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


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "q.json"
    ca.main(["--quick", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data["sweeps"]) == {"manhattan", "coupled"}
    assert data["audit"]["coupled"]["error_site"] == "on_array_local"
    assert data["audit"]["manhattan"]["error_site"] == "off_array_cpu"
    # low bar: structure only -- no PASS/FORECLOSE assertion (outcomes recorded, not asserted)
