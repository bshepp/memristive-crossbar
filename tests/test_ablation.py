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


def test_run_ablation_tiny_shape():
    res = ablation.run_ablation(H=4, n_epochs=15, seeds=range(2),
                                sweep_specs={"sigma_write": [0.0, 0.3]},
                                a_values=[0.4, 0.0], ceiling_seeds=range(1),
                                ionic_path="F:/nope/device_ablation.json")
    assert set(("sweeps", "subtractive", "phi_vs_neuron", "ceiling", "ionic", "audit")) <= set(res)
    assert res["audit"]["error_site"] == "off_array_cpu"
    assert "sigma_write" in res["sweeps"]
    assert res["ionic"] is None                                   # missing file tolerated
