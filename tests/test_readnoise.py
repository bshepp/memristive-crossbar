import numpy as np
import json

from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent
from memristor import DeviceConfig
from task import parity3_data
from manhattan import manhattan_step
from coupled import coupled_step
import readnoise as rn
from manhattan import train as train_manhattan_clean
from coupled import train_coupled as train_coupled_clean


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
    assert a["final_separation"] == b["final_separation"]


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
    r1 = rn._unit_result(**kw)
    r2 = rn._unit_result(**kw)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1["rule"] == "coupled" and r1["mode"] == "magnitude" and r1["train_sigma"] == 0.05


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


def test_cliff_table_ratio_handles_zero_and_none_cliffs():
    # coupled forecloses at train_sigma=0.0 (clean training), manhattan at 0.05 -> ratio is a real 0.0,
    # NOT None (0.0-cliff is a real foreclosure, opposite of "never forecloses").
    res_zero = {"head_to_head": {
        "manhattan_sign": [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 0.0}],
        "coupled_sign": [{"train_sigma": 0.0, "frac_pass": 0.0}, {"train_sigma": 0.05, "frac_pass": 0.0}],
        "coupled_magnitude": [{"train_sigma": 0.0, "frac_pass": 0.0}]}}
    ct = rn.cliff_table(res_zero)
    assert ct["coupled_sign_cliff"] == 0.0
    assert ct["coupled_over_manhattan"] == 0.0          # real foreclosure-at-0, not None
    # manhattan never forecloses -> ratio is None (no meaningful comparison)
    res_none = {"head_to_head": {
        "manhattan_sign": [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 1.0}],
        "coupled_sign": [{"train_sigma": 0.0, "frac_pass": 1.0}, {"train_sigma": 0.05, "frac_pass": 0.0}],
        "coupled_magnitude": [{"train_sigma": 0.0, "frac_pass": 1.0}]}}
    ct2 = rn.cliff_table(res_none)
    assert ct2["manhattan_sign_cliff"] is None
    assert ct2["coupled_over_manhattan"] is None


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


def test_main_custom_sigmas_betas_flags(tmp_path):
    # --sigmas/--betas override the default grid (reproducible custom sweeps, e.g. the finer-sigma follow-up).
    out = tmp_path / "f.json"
    rn.main(["--sigmas", "0,0.001,0.01", "--betas", "0.1,1.0", "--epochs", "3", "--seeds", "2",
             "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["sigmas"] == [0.0, 0.001, 0.01]                 # parsed + threaded to run_readnoise
    assert data["betas"] == [0.1, 1.0]
    assert [r["train_sigma"] for r in data["head_to_head"]["manhattan_sign"]] == [0.0, 0.001, 0.01]
