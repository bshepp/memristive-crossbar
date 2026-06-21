import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity
from memristor import DeviceConfig
from task import parity3_data
from manhattan import manhattan_step
import readnoise as rn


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
