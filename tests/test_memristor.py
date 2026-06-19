import numpy as np
import memristor as mem


def _cfg(**kw):
    return mem.DeviceConfig(**kw)


def test_potentiation_raises_depression_lowers():
    rng = np.random.default_rng(0)
    cfg = mem.IDEAL
    g = np.array([1.0, 5.0])
    assert np.all(mem.apply_pulse(g, +1, cfg, rng) > g)
    assert np.all(mem.apply_pulse(g, -1, cfg, rng) < g)


def test_bounds_enforce_on_off_ratio():
    rng = np.random.default_rng(0)
    cfg = _cfg(sigma_write=0.0)
    g = np.full(50, cfg.g_max)
    for _ in range(100):
        g = mem.apply_pulse(g, +1, cfg, rng)
    assert np.all(g <= cfg.g_max + 1e-9) and np.all(g >= cfg.g_min - 1e-9)


def test_quantization_yields_discrete_levels():
    rng = np.random.default_rng(0)
    cfg = _cfg(n_levels=4, sigma_write=0.0)
    levels = np.linspace(cfg.g_min, cfg.g_max, 4)
    g = mem.apply_pulse(np.array([3.3, 7.1]), +1, cfg, rng)
    assert np.all(np.min(np.abs(g[:, None] - levels[None, :]), axis=1) < 1e-9)


def test_asymmetry_makes_depression_smaller_in_magnitude():
    rng = np.random.default_rng(0)
    cfg = _cfg(nonlin=0.0, asym=0.5, sigma_write=0.0)
    g = np.array([5.0])
    up = mem.apply_pulse(g, +1, cfg, rng) - g
    down = g - mem.apply_pulse(g, -1, cfg, rng)
    assert down < up                            # asym<1 => depression step smaller

def test_all_gates_off_is_linear_symmetric():
    rng = np.random.default_rng(0)
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])                     # two different states
    up = mem.apply_pulse(g, +1, cfg, rng) - g
    assert np.allclose(up, up[0])                # same step regardless of state (linear)
    down = g - mem.apply_pulse(g, -1, cfg, rng)
    assert np.allclose(up, down)                 # symmetric
    assert np.allclose(up, cfg.dG0 * span)       # step = dG0 in normalized G


def test_drift_decays_toward_rest():
    cfg = _cfg(drift=0.1)
    rest = 0.5 * (cfg.g_min + cfg.g_max)
    assert mem.apply_drift(np.array([cfg.g_max]), cfg)[0] < cfg.g_max
    assert mem.apply_drift(np.array([cfg.g_max]), cfg)[0] > rest


def test_read_noise_has_expected_scale():
    rng = np.random.default_rng(0)
    cfg = _cfg(sigma_read=0.02)
    g = np.full(20000, 5.0)
    r = mem.read_conductance(g, cfg, rng)
    assert abs(np.std(r) - 0.02 * (cfg.g_max - cfg.g_min)) < 0.01
