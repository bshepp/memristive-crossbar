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


def test_drift_off_leaves_conductance_unchanged():
    # Gate-off contract: drift=0 => apply_drift is the identity (ablation 'no drift' must be inert).
    cfg = _cfg(drift=0.0)
    g = np.array([0.3, 5.0, 9.7])
    assert np.array_equal(mem.apply_drift(g, cfg), g)


def test_write_noise_off_makes_pulse_deterministic():
    # Gate-off contract: sigma_write=0 => apply_pulse is deterministic regardless of the rng stream.
    cfg = _cfg(sigma_write=0.0)
    g = np.array([2.0, 6.0])
    a = mem.apply_pulse(g, +1, cfg, np.random.default_rng(1))
    b = mem.apply_pulse(g, +1, cfg, np.random.default_rng(999))
    assert np.array_equal(a, b)


def test_read_noise_off_is_identity():
    # Gate-off contract: sigma_read=0 => read_conductance returns the conductance unchanged.
    cfg = _cfg(sigma_read=0.0)
    g = np.array([0.5, 8.0])
    assert np.array_equal(mem.read_conductance(g, cfg, np.random.default_rng(0)), g)


def test_vteam_pulse_train_monotone_and_bounded():
    g = mem.vteam_pulse_train(n_pot=20, n_dep=20, V_write=1.2)
    assert len(g) == 40
    pot, dep = g[:20], g[19:40]                  # share the turning point
    assert np.all(np.diff(pot) >= -1e-9)         # potentiation non-decreasing
    assert np.all(np.diff(dep) <= 1e-9)          # depression non-increasing
    assert g.min() >= 0.0                         # physical conductance stays non-negative


def test_scale_default_reproduces_current_pulse():
    # Default scale=1.0 must be bit-identical to an explicit scale=1.0 (and to no-scale behavior).
    cfg = _cfg(sigma_write=0.0)               # deterministic so rng streams can't differ
    g = np.array([2.0, 6.0, 9.0])
    a = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0))
    b = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=1.0)
    assert np.array_equal(a, b)


def test_scale_multiplies_deterministic_step():
    # IDEAL (linear, sigma_write=0): step is exactly dG0*span; scale must multiply it linearly.
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])
    step1 = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=1.0) - g
    step2 = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=2.0) - g
    assert np.allclose(step1, cfg.dG0 * span)
    assert np.allclose(step2, 2.0 * cfg.dG0 * span)


def test_scale_accepts_per_element_array():
    cfg = mem.IDEAL
    span = cfg.g_max - cfg.g_min
    g = np.array([2.0, 6.0])
    scale = np.array([0.5, 3.0])
    step = mem.apply_pulse(g, +1, cfg, np.random.default_rng(0), scale=scale) - g
    assert np.allclose(step, scale * cfg.dG0 * span)
