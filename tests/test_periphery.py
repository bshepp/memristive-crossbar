import numpy as np
import crossbar as cb
import task
import periphery as periph
import manhattan as mh
import memristor as mem


def test_build_tiled_periphery_param_count():
    topo = cb.build_tiled_periphery(4)          # n_in=3
    assert topo.H == 4 and topo.n_in == 3
    assert topo.n_params == 8 * 4               # 2*(H*n_in) + 2*H = 2*12 + 8 = 32


def test_tiled_forward_matches_hand_calc_ohmic():
    # H=1, n_in=3, a=0 => phi==1 => s(V)=V; out = w2 * tanh(V_drive * sum(W1))
    topo = cb.build_tiled_periphery(1)
    g1p = np.array([0.6, 0.6, 0.6]); g1n = np.array([0.5, 0.5, 0.5])   # W1 = [.1,.1,.1]
    g2p = np.array([0.7]);           g2n = np.array([0.2])             # w2 = .5
    params = np.concatenate([g1p, g1n, g2p, g2n])
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 1.0, 1.0]])
    out = cb.tiled_forward(topo, params, X, phi, dphi, V_drive=1.0)
    assert np.isclose(out[0], 0.5 * np.tanh(0.3))


def test_tiled_forward_is_odd_in_input():
    topo = cb.build_tiled_periphery(5)
    rng = np.random.default_rng(0)
    params = rng.uniform(0.1, 10.0, topo.n_params)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, _ = task.parity3_data()
    out_pos = cb.tiled_forward(topo, params, X, phi, dphi, 1.5)
    out_neg = cb.tiled_forward(topo, params, -X, phi, dphi, 1.5)
    assert np.allclose(out_neg, -out_pos, atol=1e-9)


def test_tiled_gradient_matches_finite_difference():
    topo = cb.build_tiled_periphery(3)
    rng = np.random.default_rng(1)
    params = rng.uniform(0.1, 10.0, topo.n_params)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    target = 0.3

    def energy(p):
        out = cb.tiled_forward(topo, p, X, phi, dphi, 1.5)
        err = out - y * target
        return 0.5 * float(err @ err)

    g_analytic = periph.tiled_gradient(topo, params, X, y, phi, dphi, 1.5, target=target)
    g_num = np.zeros_like(params)
    eps = 1e-6
    for j in range(topo.n_params):
        d = np.zeros_like(params); d[j] = eps
        g_num[j] = (energy(params + d) - energy(params - d)) / (2 * eps)
    assert np.allclose(g_analytic, g_num, rtol=1e-4, atol=1e-6)


def test_ohmic_tiled_separates_but_monolithic_cannot():
    X, y = task.parity3_data()
    phi0, dphi0 = cb.make_read_nonlinearity(0.0)        # Ohmic: device has NO nonlinearity

    # Monolithic at a=0 is a linear map -> parity-3 is not two-sided separable -> separation <= 0.
    mono = cb.build_full_diff(6)
    res_m = mh.train(mono, X, y, phi0, dphi0, 1.5, mem.IDEAL, n_epochs=150, seed=0, target=0.3)
    mono_sep = task.separation(cb.forward(mono, res_m["g"], X, phi0, dphi0, 1.5), y)
    assert mono_sep <= 1e-6

    # Tiled at a=0 is a bias-free tanh-MLP -> can separate parity-3 (best over a few seeds).
    tiled = cb.build_tiled_periphery(6)
    best = -np.inf
    for s in range(5):
        res_t = mh.train(tiled, X, y, phi0, dphi0, 1.5, mem.IDEAL, n_epochs=500, seed=s, target=0.3,
                         forward_fn=cb.tiled_forward, grad_fn=periph.tiled_gradient)
        best = max(best, task.separation(cb.tiled_forward(tiled, res_t["g"], X, phi0, dphi0, 1.5), y))
    assert best > 0.0
