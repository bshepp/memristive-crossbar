import numpy as np
import coupled as coup
import crossbar as cb
import task


def test_make_cocontent_formula():
    s = cb.make_cocontent(0.4)
    assert np.isclose(s(2.0), 0.5 * 4 + 0.25 * 0.4 * 16)   # 2 + 1.6 = 3.6
    assert np.isclose(cb.make_cocontent(0.0)(3.0), 4.5)    # a=0 -> u^2/2


def test_free_voltages_match_forward_readout():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.clip(5.0 + 0.5 * np.random.default_rng(0).normal(size=topo.n_params), 0.1, 10.0)
    V = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    outp, outn = topo.readout
    assert np.allclose(V[:, outp] - V[:, outn], cb.forward(topo, g, X, phi, dphi, 1.5))


def test_nudge_zero_beta_reproduces_free():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn0 = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.0, target=0.3)
    assert np.allclose(Vn0, Vf, atol=1e-9)


def test_nudge_pulls_output_toward_target():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    outp, outn = topo.readout
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.3, target=0.3)
    t = 0.3 * y
    vf = Vf[:, outp] - Vf[:, outn]
    vn = Vn[:, outp] - Vn[:, outn]
    moved = ~np.isclose(vf, t)
    assert np.all(np.abs(vn - t)[moved] <= np.abs(vf - t)[moved] + 1e-9)
