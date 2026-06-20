import numpy as np
import coupled as coup
import crossbar as cb
import task


def test_free_voltages_match_forward_readout():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = 0.5 * (0.1 + 10.0) + 0.02 * (10.0 - 0.1) * rng.normal(size=topo.n_params)
    g = np.clip(g, 0.1, 10.0)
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
    assert np.allclose(Vn0[:, :topo.n_nodes], Vf, atol=1e-9)


def test_nudge_pulls_output_toward_target():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    g = np.full(topo.n_params, 1.0)
    outp, outn = topo.readout
    Vf = coup.free_voltages(topo, g, X, phi, dphi, 1.5)
    Vn = coup.nudged_solve(topo, g, X, y, phi, dphi, 1.5, beta=0.5, target=0.3)
    vout_f = Vf[:, outp] - Vf[:, outn]
    vout_n = Vn[:, outp] - Vn[:, outn]
    t = 0.3 * y
    # nudged output is closer to the per-pattern target than the free output (where they differ)
    moved = ~np.isclose(vout_f, t)
    assert np.all(np.abs(vout_n - t)[moved] <= np.abs(vout_f - t)[moved] + 1e-9)
