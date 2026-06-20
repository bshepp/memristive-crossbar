import numpy as np
import coupled as coup
import crossbar as cb
import task
import jacobian as jac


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


def test_coupled_update_points_down_the_loss_gradient():
    # On a tiny net, the locally-computed coupled update must align with the TRUE descent
    # direction -dE/dg (E = 1/2 sum (V_out - target*y)^2). output_jacobian is used ONLY here.
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = np.clip(5.0 + 0.5 * rng.normal(size=topo.n_params), 0.1, 10.0)
    beta, target = 0.05, 0.3
    dg = coup.coupled_update(topo, g, X, y, phi, dphi, 1.5, beta=beta, target=target)
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    gradE = (out - target * y) @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5)
    descent = -gradE
    cos = float(dg @ descent / (np.linalg.norm(dg) * np.linalg.norm(descent) + 1e-12))
    assert cos > 0.3            # a correct impl aligns strongly; (0,0.3) => investigate, do NOT lower
