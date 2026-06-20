import numpy as np
import coupled as coup
import crossbar as cb
import jacobian as jac
import task
import memristor as mem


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


def _cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def _coupled_vs_gradient_cosine(a, beta=0.05):
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(a)
    s_fn = cb.make_cocontent(a)
    X, y = task.parity3_data()
    g = np.clip(5.0 + 0.5 * np.random.default_rng(0).normal(size=topo.n_params), 0.1, 10.0)
    dg = coup.coupled_update(topo, g, X, y, phi, dphi, 1.5, s_fn, beta=beta, target=0.3)
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    descent = -((out - 0.3 * y) @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5))
    return _cos(dg, descent)


def test_coupled_update_matches_gradient_linear_control():
    # a=0: linear resistor net, coupled learning is theorem-exact => near-perfect alignment.
    assert _coupled_vs_gradient_cosine(0.0) > 0.95


def test_coupled_update_matches_gradient_nonlinear():
    # a=0.4: with the co-content quantity, alignment stays near-exact under phi.
    assert _coupled_vs_gradient_cosine(0.4) > 0.9


def test_coupled_step_audit_is_fully_local():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = coup.init_conductances(topo, rng, mem.IDEAL)
    _, audit = coup.coupled_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng,
                                 cb.make_cocontent(0.4), beta=0.1, target=0.3)
    assert audit["rule"] == "coupled_learning"
    assert audit["error_site"] == "on_array_local"
    assert audit["increment_site"] == "physical_pulse"


def test_smoke_coupled_learns_symmetry_compatible_task():
    # y = x1: negation-antisymmetric (odd-net compatible), linearly separable; the fully-local rule
    # should drive separation positive. Parity-3 OUTCOME is measured by run_bracket, not asserted here.
    X = np.array([[1 - 2 * ((i >> b) & 1) for b in range(3)] for i in range(8)], float)
    y = X[:, 0]
    a = 0.4
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(a)
    res = coup.train_coupled(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0,
                             target=0.3, beta=0.1, s_fn=cb.make_cocontent(a))
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "coupled_learning"


def test_run_bracket_tiny_shape():
    res = coup.run_bracket(H=4, n_epochs=15, seeds=range(2), beta=0.1)
    assert set(("manhattan", "coupled", "beta", "n_seeds")) <= set(res)
    assert res["coupled"]["audit"]["error_site"] == "on_array_local"
    assert res["manhattan"]["audit"]["error_site"] == "off_array_cpu"
    for r in (res["manhattan"], res["coupled"]):
        assert set(("sep_mean", "final_mean", "frac_pass", "audit")) <= set(r)
