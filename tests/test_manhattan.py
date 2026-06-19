import numpy as np
import manhattan as mh
import memristor as mem
import crossbar as cb
import task


def test_step_moves_weights_along_gradient_sign_ideal_device():
    topo = cb.build_full_diff(3)
    phi, dphi = cb.make_read_nonlinearity(0.1)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    import jacobian as jac
    out = cb.forward(topo, g, X, phi, dphi, 1.5)
    t = y * 0.3
    err = out - t
    grad = err @ jac.output_jacobian(topo, g, X, phi, dphi, 1.5)   # dE/dg per edge
    # IDEAL has sigma_write=0, so the pulse is deterministic (consumes no RNG); use a fresh RNG so the
    # comparison against the externally-computed grad is independent of any device-noise stream.
    g_new, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL,
                                     np.random.default_rng(1), target=0.3)
    moved = ~np.isclose(g_new, g)
    # where it moved and isn't clamped, it moved opposite to the error-gradient sign (descent)
    assert np.all(np.sign(g_new[moved] - g[moved]) == -np.sign(grad[moved]))


def test_audit_records_off_array_error():
    topo = cb.build_full_diff(2)
    phi, dphi = cb.make_read_nonlinearity(0.1)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    _, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng)
    assert audit["error_site"] == "off_array_cpu"
    assert audit["increment_site"] == "physical_pulse"
    assert audit["rule"] == "manhattan_sign"


def test_smoke_learns_a_separable_symmetry_compatible_task():
    # The differential net with even phi(u)=1+a*u^2 (ground at 0) is ODD: V_out(-x) = -V_out(x).
    # So a learnable task must have each class be the negation-image of the other, else two-sided
    # separation is forced <= 0. (Parity-3 satisfies this; XOR with a fixed bit does NOT.) Here
    # y = x1 over the 8 +/-1 patterns: negating x flips x1 hence y, and the task is linearly separable,
    # so the in-situ rule should drive separation positive. This is the end-to-end plumbing smoke
    # (forward -> Jacobian sign -> physical pulse); the parity-3 OUTCOME is measured by the driver.
    X = np.array([[1 - 2 * ((i >> b) & 1) for b in range(3)] for i in range(8)], float)
    y = X[:, 0]
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    res = mh.train(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0, target=0.3)
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "manhattan_sign"


def test_run_experiment_returns_verdict_and_audit_shape():
    import manhattan as mh
    res = mh.run_experiment(H=6, a=0.4, V_drive=1.5, n_epochs=60, seeds=range(2),
                            de_seeds=range(1), sgd_seeds=range(2))
    assert set(["de_ceiling", "sgd_ceiling", "device", "ideal", "verdict", "audit"]) <= set(res)
    assert res["verdict"]["status"] in {"PASS", "AMBIGUOUS", "FORECLOSE"}
    assert res["audit"]["error_site"] == "off_array_cpu"     # the headline honesty label is recorded


def test_step_moves_tiled_weights_along_gradient_sign_ideal_device():
    topo = cb.build_tiled_periphery(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    rng = np.random.default_rng(0)
    g = mh.init_conductances(topo, rng, mem.IDEAL)
    import periphery as periph
    grad = periph.tiled_gradient(topo, g, X, y, phi, dphi, 1.5, target=0.3)
    g_new, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL,
                                     np.random.default_rng(1), target=0.3,
                                     grad_fn=periph.tiled_gradient)
    moved = ~np.isclose(g_new, g)
    assert np.all(np.sign(g_new[moved] - g[moved]) == -np.sign(grad[moved]))
    assert audit["error_site"] == "off_array_cpu"
