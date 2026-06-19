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
    g_new, audit = mh.manhattan_step(topo, g, X, y, phi, dphi, 1.5, mem.IDEAL, rng, target=0.3)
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


def test_xor_smoke_separation_becomes_positive():
    # Low bar: an ideal device should at least push XOR separation positive (classes separable).
    X = np.array([[1., 1., 0], [1., -1., 0], [-1., 1., 0], [-1., -1., 0]])
    y = np.array([1., -1., -1., 1.])            # XOR on the first two bits (parity-2)
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    res = mh.train(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=400, seed=0, target=0.3)
    assert res["separation"] > 0.0
    assert res["audit"]["rule"] == "manhattan_sign"
