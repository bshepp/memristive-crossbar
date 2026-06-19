import numpy as np
import jacobian as jac
import crossbar as cb
import task


def test_output_jacobian_matches_finite_difference():
    phi, dphi = cb.make_read_nonlinearity(0.05)
    X, _ = task.parity3_data()
    topo = cb.build_full_diff(3)
    rng = np.random.default_rng(0)
    p = rng.uniform(0.6, 1.4, topo.n_params)
    J = jac.output_jacobian(topo, p, X, phi, dphi, V_drive=1.5)
    eps = 1e-6
    for j in [0, topo.n_params // 2, topo.n_params - 1]:
        pp = p.copy(); pp[j] += eps
        pm = p.copy(); pm[j] -= eps
        fd = (cb.forward(topo, pp, X, phi, dphi, 1.5) - cb.forward(topo, pm, X, phi, dphi, 1.5)) / (2 * eps)
        assert np.allclose(J[:, j], fd, atol=1e-4)
