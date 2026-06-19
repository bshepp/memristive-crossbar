import numpy as np
import ceilings as ce
import crossbar as cb
import manhattan as mh
import memristor as mem
import task


def test_de_separates_a_linearly_separable_toy():
    # A single-rail net trivially separates a monotone (linearly separable) label: y = sign(x0).
    topo = cb.build_single_rail(2)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 0, 0], [1.0, 1.0, 0], [-1.0, 0, 0], [-1.0, -1.0, 0]])
    y = np.sign(X[:, 0])
    res = ce.de_ceiling(topo, X, y, 0.05, 2.0, phi, dphi, V_drive=1.0, seeds=range(2), maxiter=60)
    assert res["separation"] > 0.0


def test_sgd_ceiling_solves_parity3():
    X, y = task.parity3_data()
    res = ce.sgd_ceiling(X, y, n_hid=8, seeds=range(10), epochs=4000, lr=0.5)
    assert res["frac_solved"] >= 0.8        # an ideal gradient comfortably learns parity-3 at H=8


def test_jacobian_ceiling_at_least_in_situ_on_small_net():
    topo = cb.build_full_diff(4)
    phi, dphi = cb.make_read_nonlinearity(0.4)
    X, y = task.parity3_data()
    # coarse-pulse in-situ result (ideal device, few epochs)
    res = mh.train(topo, X, y, phi, dphi, 1.5, mem.IDEAL, n_epochs=100, seed=0, target=0.3)
    insitu = task.separation(cb.forward(topo, res["g"], X, phi, dphi, 1.5), y)
    # idealized continuous-gradient ceiling
    ceil = ce.jacobian_ceiling(topo, X, y, 0.1, 10.0, phi, dphi, 1.5, seeds=range(2), maxiter=300)
    assert ceil["separation"] + 1e-6 >= insitu
    assert ceil["separation"] > 0.0
