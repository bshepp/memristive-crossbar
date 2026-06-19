import numpy as np
import ceilings as ce
import crossbar as cb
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
