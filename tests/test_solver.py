import numpy as np
import solver as sv


def test_linear_matches_analytic_divider():
    # ground(0) --g1=2-- mid(float) --g2=3-- source(1V). V_mid = g2/(g1+g2) = 3/5.
    phi = lambda u: np.ones_like(np.asarray(u, float))
    dphi = lambda u: np.zeros_like(np.asarray(u, float))
    edges = [(0, 1, 2.0), (1, 2, 3.0)]
    node_volts = np.array([[0.0, np.nan, 1.0]])
    V = sv.solve_batched(edges, node_volts, floating=[1], phi=phi, dphi=dphi)
    assert abs(V[0, 1] - 3.0 / 5.0) < 1e-10


def test_bending_phi_residual_is_zero():
    phi = lambda u: 1.0 + 0.1 * np.asarray(u, float) ** 2
    dphi = lambda u: 0.2 * np.asarray(u, float)
    edges = [(0, 1, 1.0), (1, 2, 1.0)]
    node_volts = np.array([[0.0, np.nan, 1.0]])
    V = sv.solve_batched(edges, node_volts, floating=[1], phi=phi, dphi=dphi)
    g1 = 1.0 * phi(V[0, 0] - V[0, 1]); g2 = 1.0 * phi(V[0, 2] - V[0, 1])
    residual = g1 * (V[0, 0] - V[0, 1]) + g2 * (V[0, 2] - V[0, 1])
    assert abs(residual) < 1e-10
    assert 0.0 < V[0, 1] < 1.0
