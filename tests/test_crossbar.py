import numpy as np
import crossbar as cb
import task


def test_make_read_nonlinearity_phi0_is_one():
    phi, dphi = cb.make_read_nonlinearity(0.1)
    assert abs(phi(0.0) - 1.0) < 1e-12
    assert abs(dphi(0.0) - 0.0) < 1e-12
    assert phi(2.0) > 1.0                       # even curvature raises conductance off-zero


def test_full_diff_param_count_and_readout():
    topo = cb.build_full_diff(3)
    assert topo.n_params == 10 * 3
    assert len(topo.readout) == 2               # differential: V_out = V[outp] - V[outn]


def test_forward_matches_hand_solved_divider_single_rail_H1():
    # H=1, all unit conductances, X=[1,0,0], V_drive=1. Interior KCL:
    #   node hidden(4): 5*V4 - 1 - V5 = 0 ;  node out(5): 2*V5 - V4 = 0  => V4 = 2*V5
    #   => 9*V5 = 1 => V_out = V5 = 1/9.
    topo = cb.build_single_rail(1)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 0.0, 0.0]])
    g = np.ones(topo.n_params)
    out = cb.forward(topo, g, X, phi, dphi, V_drive=1.0)
    assert abs(out[0] - 1.0 / 9.0) < 1e-9


def test_null_anchor_has_near_zero_separation_on_parity3():
    # Uniform conductances (no differentiation) must NOT separate parity-3:
    # confirms the weights, not the topology, do the separating.
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.3)
    X, y = task.parity3_data()
    out = cb.null_anchor(topo, X, 0.2, 1.8, phi, dphi, V_drive=1.5)
    assert task.separation(out, y) < 1e-6


def test_single_rail_is_monotone_in_each_input():
    # Maximum principle: with positive conductances and Ohmic reads, the single-rail output is
    # monotone (non-decreasing) in EVERY input. Check each coordinate from a random baseline.
    topo = cb.build_single_rail(4)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    rng = np.random.default_rng(0)
    g = rng.uniform(0.2, 1.8, topo.n_params)
    for i in range(3):
        x = rng.uniform(-1.0, 1.0, (1, 3))
        x_lo = x.copy(); x_lo[0, i] = -1.0
        x_hi = x.copy(); x_hi[0, i] = 1.0
        o_lo = cb.forward(topo, g, x_lo, phi, dphi, 1.0)[0]
        o_hi = cb.forward(topo, g, x_hi, phi, dphi, 1.0)[0]
        assert o_hi >= o_lo - 1e-9      # raising input i cannot lower the single-rail output
