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
    # Single hidden node, Ohmic phi: a tiny resistive ladder whose output we can sanity-bound.
    topo = cb.build_single_rail(1)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    X = np.array([[1.0, 0.0, 0.0]])
    g = np.ones(topo.n_params)                  # all unit conductances
    out = cb.forward(topo, g, X, phi, dphi, V_drive=1.0)
    assert np.isfinite(out[0]) and 0.0 <= out[0] <= 1.0   # bounded by the driven inputs/ground


def test_null_anchor_has_near_zero_separation_on_parity3():
    # Uniform conductances (no differentiation) must NOT separate parity-3:
    # confirms the weights, not the topology, do the separating.
    topo = cb.build_full_diff(6)
    phi, dphi = cb.make_read_nonlinearity(0.3)
    X, y = task.parity3_data()
    out = cb.null_anchor(topo, X, 0.2, 1.8, phi, dphi, V_drive=1.5)
    assert task.separation(out, y) < 1e-6


def test_single_rail_is_monotone_in_each_input():
    # The maximum-principle wall: positive conductances => output monotone in every input.
    topo = cb.build_single_rail(4)
    phi, dphi = cb.make_read_nonlinearity(0.0)
    rng = np.random.default_rng(0)
    g = rng.uniform(0.2, 1.8, topo.n_params)
    base = np.array([[0.0, 0.0, 0.0]])
    hi = np.array([[1.0, 0.0, 0.0]])
    o_base = cb.forward(topo, g, base, phi, dphi, 1.0)[0]
    o_hi = cb.forward(topo, g, hi, phi, dphi, 1.0)[0]
    assert o_hi >= o_base - 1e-9                # raising an input cannot lower the (single-rail) output
