"""Coupled learning / equilibrium propagation on the differential memristive crossbar -- the FULLY
co-located rule (Verdict #3). Two physical Kirchhoff relaxations (free + output-nudged) on the existing
solver give a LOCAL per-edge update Delta g ~ (1/beta)(s_nudged - s_free), s = phi(dV)*dV^2; no CPU
gradient is used. Bracketed against the half-co-located Manhattan rule. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-19-stage4-coupled-design.md."""
import json

import numpy as np

from crossbar import edges_from_params, assemble_node_volts, forward, build_full_diff, make_read_nonlinearity
from solver import solve_batched
from memristor import apply_pulse, apply_drift, DeviceConfig, IDEAL
from task import parity3_data, separation, verdict
from manhattan import init_conductances, evaluate_separation, train

# Global sign of the contrastive update (eqprop convention). Set empirically by the Task-2 FD-direction
# check: the value that makes Delta g align with the descent direction -dE/dg. Derivation suggests -1.
_SIGMA = -1.0


def free_voltages(topo, g, X, phi, dphi, V_drive):
    """Free-phase equilibrium node voltages (inputs clamped, hidden+outputs floating) -- the same solve
    as crossbar.forward, returning ALL node voltages (P, n_nodes)."""
    edges = edges_from_params(topo, g)
    V0 = assemble_node_volts(topo, X, V_drive)
    return solve_batched(edges, V0, topo.floating, phi, dphi)


def nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target):
    """Nudged-phase equilibrium: two weak conductance edges (beta) pull the differential output toward
    the per-pattern target. Adds two clamped target rails as new nodes n_nodes, n_nodes+1; returns
    (P, n_nodes+2). Trainable-edge (a,b) indices are < n_nodes, read identically from free and nudged."""
    outp, outn = topo.readout
    n = topo.n_nodes
    node_p, node_n = n, n + 1
    edges = edges_from_params(topo, g) + [(outp, node_p, float(beta)), (outn, node_n, float(beta))]
    X = np.asarray(X, float)
    P = X.shape[0]
    V0 = np.full((P, n + 2), np.nan)
    V0[:, :n] = assemble_node_volts(topo, X, V_drive)        # inputs/ground clamped, hidden+out = nan
    yv = np.asarray(y, float)
    V0[:, node_p] = 0.5 * target * yv                        # +half-target rail (per pattern)
    V0[:, node_n] = -0.5 * target * yv                       # -half-target rail (symmetric about 0)
    return solve_batched(edges, V0, topo.floating, phi, dphi)


def coupled_update(topo, g, X, y, phi, dphi, V_drive, beta=0.1, target=0.3):
    """Local contrastive update Delta g ~ _SIGMA/beta * sum_patterns[ s_nudged - s_free ], with the
    per-edge quantity s = phi(dV)*dV^2 (= dP/dg). No CPU gradient; only per-edge voltage drops from the
    two physical relaxations. Returns the descent update per trainable edge (n_params,)."""
    Vf = free_voltages(topo, g, X, phi, dphi, V_drive)
    Vn = nudged_solve(topo, g, X, y, phi, dphi, V_drive, beta, target)
    dg = np.zeros(topo.n_params)
    for (a, b, idx) in topo.param_edges:
        dVf = Vf[:, a] - Vf[:, b]
        dVn = Vn[:, a] - Vn[:, b]
        sf = np.asarray(phi(dVf), float) * dVf ** 2
        sn = np.asarray(phi(dVn), float) * dVn ** 2
        dg[idx] = _SIGMA * float(np.sum(sn - sf)) / beta
    return dg
