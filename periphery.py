"""Analytic backprop gradient for the tiled periphery-neuron net (the tiled-net analogue of
jacobian.output_jacobian for the monolithic net). Supplies the Manhattan rule's off-array error
gradient; only its SIGN is used by the rule. See docs/superpowers/specs/2026-06-19-stage3-ablation-design.md."""
import numpy as np

from crossbar import tiled_pass


def tiled_gradient(topo, params, X, y, phi, dphi, V_drive, target=0.3, f=np.tanh):
    """dE/d(params) for E = 1/2 sum (out - y*target)^2. Backprop through out = s2 . w2,
    s2 = phi(a1)*a1, a1 = tanh(pre1), pre1 = s1 . W1^T. With s(u)=phi(u)*u, s'(u)=phi(u)+u*dphi(u)."""
    P = tiled_pass(topo, params, X, phi, V_drive, f)
    s1, a1, s2, w2 = P["s1"], P["a1"], P["s2"], P["w2"]
    err = P["out"] - np.asarray(y, float) * target          # (P,)
    sp_a1 = np.asarray(phi(a1), float) + a1 * np.asarray(dphi(a1), float)   # d(phi(u)u)/du at a1
    dw2 = err @ s2                                           # (H,)  dE/dw2
    delta_a1 = np.outer(err, w2) * sp_a1                    # (P,H) dE/da1
    delta_pre1 = delta_a1 * (1.0 - a1 ** 2)                 # (P,H) dE/dpre1 (tanh'); tanh' = 1 - a1**2; this assumes f is tanh — change both the forward (f) and this line together
    dW1 = delta_pre1.T @ s1                                  # (H,n_in) dE/dW1
    # W1 = g1p - g1n, w2 = g2p - g2n  => +grad on the '+' rail, -grad on the '-' rail
    return np.concatenate([dW1.ravel(), (-dW1).ravel(), dw2, -dw2])
