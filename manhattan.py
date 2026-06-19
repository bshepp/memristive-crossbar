"""Manhattan / sign-rule in-situ learning on the differential memristive crossbar.
Audit stance (HALF co-located): the array computes the activations (physics); the ERROR SIGN is computed
OFF-ARRAY on the CPU via the analytic output Jacobian; the weight INCREMENT is PHYSICAL -- one
fixed-amplitude programming pulse per edge whose dg/dt is the memristor model (with its non-idealities).
Learning OUTCOMES are recorded, not asserted. See the design spec."""
import numpy as np

from crossbar import forward
from jacobian import output_jacobian
from memristor import apply_pulse, read_conductance, apply_drift
from task import separation


def init_conductances(topo, rng, cfg):
    """Start near mid-range with small jitter (an unprogrammed array)."""
    mid = 0.5 * (cfg.g_min + cfg.g_max)
    span = cfg.g_max - cfg.g_min
    g = mid + 0.02 * span * rng.normal(size=topo.n_params)
    return np.clip(g, cfg.g_min, cfg.g_max)


def manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3):
    """One full-batch Manhattan update. Returns (g_new, audit)."""
    out = forward(topo, g, X, phi, dphi, V_drive)            # physics: array read
    t = np.asarray(y, float) * target                        # off-array (CPU): target + error
    err = out - t
    J = output_jacobian(topo, g, X, phi, dphi, V_drive)      # off-array (CPU): error gradient
    grad = err @ J                                           # dE/dg per edge (E = 1/2 sum err^2)
    sign = np.sign(grad)                                     # Manhattan: only the sign is used
    # descent: increase g where grad<0 (potentiate), decrease where grad>0 (depress)
    g_new = g.copy()
    pot = sign < 0
    dep = sign > 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)       # physics: programming pulse
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return g_new, audit


def evaluate_separation(topo, g, X, y, phi, dphi, V_drive, cfg, rng, n_reads=64):
    """Mean two-sided separation over noisy reads + the read-noise floor (std across reads)."""
    seps = []
    for _ in range(n_reads):
        g_read = read_conductance(g, cfg, rng)
        np.clip(g_read, cfg.g_min, cfg.g_max, out=g_read)
        out = forward(topo, g_read, X, phi, dphi, V_drive)
        seps.append(separation(out, y))
    seps = np.asarray(seps)
    floor = max(float(np.std(seps)), 1e-9)
    return float(np.mean(seps)), floor


def train(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=300, seed=0, target=0.3):
    """Full-batch Manhattan training. Records the separation learning curve. Outcome is reported, not asserted."""
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    curve, audit = [], None
    best_sep = -np.inf
    best_g = g.copy()
    for _ in range(n_epochs):
        g, audit = manhattan_step(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=target)
        g = apply_drift(g, cfg)                               # retention between epochs
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward(topo, g, X, phi, dphi, V_drive), y)
        curve.append(ep_sep)
        if ep_sep > best_sep:
            best_sep = ep_sep
            best_g = g.copy()
    # Use best-so-far weights to evaluate final separation (coarse fixed-amplitude pulses dither near optimum)
    sep_mean, _ = evaluate_separation(topo, best_g, X, y, phi, dphi, V_drive, cfg, rng)
    return {"g": best_g, "separation": float(sep_mean), "curve": curve, "audit": audit}
