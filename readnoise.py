"""Stage 5 -- read-noise amplification under NOISY TRAINING relaxations. The first study to depart from
the clean-training convention of Verdicts #1-#3: read noise (train_sigma) is injected into the training
relaxations themselves, for BOTH rules, behind a default-off knob (train_sigma=0 reproduces the clean
rules bit-for-bit). Eval is held at cfg.sigma_read (clean-eval convention). Coupled draws TWO independent
noisy reads per step (free+nudged); Manhattan draws ONE (forward) -- faithful device physics, part of the
hypothesis. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-21-stage5-readnoise-amplification-design.md."""
import argparse
import json
import multiprocessing as mp

import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent, forward
from coupled import free_voltages, nudged_solve, _SIGMA
from manhattan import init_conductances, evaluate_separation, monolithic_grad
from memristor import apply_pulse, apply_drift, DeviceConfig
from task import parity3_data, separation, verdict


def noisy_read(g, sigma, cfg, rng):
    """A read-noise draw with an EXPLICIT sigma (the training read noise), independent of cfg.sigma_read
    (the eval read noise). g + sigma*span*N(0,1), clipped to bounds. sigma<=0 -> clean copy, no rng draw."""
    g = np.asarray(g, float)
    if sigma <= 0:
        return g.copy()
    span = cfg.g_max - cfg.g_min
    g_read = g + sigma * span * rng.normal(size=g.shape)
    return np.clip(g_read, cfg.g_min, cfg.g_max)


def manhattan_step_noisy(topo, g, X, y, phi, dphi, V_drive, cfg, rng, target=0.3, train_sigma=0.0):
    """One Manhattan step with the OFF-ARRAY gradient computed from ONE noisy forward read; the sign pulse
    hits the TRUE g (read noise corrupts the measurement, not the state). train_sigma=0 == manhattan_step."""
    g_meas = noisy_read(g, train_sigma, cfg, rng)                 # one physical forward read
    grad = monolithic_grad(topo, g_meas, X, y, phi, dphi, V_drive, target=target)
    sign = np.sign(grad)
    g_new = g.copy()
    pot = sign < 0
    dep = sign > 0
    if np.any(pot):
        g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)
    if np.any(dep):
        g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
    audit = {"rule": "manhattan_sign", "error_site": "off_array_cpu", "increment_site": "physical_pulse"}
    return g_new, audit
