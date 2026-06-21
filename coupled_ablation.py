"""Stage-4.x coupled-column non-ideality ablation: the fully-local coupled-learning rule vs the
half-co-located Manhattan rule, per-gate, on parity-3 -- does on-array learning bind on a different
non-ideality (or sooner) than the half-co-located baseline? Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-06-20-stage4-coupled-column-ablation-design.md.

NOTE (spec sec 2.3): sigma_read is EVALUATION-ONLY for both rules (it enters evaluate_separation, not
the free/nudged relaxations), so on that axis the head-to-head compares learned-config robustness, not
training-signal corruption. Do not over-read that axis."""
import argparse
import dataclasses
import json
import multiprocessing as mp

import numpy as np

from ablation import apply_axis, _GATES, _DEFAULT_SWEEPS, _DEFAULT_HARD
from coupled import train_coupled
from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent
from manhattan import _sweep, evaluate_separation
from memristor import DeviceConfig, IDEAL
from task import parity3_data, verdict


def _coupled_sweep(cfg, topo, X, y, phi, dphi, V_drive, n_epochs, seeds, s_fn, beta=0.1, target=0.3):
    """Coupled-rule analogue of manhattan._sweep. Same return keys. Fresh constant-seed RNG so the call
    is a pure function of its inputs (determinism + safe parallelism)."""
    seps, finals, snr_hits = [], [], 0
    rng = np.random.default_rng(12345)
    audit = None
    for s in seeds:
        res = train_coupled(topo, X, y, phi, dphi, V_drive, cfg, n_epochs=n_epochs, seed=int(s),
                            target=target, beta=beta, s_fn=s_fn)
        audit = res["audit"]
        finals.append(res["final_separation"])
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, rng)
        seps.append(sep)
        if verdict(sep, floor)["status"] == "PASS":
            snr_hits += 1
    return {"sep_mean": float(np.mean(seps)), "sep_per_seed": [float(v) for v in seps],
            "final_mean": float(np.mean(finals)), "frac_pass": snr_hits / len(list(seps)), "audit": audit}
