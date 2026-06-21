import dataclasses
import json

import numpy as np

from crossbar import build_full_diff, make_read_nonlinearity, make_cocontent
from memristor import DeviceConfig
from task import parity3_data
import coupled_ablation as ca


def test_coupled_sweep_keys_and_audit():
    topo = build_full_diff(4)
    X, y = parity3_data()
    phi, dphi = make_read_nonlinearity(0.4)
    s_fn = make_cocontent(0.4)
    r = ca._coupled_sweep(DeviceConfig(), topo, X, y, phi, dphi, 1.5, 5, [0, 1], s_fn)
    assert set(r) == {"sep_mean", "sep_per_seed", "final_mean", "frac_pass", "audit"}
    assert r["audit"]["error_site"] == "on_array_local"
    assert r["audit"]["increment_site"] == "physical_pulse"
    assert len(r["sep_per_seed"]) == 2
