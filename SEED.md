# SEED — 02 · Memristive Crossbar (electronic in-memory baseline)

**Status:** SEED (turn into a spec with `brainstorming` first).
**Depends on:** `00-shared-harness` (optional but recommended).
**Priority:** baseline / calibration — lower novelty (the "least different" cousin), but a useful anchor.

## Goal

Simulate an analog **memristive crossbar** with **in-situ learning** and test parity-3. This is the
mainstream neuromorphic embodiment of co-located memory+compute; its value here is a **calibrated
baseline** against the dual-role ionic result — it shares the passive monotonicity wall in single-rail
and escapes it via the standard **differential pair** + the device's own nonlinearity.

## The question / verdict

Can a differential memristive crossbar, updated by a **hardware-friendly in-situ rule** (outer-product /
Manhattan-rule / pulse-based), learn parity-3 within realistic device limits (finite on/off ratio,
conductance quantization, asymmetric/nonlinear updates, read noise, drift)? How does the *device
non-ideality budget* compare to the ionic cell's (which non-idealities bind)?

## Physics / simulation

- **Forward:** Kirchhoff/Laplacian solve — **reuse `self-assembly/stage2_solver.py`** (a crossbar forward
  pass *is* the conductance-Laplacian solve). Weights = `g⁺ − g⁻` differential pairs.
- **Device model:** a compact memristor state equation — VTEAM, Stanford-PKU RRAM, or Yakopcic — giving
  `dg/dt = f(V, g)` with realistic asymmetry/nonlinearity and bounds. The *update is co-located* (the same
  programming pulses that write also flow through the array).
- **Learning:** in-situ update (the array computes the activations; the rule applies local programming
  pulses). Audit: is the gradient/error signal computed on-array or by a CPU? State it.

## Pre-registered verdicts

- **PASS:** differential crossbar + in-situ rule learns parity-3 above the device noise/drift floor.
- **BOUNDARY/FORECLOSE:** parity-3 only with a device dynamic range or update linearity the hardware
  can't deliver → report which device non-ideality binds (mirror the ionic device-ablation analysis).

## Reuse / references

- Reuse: `self-assembly/stage2_solver.py`, `device_ablation.py` (non-ideality budget idiom), parity harness.
- Models/reviews: Kvatinsky et al. (VTEAM); Stanford-PKU RRAM model; Yu, *Proc. IEEE* 2018 (neuro-inspired
  computing with RRAM); Xia & Yang, *Nat. Mater.* 2019 (memristive crossbars). Differential-pair MAC: any
  analog in-memory-compute review.

See `../README.md` for shared conventions.
