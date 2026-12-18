"""Reference: the usual alignment, done to convergence. The aperture is moved until the beam no longer sweeps sideways when the
C2 lens (intensity) goes through crossover. It is the code of our first version with its constant set to zero and one correction.

The correction: every C2 setting is reached from below. A lens has hysteresis, so the beam lands a few nanometres apart when a
setting is reached from above or from below; our first code compared one of each, took the difference for an aperture error and
ended 0.27 um off on all seeds (`hysteresis_check.py`). approach="mixed" is that old order."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills"))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.structures import Point  # noqa: E402

LENS_SWEEP_NM = (0.0, 0.0)             # the target: no movement

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: move it until the beam does not sweep with intensity",
         "parameters": {"lens_sweep_nm": "target sweep: zero", "probe_m": "aperture probe move (default 4e-6)", "tol_px": "sweep difference accepted",
                        "approach": "how each C2 setting is reached: same side (default), mixed, opposite"}}


def _crossover(m, lo=0.30, hi=0.66, step=0.03):
    """Intensity of the smallest beam. The beam radius grows linearly on both sides of crossover, so a V is fitted
    to the scan: finer than the scan step. Returns (intensity, True) or, when no whole disc was seen, the intensity
    of the smallest lit area and False (the beam is partly off the camera)."""
    pts, cut = [], []
    for i in np.arange(lo, hi + 1e-9, step):
        m.optics.intensity = float(i)
        b = C.beam_disc(m)
        if b is not None:
            (cut if b["edge"] else pts).append((float(i), b["r"]))
    if len(pts) < 3:
        if not pts and not cut:
            raise RuntimeError("no beam on the camera at any intensity")
        return min(pts or cut, key=lambda t: t[1])[0], False
    x, r = np.array(pts).T
    best = None
    for i0 in np.arange(x.min(), x.max(), 0.001):
        A = np.column_stack([np.abs(x - i0), np.ones_like(x)])
        res = np.linalg.lstsq(A, r, rcond=None)
        err = float(((A @ res[0] - r) ** 2).sum())
        if best is None or err < best[1]:
            best = (float(i0), err)
    return best[0], True


def _centre_spot(m, i0, rounds=3):
    """Bring the focused beam to the frame centre with beam shift (response measured by one probe per axis)."""
    d = m.optics.deflectors
    m.optics.intensity = i0
    b0 = C.beam_disc(m)
    if b0 is None:
        return
    px_m = C.grab(m, 512, 0.05)[1] * 1e-9
    probe = 0.15 * b0["half"] * px_m
    s0 = d.beam_shift
    cols = []
    for dx, dy in ((probe, 0.0), (0.0, probe)):
        d.beam_shift = Point(s0.x + dx, s0.y + dy)
        b = C.beam_disc(m)
        cols.append((b["c"] - b0["c"]) / probe if b is not None else np.zeros(2))
    d.beam_shift = s0
    J = np.column_stack(cols)
    if abs(np.linalg.det(J)) < 1e-6 * np.abs(J).max() ** 2:
        return
    for _ in range(rounds):
        b = C.beam_disc(m)
        if b is None or np.hypot(*b["c"]) < 3:
            break
        step = np.linalg.solve(J, b["c"])
        s = d.beam_shift
        d.beam_shift = Point(s.x - step[0], s.y - step[1])


def _sweep(m, i0, delta, approach="same side", back=0.03):
    """Beam movement per unit of intensity (pixels), from the beam centres at i0 - delta and i0 + delta. delta is
    reduced until both discs are whole on the camera. Returns (sweep, delta used).
    approach: "same side", both settings reached from below; "mixed", one after the other, so the low one is reached from
    above and the high one from below; "opposite", the low one from below and the high one from above."""
    def disc(sign):
        if approach != "mixed":
            m.optics.intensity = i0 + sign * delta + (back if approach == "opposite" and sign > 0 else -back)
        m.optics.intensity = i0 + sign * delta
        return C.beam_disc(m)
    while delta > 0.004:
        a = disc(-1)
        b = disc(1)
        if a is not None and b is not None and not a["edge"] and not b["edge"]:
            return (b["c"] - a["c"]) / (2 * delta), delta
        delta *= 0.7
    raise RuntimeError("the beam does not fit on the camera on both sides of crossover")


def run(m, lens_sweep_nm=LENS_SWEEP_NM, probe_m=4e-6, tol_px=0.05, delta=0.05, max_steps=6, approach="same side"):
    c2 = m.optics.aperture_mechanisms.C2
    i_start = float(m.optics.intensity)
    mag_start = m.optics.magnification.value
    log = {}
    try:
        C.set_mag(m, 8300)                       # wide field: the misaligned beam is on the camera
        for _ in range(3):                       # beam partly off the camera: pull it in and scan again
            i0, whole = _crossover(m)
            _centre_spot(m, i0)
            if whole:
                break
        m.optics.magnification.value = mag_start
        _centre_spot(m, i0)
        px = C.grab(m, 512, 0.05)[1]
        w_lens = np.array(lens_sweep_nm) / px
        w, d_in = _sweep(m, i0, delta, approach)
        e0 = (w - w_lens) * d_in                 # pixels of beam movement that the aperture causes at +-d_in
        p0 = c2.position
        cols = []
        for dx, dy in ((probe_m, 0.0), (0.0, probe_m)):
            c2.position = Point(p0.x + dx, p0.y + dy)
            wp, _ = _sweep(m, i0, d_in, approach)
            cols.append((wp - w) * d_in / probe_m)
        c2.position = p0
        J = np.column_stack(cols)
        e, hist = e0, [float(np.hypot(*e0))]
        for _ in range(max_steps):
            if np.hypot(*e) < tol_px:
                break
            step = np.linalg.solve(J, e)
            p = c2.position
            c2.position = Point(p.x - step[0], p.y - step[1])
            w, _ = _sweep(m, i0, d_in, approach)
            e = (w - w_lens) * d_in
            hist.append(float(np.hypot(*e)))
        log = {"crossover": i0, "delta": d_in, "residual_px": hist,
               "moved_um": [(c2.position.x - p0.x) * 1e6, (c2.position.y - p0.y) * 1e6]}
    finally:
        m.optics.magnification.value = mag_start
        m.optics.intensity = i_start
    return log
