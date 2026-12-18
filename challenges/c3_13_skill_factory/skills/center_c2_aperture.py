"""Centre the C2 aperture on the optical axis, from three measurements of this session and no instrument constant.

In TEM imaging an off-centre C2 aperture makes the beam sweep sideways when the C2 lens (intensity) goes through
crossover. A beam that misses the axis of the C2 lens gives the same sweep, so the sweep is the sum of two errors and
nulling it leaves the aperture off centre. With a converged probe (STEM) the aperture is imaged into the diffraction
plane, and its offset is an angle:

1. STEM, disc of the probe on the camera at several camera lengths. The pattern turns and scales about the optical axis
   when the camera length changes, the disc is the aperture: least squares gives the axis and the angle of the disc
   from it, v = aperture offset + beam tilt. The residual of the fit is the self-check.
2. TEM, focus wobble: the image shifts by defocus change x beam tilt (the rotation-centre error). Gives the beam tilt.
3. The aperture is moved until the disc sits at the beam tilt alone; a last frame checks it.
All angles are in units of the beam-tilt deflector, whose effect is measured with small probe tilts in both modes."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402
from autoscript_tem_microscope_client.enumerations import OpticalMode  # noqa: E402
from autoscript_tem_microscope_client.structures import Point  # noqa: E402

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: its offset is the angle between the probe's disc and the optical axis "
                        "in STEM diffraction, minus the beam tilt found with a focus wobble in TEM.",
         "parameters": {"probe_tilt_rad": "probe tilt that calibrates the angles", "probe_m": "aperture probe move",
                        "spread": "intensity added to crossover in STEM: a wide probe on many particles",
                        "wobble_um": "the two defocus values of the wobble", "repeats": "wobble pairs"}}


def _tilt_response(m, measure, probe):
    """measure() at the present beam tilt and its 2x2 response to the beam-tilt deflector (per rad)."""
    d = m.optics.deflectors
    base = d.beam_tilt
    try:
        c0 = measure()
        cols = []
        for tx, ty in ((probe, 0.0), (0.0, probe)):
            d.beam_tilt = Point(base.x + tx, base.y + ty)
            cols.append((measure() - c0) / probe)
    finally:
        d.beam_tilt = base
    return c0, np.column_stack(cols)


def _disc(m, n=1024):
    """Centre of the probe's disc on the camera (pixels x angular pixel size, any unit) and its radius in half frames."""
    for exposure in (0.1, 0.2, 0.4):
        a, px = C.grab(m, n, exposure)
        fit = C.disc_edge(a)
        if fit is not None:
            return fit[0] * px, fit[1] / (a.shape[0] / 2.0)
    raise RuntimeError("no whole disc of the probe on the camera")


def _camera_lengths(m, lo=0.34, hi=0.70, n=3):
    """The camera lengths whose disc is a large part of the frame and stays whole when it is moved by a probe tilt."""
    cl = m.optics.camera_length
    vals = sorted(cl.available_values, key=lambda v: v.nominal)
    a, b = 0, len(vals) - 1                                  # the disc radius grows with the camera length
    while a < b:
        k = (a + b) // 2
        cl.value = vals[k]
        try:
            r = _disc(m, 512)[1]
        except RuntimeError:
            r = 9.0
        a, b = (k + 1, b) if r < lo else (a, k)
    use = []
    for v in vals[a:a + n]:
        cl.value = v
        try:
            if _disc(m, 512)[1] <= hi:
                use.append(v)
        except RuntimeError:
            break
    if len(use) < 2:
        raise RuntimeError("fewer than two usable camera lengths")
    return use


def _axis_fit(m, lengths, probe):
    """Optical axis (angle on the camera) and angle v of the disc from it, in beam-tilt units (rad).
    Disc centre at camera length i: s_i * axis + K_i v, with K_i the measured tilt response and s_i its scale."""
    A, b, K = [], [], {}
    for v in lengths:
        m.optics.camera_length.value = v
        c, k = _tilt_response(m, lambda: _disc(m)[0], probe)
        s = np.sqrt(abs(np.linalg.det(k)))
        A.append(np.hstack([np.eye(2), k / s]))
        b.append(c / s)
        K[v.nominal] = (s, k)
    A, b = np.vstack(A), np.hstack(b)
    if np.linalg.cond(A) > 30:
        raise RuntimeError("the pattern does not turn between the camera lengths: the axis is not defined")
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x[:2], x[2:], float(np.abs(A @ x - b).max()), K


def _wobble_tilt(m, wobble_um, repeats, probe, mag=50000, n=512):
    """Beam tilt off the rotation centre (rad): image shift per unit of defocus, against the shift that a known tilt
    gives. Focus values alternate (a b b a ...) and a slow drift is fitted with the shift."""
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    f0, base, mag0 = f.defocus, d.beam_tilt, m.optics.magnification.value
    za, zb = (f0 + w * 1e-6 for w in wobble_um)
    try:
        C.set_mag(m, mag)
        C.spread_beam(m)
        e = C.exposure_for(m, 4000)
        M = 0.0                                               # image shift (nm) per tilt (rad) and defocus change (m)
        for z, sign in ((za, -1.0), (zb, 1.0)):               # the difference drops the unknown true focus
            f.defocus = z
            got = []
            for tx, ty in ((probe, 0.0), (0.0, probe), (0.0, 0.0)):
                d.beam_tilt = Point(base.x + tx, base.y + ty)
                ref, px = C.grab(m, n, e)
                got.append(ref)
            M = M + sign * np.column_stack([C.particle_shift(ref, a, px) for a in got[:2]]) / (probe * (zb - za))
        t0, rows, obs = time.time(), [], []
        for k in range(2 * repeats):
            z = (za, zb, zb, za)[k % 4]
            f.defocus = z
            a = C.grab(m, n, e)[0]
            t = time.time() - t0
            rows.append([z - zb, 1.0, t, t * t])
            obs.append(C.particle_shift(ref, a, px))
    finally:
        f.defocus, d.beam_tilt, m.optics.magnification.value = f0, base, mag0
    rows, obs = np.array(rows), np.array(obs)
    rows /= np.abs(rows).max(axis=0)
    x, _, _, _ = np.linalg.lstsq(rows, obs, rcond=None)
    slope = x[0] / abs(za - zb)
    err = np.std(rows @ x - obs, axis=0).max() / np.sqrt(len(obs)) / abs(za - zb)
    Mi = np.linalg.inv(M)
    return Mi @ slope, float(err * np.abs(Mi).max())


def run(m, probe_tilt_rad=3e-3, probe_m=1e-5, spread=0.28, wobble_um=(-8.0, -28.0), repeats=6, rounds=2,
        max_misfit_rad=3e-5):
    o = m.optics
    c2 = o.aperture_mechanisms.C2
    i0, spot0, mag0 = float(o.intensity), o.spot_size_index, o.magnification.value
    p0 = c2.position
    log = {}
    try:
        tau, tau_err = _wobble_tilt(m, wobble_um, repeats, probe_tilt_rad)
        o.optical_mode = OpticalMode.STEM                     # converged probe, projector in diffraction
        o.intensity = min(float(o.intensity) + spread, 0.95)
        lengths = _camera_lengths(m)
        for _ in range(2):
            axis, v, misfit, K = _axis_fit(m, lengths, probe_tilt_rad)
            if misfit < max_misfit_rad:
                break
        else:
            raise RuntimeError("the disc positions do not fit one optical axis (%.2f mrad); aperture not moved" % (misfit * 1e3))
        s, k = K[lengths[-1].nominal]
        o.camera_length.value = lengths[-1]
        angle = lambda: np.linalg.solve(k, _disc(m)[0] - s * axis)          # disc from the axis, beam-tilt units
        cols = []
        for dx, dy in ((probe_m, 0.0), (0.0, probe_m)):       # response of the disc to the aperture drive
            c2.position = Point(p0.x + dx, p0.y + dy)
            cols.append((angle() - v) / probe_m)
        c2.position = p0
        J = np.column_stack(cols)
        e, hist = v - tau, []
        for _ in range(rounds):
            hist.append(float(np.hypot(*np.linalg.solve(J, e)) * 1e6))
            if hist[-1] < 0.02:
                break
            step = np.linalg.solve(J, e)
            p = c2.position
            c2.position = Point(p.x - step[0], p.y - step[1])
            e = angle() - tau
        hist.append(float(np.hypot(*np.linalg.solve(J, e)) * 1e6))
        log = {"beam_tilt_mrad": (tau * 1e3).tolist(), "beam_tilt_error_mrad": tau_err * 1e3,
               "disc_angle_mrad": (v * 1e3).tolist(), "axis_misfit_mrad": misfit * 1e3,
               "camera_lengths_m": [x.nominal for x in lengths], "offset_um": hist,
               "um_per_mrad": float(1e3 / np.sqrt(abs(np.linalg.det(J)))),
               "moved_um": [(c2.position.x - p0.x) * 1e6, (c2.position.y - p0.y) * 1e6]}
    finally:
        o.optical_mode = OpticalMode.TEM
        o.spot_size_index = spot0
        o.magnification.value = mag0
        o.intensity = i0
    return log
