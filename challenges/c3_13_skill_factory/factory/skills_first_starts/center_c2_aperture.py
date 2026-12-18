import math, time
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centres the C2 aperture: at the lowest magnification the beam disc centre is measured over "
                        "intensities on both sides of crossover (always approached from below, against intensity "
                        "hysteresis); the walk of the centre with intensity is linear in the aperture offset. "
                        "Two calibration moves give the 2x2 response, then Newton steps null the walk.",
         "parameters": {}}


def _centre(m):
    d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05).data.astype(float)
    n = d.shape[0]
    bg = np.percentile(d, 1)
    w = np.clip(d - bg, 0, None)
    if w.max() <= 0:
        return None
    msk = w > w.max() * 0.5
    yy, xx = np.nonzero(msk)
    if len(xx) < 20:
        return None
    if xx.min() <= 1 or yy.min() <= 1 or xx.max() >= n - 2 or yy.max() >= msk.shape[0] - 2:
        return None
    r = math.sqrt(msk.sum() / math.pi)
    return np.array([xx.mean() - n / 2.0, yy.mean() - msk.shape[0] / 2.0]) * (512.0 / n), r * 512.0 / n


def _slope(m, Is):
    o = m.optics
    o.intensity = float(Is[0] - 0.06)
    X, C = [], []
    for I in Is:
        o.intensity = float(I)
        r = _centre(m)
        if r is None or r[1] < 15:
            continue
        X.append(I); C.append(r[0])
    if len(X) < 2:
        return None
    X = np.array(X); C = np.array(C)
    A = np.vstack([X, np.ones(len(X))]).T
    co = np.linalg.lstsq(A, C, rcond=None)[0]
    return co[0]


def _slope_robust(m):
    s = _slope(m, [0.40, 0.44, 0.52, 0.56])
    if s is None:
        s = _slope(m, list(np.arange(0.30, 0.70, 0.02)))
    return s


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    o = m.optics
    c2 = o.aperture_mechanisms.C2
    mag0 = o.magnification.value
    I0 = o.intensity
    log = []
    try:
        mags = list(o.magnification.available_values)
        o.magnification.value = min(mags, key=lambda v: v.nominal)

        def setp(p):
            c2.position = Point(float(p[0] - 1e-6), float(p[1] - 1e-6))
            c2.position = Point(float(p[0]), float(p[1]))

        p0 = np.array([c2.position.x, c2.position.y])
        setp(p0)
        s0 = _slope_robust(m)
        d = 3e-6
        setp(p0 + [d, 0]); sx = _slope_robust(m)
        setp(p0 + [0, d]); sy = _slope_robust(m)
        K = np.array([(sx - s0) / d, (sy - s0) / d]).T
        if not np.all(np.isfinite(K)) or abs(np.linalg.det(K)) < 1e10:
            K = np.array([[2.2e7, 0.0], [0.0, -2.2e7]])
        log.append({"s0": s0.tolist(), "K": K.tolist()})
        p = p0 - np.linalg.solve(K, s0)
        for it in range(4):
            setp(p)
            s = _slope_robust(m)
            if s is None:
                break
            log.append({"it": it, "p": p.tolist(), "s": s.tolist()})
            if np.hypot(*s) < 0.25:
                break
            p = p - np.linalg.solve(K, s)
    finally:
        try:
            o.intensity = float(I0) - 0.05
            o.intensity = float(I0)
            o.magnification.value = mag0
        except Exception:
            pass
    pos = c2.position
    return {"c2_position_m": [pos.x, pos.y], "log": log, "time_s": time.time() - t0}
