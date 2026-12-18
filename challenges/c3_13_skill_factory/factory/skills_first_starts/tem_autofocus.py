import math, time
import numpy as np

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "TEM autofocus by beam-tilt induced image shift: images at +/- beam tilt are registered; "
                        "the shift is linear in defocus. The slope is self-calibrated by a 1 um defocus step, "
                        "then the focus is iterated with a larger tilt for precision.",
         "parameters": {"tilt_rad": 0.005, "fine_tilt_rad": 0.02, "calib_step_m": 1e-6, "size_px": 512,
                        "exposure_s": 0.5}}


def run(microscope, **params):
    from autoscript_tem_microscope_client.enumerations import CameraType
    from autoscript_tem_microscope_client.structures import Point
    from skimage.registration import phase_cross_correlation
    m = microscope
    T0 = float(params.get("tilt_rad", 0.005))
    T1 = float(params.get("fine_tilt_rad", 0.02))
    step = float(params.get("calib_step_m", 1e-6))
    n = int(params.get("size_px", 512))
    exp = float(params.get("exposure_s", 0.5))
    f = m.optics.focusing.tem
    defl = m.optics.deflectors
    bt0 = defl.beam_tilt
    t_start = time.time()

    def acq():
        return np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp).data, dtype=float)

    def meas(T):
        try:
            defl.beam_tilt = Point(bt0.x + T, bt0.y); a = acq()
            defl.beam_tilt = Point(bt0.x - T, bt0.y); b = acq()
        finally:
            defl.beam_tilt = bt0
        s, _, _ = phase_cross_correlation(a, b, upsample_factor=20, normalization="phase")
        return np.array(s, dtype=float)

    log = []
    base = f.defocus
    s0 = meas(T0)
    f.defocus = base + step
    s1 = meas(T0)
    k = (s1 - s0) / step  # px per m at tilt T0
    if np.linalg.norm(k) * 1e-6 < 2:  # weak calibration: retry with opposite step
        f.defocus = base - step
        s2 = meas(T0)
        k = (s0 - s2) / step
    kk = float(np.dot(k, k))
    z = base - float(np.dot(s0, k)) / kk
    f.defocus = z
    log.append({"k_px_per_um": (k * 1e-6).tolist(), "z0_nm": (z - base) * 1e9})
    for T in [T0, T1, T1, T1]:
        kt = k * T / T0
        s = meas(T)
        dz = -float(np.dot(s, kt)) / float(np.dot(kt, kt))
        dz = max(-3e-6, min(3e-6, dz))
        z += dz
        f.defocus = z
        log.append({"tilt": T, "shift": s.tolist(), "dz_nm": dz * 1e9})
        if T == T1 and abs(dz) < 5e-9:
            break
    return {"defocus_set_m": z, "change_nm": (z - base) * 1e9, "log": log, "time_s": time.time() - t_start}
