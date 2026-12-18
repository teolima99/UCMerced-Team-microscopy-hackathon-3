import math, time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Sets stage Z to the eucentric height. Measures the lateral image shift produced by "
                        "symmetric alpha tilts (shift = dz*sin(a)) using particle-feature cross-correlation "
                        "(beam edge masked), finds the sign/direction with one known Z step, then iterates with "
                        "larger tilts (objective temporarily defocused for contrast) until converged.",
         "parameters": {}}

N = 512


def _acq(m, t=0.3):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, N, t)
    d = np.asarray(img.data, dtype=float)
    try:
        px = float(img.metadata.binary_result.pixel_size.x)
    except Exception:
        px = 1.2e-9
    return d, px


def _feat(im):
    sm = ndi.gaussian_filter(im, 8)
    med = np.median(sm)
    mask = (sm > 0.5 * med) & (sm < 2.0 * med)
    mask = ndi.binary_erosion(mask, iterations=20)
    f = ndi.gaussian_filter(im, 1.5) - ndi.gaussian_filter(im, 6)
    f[~mask] = 0
    if mask.sum() < 1000:
        return np.zeros_like(im), 0
    r = np.median(np.abs(f[mask])) * 1.4826 + 1e-12
    g = np.abs(f)
    g = np.where(g > 4 * r, g, 0.0)
    if (g > 0).any():
        g = np.minimum(g, np.percentile(g[g > 0], 99))
    n = int(ndi.label(g > 0)[1])
    return ndi.gaussian_filter(g, 1.0), n


def _shift(a, b):
    A = np.fft.fft2(a); B = np.fft.fft2(b)
    R = A * np.conj(B)
    R /= np.abs(R) ** 0.5 + 1e-9
    c = np.fft.ifft2(R).real
    i = np.unravel_index(int(np.argmax(c)), c.shape)
    q = float(c.max() / (c.std() + 1e-12))
    # sub-pixel by parabola
    sub = []
    for ax in range(2):
        im1 = list(i); ip1 = list(i)
        im1[ax] = (i[ax] - 1) % c.shape[ax]; ip1[ax] = (i[ax] + 1) % c.shape[ax]
        y0, ym, yp = c[i], c[tuple(im1)], c[tuple(ip1)]
        den = ym - 2 * y0 + yp
        sub.append(0.5 * (ym - yp) / den if abs(den) > 1e-12 else 0.0)
    s = np.array([((i[0] + N // 2) % N - N // 2) + sub[0], ((i[1] + N // 2) % N - N // 2) + sub[1]])
    return s, q


def _tilt(st, deg):
    st.absolute_move(StagePosition(a=math.radians(deg)))
    try:
        return float(st.position.a)
    except Exception:
        return math.radians(deg)


def _measure(m, st, deg):
    """Return (shift per unit sin(tilt) in metres as 2-vector, ok, info)."""
    _tilt(st, 0.0)
    im0, px = _acq(m)
    f0, n0 = _feat(im0)
    out = []
    qs = []
    for sgn in (1.0, -1.0):
        a = _tilt(st, sgn * deg)
        im, _ = _acq(m)
        f, n = _feat(im)
        s, q = _shift(f0, f)
        out.append((s * px, math.sin(a)))
        qs.append((q, n))
    _tilt(st, 0.0)
    (sp, ap), (sm, am) = out
    v = (sp - sm) / (ap - am)
    ok = n0 >= 3 and all(q > 15 and n >= 3 for q, n in qs)
    # consistency between + and - halves
    vp, vm = sp / ap, sm / am
    return v, ok, dict(n0=n0, qs=[(round(q, 1), n) for q, n in qs],
                       vp=(vp * 1e6).round(3).tolist(), vm=(vm * 1e6).round(3).tolist())


def _measure_retry(m, st, deg, log):
    for k in range(4):
        v, ok, info = _measure(m, st, deg)
        log.append(dict(deg=deg, v_um=(v * 1e6).round(3).tolist(), ok=ok, **info))
        if ok:
            return v, True
        # move to another area (holes / empty areas)
        p = st.position
        dx = [1.0e-6, 0.0, -1.0e-6, 0.0][k]
        dy = [0.0, 1.0e-6, 0.0, -1.0e-6][k]
        st.absolute_move(StagePosition(x=p.x + dx, y=p.y + dy))
    return v, False


def run(microscope, **params):
    m = microscope
    st = m.specimen.stage
    f = m.optics.focusing.tem
    t0 = time.time()
    log = []
    z0 = float(st.position.z)
    df0 = f.defocus
    # coarse: small tilt, direction from a known Z step
    s1, _ = _measure_retry(m, st, 0.5, log)
    dz = 3e-6
    st.absolute_move(StagePosition(z=z0 + dz))
    s2, _ = _measure_retry(m, st, 0.5, log)
    w = (s1 - s2)
    wn = float(np.linalg.norm(w))
    if wn < 1e-9:
        w = -s1
        wn = float(np.linalg.norm(w)) + 1e-30
    u = w / wn
    z = z0 + dz + float(np.dot(s2, u))
    z = max(min(z, 40e-6), -40e-6)
    st.absolute_move(StagePosition(z=z))
    log.append(dict(z1_um=z * 1e6))
    # refine with defocus offset for contrast
    try:
        f.defocus = df0 - 4e-6
    except Exception:
        pass
    last = 2e-6
    try:
        for it in range(6):
            expect = 0.5 * abs(last) + 0.3e-6
            px = 1.2e-9
            sa = min(math.sin(math.radians(8.0)), 120 * px / expect)
            deg = max(1.0, math.degrees(math.asin(sa)))
            v, ok = _measure_retry(m, st, deg, log)
            corr = float(np.dot(v, u))
            if abs(corr) > 20e-6:
                corr = math.copysign(20e-6, corr)
            z = z + corr
            st.absolute_move(StagePosition(z=z))
            log.append(dict(corr_um=round(corr * 1e6, 3)))
            last = corr
            if ok and abs(corr) < 0.08e-6 and deg >= 5.0:
                break
    finally:
        try:
            f.defocus = df0
        except Exception:
            pass
        _tilt(st, 0.0)
    return {"z_m": z, "z_start_m": z0, "time_s": round(time.time() - t0, 1), "log": log}
