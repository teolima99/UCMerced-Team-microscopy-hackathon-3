"""Shared measurement helpers for the skills (not a skill: no SKILL dict, the bench skips it).

Only vendor AutoScript calls and numpy/scipy. No LLM, no network, no twin.* calls, no ground truth."""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point


def grab(m, n=512, exposure=0.2):
    """Camera frame as float array, and its pixel size in nm."""
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x * 1e9


def fully_lit(a, ratio=0.35):
    """True if the beam covers the whole frame: every 1/8 block is at least `ratio` of the brightest block."""
    n = a.shape[0] // 8 * 8
    b = a[:n, :n].reshape(8, n // 8, 8, n // 8).mean(axis=(1, 3))
    return b.max() > 5 and b.min() > ratio * b.max()


def spread_beam(m, n=128, margin=0.03):
    """Change the C2 lens (intensity) away from crossover until the beam covers the camera. A misaligned column gives
    a small off-centre beam; a spread beam lights the field whatever the beam shift is. Returns the intensity."""
    i0 = float(m.optics.intensity)
    if fully_lit(grab(m, n, 0.1)[0]):
        return i0
    for step in np.arange(0.03, 0.60, 0.03):
        for sgn in (1.0, -1.0):
            i = i0 + sgn * step
            if not 0.02 <= i <= 0.98:
                continue
            m.optics.intensity = float(i)
            if fully_lit(grab(m, n, 0.1)[0]):
                m.optics.intensity = float(np.clip(i + sgn * margin, 0.02, 0.98))
                return float(m.optics.intensity)
    m.optics.intensity = i0
    return i0


def flatten(a, sigma_frac=1 / 16.0):
    """Frame divided by its own slow illumination, minus 1 (removes the beam profile before a correlation)."""
    s = ndi.gaussian_filter(a, a.shape[0] * sigma_frac, mode="nearest")
    return a / np.maximum(s, 1e-6 * max(s.max(), 1e-9)) - 1.0


def shift_px(a, b, flat=True):
    """Shift (dx, dy) in pixels (x = columns, y = rows) of the content of b relative to a, by phase correlation with
    a sub-pixel parabola; also the height of the correlation peak (0..1)."""
    if flat:
        a, b = flatten(a), flatten(b)
    n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9 * np.abs(R).max()
    f = np.fft.fftfreq(n)
    R *= np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) / (2 * 0.15 ** 2))      # low-pass: noise does not make the peak
    r = np.fft.ifft2(R).real
    j, i = np.unravel_index(np.argmax(r), r.shape)

    def sub(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    dx = i + sub(r[j, i], r[j, (i - 1) % n], r[j, (i + 1) % n])
    dy = j + sub(r[j, i], r[(j - 1) % n, i], r[(j + 1) % n, i])
    dx = dx - n if dx > n / 2 else dx
    dy = dy - n if dy > n / 2 else dy
    return np.array([dx, dy]), float(r[j, i] / (np.abs(r).sum() / r.size + 1e-12))


def tilt_shift_nm(m, tilt_rad, n=512, exposure=0.2, axis=0):
    """Image displacement (nm, camera axes) between beam tilts +t and -t. It is 2 * t * defocus along a fixed
    direction of the camera, so it measures the defocus with its sign, far from focus too."""
    d = m.optics.deflectors
    b0 = d.beam_tilt
    off = (tilt_rad, 0.0) if axis == 0 else (0.0, tilt_rad)
    try:
        d.beam_tilt = Point(b0.x + off[0], b0.y + off[1])
        ap, px = grab(m, n, exposure)
        d.beam_tilt = Point(b0.x - off[0], b0.y - off[1])
        am, _ = grab(m, n, exposure)
    finally:
        d.beam_tilt = b0
    s, q = shift_px(am, ap)
    return s * px, q


def contrast(m, n=512, exposure=0.2):
    a, _ = grab(m, n, exposure)
    c = a[n // 8:-n // 8, n // 8:-n // 8]
    return c.std() / max(c.mean(), 1e-9)


def set_mag(m, nominal):
    """Nearest magnification step to `nominal`; returns the previous value so that the caller can restore it."""
    old = m.optics.magnification.value
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(np.log(v.nominal / nominal)))
    return old


def exposure_for(m, counts=1500.0, lo=0.1, hi=3.0, n=512):
    """Exposure time (s) that gives about `counts` per pixel of an n-pixel frame: shot noise must not hide the
    specimen. The test frame has 512 pixels; a finer frame collects fewer electrons per pixel."""
    a, _ = grab(m, 512, 0.1)
    return float(np.clip(0.1 * counts / max(a.mean(), 1e-6) * (n / 512.0) ** 2, lo, hi))


def bracket_zero(m, get, put, delta, tilt_rad, n=512, prep=None):
    """Focus error of the actuator (objective defocus or stage Z, in metres) from two deliberately defocused points.

    The beam-tilt image shift is 2 * tilt * defocus and vanishes in focus. In focus a thin specimen shows almost no
    contrast, so the shift is not measured there: it is measured at x0 - delta and x0 + delta, where the contrast is
    strong, and the zero is interpolated. No calibration of the camera rotation or of the actuator sign is needed.
    The measurement checks itself: the two shifts must differ by 2 * tilt * 2 * delta (`span_ratio` near 1).
    `prep()` is called after each move (the illumination changes with the height). Returns (x_zero, span_ratio)."""
    x0 = get()
    out = []
    for x in (x0 + delta, x0 - delta):
        put(x)
        e = prep() if prep else 0.5
        out.append(tilt_shift_nm(m, tilt_rad, n, e)[0])
    sp, sm = out
    g = sp - sm
    span = float(np.hypot(*g))
    u = g / max(span, 1e-9)
    ap, am = float(sp @ u), float(sm @ u)
    put(x0)
    return x0 - delta * (ap + am) / max(ap - am, 1e-9), span / (4e9 * tilt_rad * delta)


def beam_disc(m, n=512, exposure=0.05):
    """The lit part of the frame: centre (pixels, x then y, from the frame centre), equivalent radius (pixels) and
    whether it touches the frame border. None if there is no beam on the camera."""
    a, _ = grab(m, n, exposure)
    s = ndi.gaussian_filter(a, 1.5)
    top = s.max()
    if top < 5:
        return None
    level = np.median(s[s > 0.5 * top])          # brightness of the lit disc; holes and particles do not move it
    lab, k = ndi.label(s > 0.25 * level)
    if k == 0:
        return None
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, k + 1))
    mask = lab == 1 + int(np.argmax(sizes))
    ys, xs = np.nonzero(mask)
    edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    h = a.shape[0] / 2.0
    return {"c": np.array([xs.mean() + 0.5 - h, ys.mean() + 0.5 - h]), "r": float(np.sqrt(len(xs) / np.pi)),
            "edge": edge, "half": h}


def disc_edge(a):
    """Centre (pixels from the frame centre, x then y) and radius of a bright disc from a circle fitted to its edge;
    None if it touches the border. The edge, unlike the centroid, does not depend on what the disc shows inside."""
    s = ndi.gaussian_filter(a, 1.5)
    n = a.shape[0]
    top = np.percentile(s, 99)
    if top < 5:
        return None
    mask = ndi.binary_fill_holes(s > 0.4 * np.median(s[s > 0.3 * top]))
    lab, k = ndi.label(mask)
    mask = lab == 1 + int(np.argmax(ndi.sum(mask, lab, range(1, k + 1))))
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    y, x = np.nonzero(mask & ~ndi.binary_erosion(mask))
    w = np.ones(len(x), bool)
    for _ in range(6):                                              # circle fit, outliers dropped
        A = np.column_stack([2 * x[w], 2 * y[w], np.ones(w.sum())])
        c = np.linalg.lstsq(A, (x[w] ** 2 + y[w] ** 2).astype(float), rcond=None)[0]
        r = np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)
        e = np.abs(np.hypot(x - c[0], y - c[1]) - r)
        w = e < 3 * (1.48 * np.median(e[w]) + 0.2)
    c = np.array([c[0], c[1]]) + 0.5 - n / 2.0
    return (c, float(r)) if np.abs(c).max() + r < n / 2.0 - 2 else None       # cut by the border: not a whole disc


def image_shift(a, b, px_nm, low_pass_nm=3.0, background_nm=40.0, quality=False):
    """Shift (nm; x = columns, y = rows) of the content of b relative to a: cross-correlation of the flattened frames,
    the peak refined with a quadratic over 5 x 5 points. For frames at different defocus: only the coarse contrast,
    which has the same sign in both, is kept. quality: also the peak height over the noise of the map."""
    n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))

    def prep(z):
        z = z / ndi.gaussian_filter(z, background_nm / px_nm) - 1.0
        return np.fft.fft2((z - z.mean()) * w)
    q = np.fft.fftfreq(n, px_nm)
    F = np.fft.ifft2(prep(b) * np.conj(prep(a)) * np.exp(-4 * (np.pi * low_pass_nm) ** 2 * (q[:, None] ** 2 + q[None] ** 2))).real
    j, i = np.unravel_index(np.argmax(F), F.shape)
    v, u = np.mgrid[-2:3, -2:3]
    Z = F[(j + v) % n, (i + u) % n].ravel()
    u, v = u.ravel(), v.ravel()
    c = np.linalg.lstsq(np.column_stack([np.ones(25), u, v, u * u, v * v, u * v]), Z, rcond=None)[0]
    du, dv = np.linalg.solve([[2 * c[3], c[5]], [c[5], 2 * c[4]]], [-c[1], -c[2]])
    d = np.array([i + du, j + dv])
    d = np.where(d > n / 2, d - n, d) * px_nm
    return (d, float(F[j, i] / F.std())) if quality else d


def dark_centres(a, px_nm, window_nm=10.0, k=5.0):
    """Sub-pixel centres (nm; x, y) of small dark particles: local minima deeper than k sigma, centre of mass around."""
    g = 1.0 - ndi.gaussian_filter(a, 1.0) / ndi.gaussian_filter(a, 25.0 / px_nm)
    top = (g == ndi.maximum_filter(g, int(1.4 * window_nm / px_nm) | 1)) & (g > k * 1.4826 * np.median(np.abs(g)))
    h = max(2, int(round(window_nm / 2 / px_nm)))
    v, u = np.mgrid[-h:h + 1, -h:h + 1]
    out = []
    for y, x in np.argwhere(top):
        if min(x, y) >= h and max(x, y) < a.shape[0] - h:
            w = np.clip(g[y - h:y + h + 1, x - h:x + h + 1], 0, None) * (np.hypot(u, v) <= h)
            out.append((x + (w * u).sum() / w.sum(), y + (w * v).sum() / w.sum()))
    return np.array(out).reshape(-1, 2) * px_nm


def particle_shift(a, b, px_nm, reach_nm=6.0, least=8):
    """Shift (nm) between two frames at different defocus: the median over the particles, matched after a coarse
    correlation. The fringes along a film edge move with defocus and pull a plain correlation; round particles do not."""
    from scipy.spatial import cKDTree
    s = image_shift(a, b, px_nm)
    A, B = dark_centres(a, px_nm), dark_centres(b, px_nm)
    if len(A) < least or len(B) < least:
        return s
    d, i = cKDTree(B).query(A + s)
    ok = d < reach_nm
    return np.median(B[i[ok]] - A[ok], axis=0) if ok.sum() >= least else s


def dark_blobs(a, px_nm, smooth_nm=2.0, k=6.0, min_area_nm2=4.0):
    """Centres (pixels, x then y) of the dark blobs of a frame: smoothed, background removed, below -k robust sigma.
    For small particles imaged a few micrometres under focus (dark disc, bright Fresnel ring)."""
    g = ndi.gaussian_filter(a, smooth_nm / px_nm) - ndi.gaussian_filter(a, 15.0 / px_nm)
    sd = 1.4826 * np.median(np.abs(g - np.median(g)))
    lab, n = ndi.label(g < -k * sd)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(lab), lab, idx) * px_nm ** 2
    cm = np.array(ndi.center_of_mass(np.ones_like(lab), lab, idx))
    return cm[area >= min_area_nm2][:, ::-1]


def load_sibling(name):
    """Another skill of the same folder, as a module (skills call each other this way)."""
    import importlib.util
    import os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location("skill_" + name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
