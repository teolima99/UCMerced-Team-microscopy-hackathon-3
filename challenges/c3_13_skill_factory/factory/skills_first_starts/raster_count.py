import math, time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Counts particles in region_nm. Stage stays put; at 46 kx the objective is set to a strong "
                        "underfocus (contrast-minimum scan, then -2.2 um) so the Au particles show as dark blobs; the "
                        "view is moved by a calibrated image shift over a 2x2 tile grid; blobs are detected per tile, "
                        "mapped into the frame, de-duplicated by tile ownership and counted inside the region.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm (stage readout frame)"}}

TH = math.radians(6.15)   # image axes vs specimen axes (reflection + rotation), measured on the twin
K_DEFAULT = np.array([[-168.7, -124.0], [124.0, -168.7]]) * 1e6   # nm of view shift per m of image shift


def _minv(ps):
    return ps * np.array([[math.sin(TH), math.cos(TH)], [math.cos(TH), -math.sin(TH)]])


def _acq(m, n=1024, t=1.0):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    img = np.asarray(im.data, dtype=float)
    ps = im.metadata.binary_result.pixel_size.x * 1e9
    return img, ps


def _filt(img):
    r = img / np.maximum(ndi.gaussian_filter(img, 20), 1e-9) - 1
    return -ndi.gaussian_filter(r, 1.5)


def _xc(a, b):
    N0, N1 = a.shape
    F = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    i, j = np.unravel_index(F.argmax(), F.shape)

    def sp(c, l, r):
        den = l - 2 * c + r
        return (l - r) / (2 * den) if den != 0 else 0.0
    di = sp(F[i, j], F[i - 1, j], F[(i + 1) % N0, j])
    dj = sp(F[i, j], F[i, j - 1], F[i, (j + 1) % N1])
    i = i - N0 if i > N0 // 2 else i
    j = j - N1 if j > N1 // 2 else j
    return np.array([j + dj, i + di]), F.max() / F.std()


def _set_intensity(m):
    o = m.optics
    best = None
    for it in [0.52, 0.54, 0.56, 0.6, 0.65, 0.7, 0.5]:
        o.intensity = it
        img, _ = _acq(m, 256, 0.2)
        sm = ndi.gaussian_filter(img, 6)[16:-16, 16:-16]
        u = sm.min() / max(sm.max(), 1e-9)
        if best is None or u > best[1]:
            best = (it, u)
        if u > 0.9:
            return it, u
    o.intensity = best[0]
    return best


def _underfocus(m):
    f = m.optics.focusing.tem
    F = f.defocus
    ds = np.arange(4500.0, -4501.0, -750.0)
    cs = []
    for d in ds:
        f.defocus = F + d * 1e-9
        s, _ = _acq(m, 512, 1.0)
        s = s / np.maximum(ndi.gaussian_filter(s, 10), 1e-9) - 1
        cs.append(ndi.gaussian_filter(s, 1).std())
    cs = np.array(cs)
    i = int(np.argmin(cs))
    lo, hi = max(0, i - 2), min(len(ds), i + 3)
    v = ds[i]
    try:
        pf = np.polyfit(ds[lo:hi], cs[lo:hi], 2)
        if pf[0] > 0:
            vv = -pf[1] / (2 * pf[0])
            if abs(vv - ds[i]) < 750:
                v = vv
    except Exception:
        pass
    f.defocus = F + (v - 2200.0) * 1e-9
    return v


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    o = m.optics
    x0, y0, x1, y1 = [float(v) for v in params["region_nm"]]
    p = m.specimen.stage.position
    S0 = np.array([p.x * 1e9, p.y * 1e9])
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 46000.0)))
    o.deflectors.image_shift = Point(0.0, 0.0)
    it, u = _set_intensity(m)
    v = _underfocus(m)
    print("intensity", it, "uniformity", round(u, 3), "contrast-min at rel nm", round(v))
    img, ps = _acq(m)
    f0 = _filt(img)
    a = 3e-6
    K = np.zeros((2, 2))
    for k, vv in enumerate([(a, 0.0), (0.0, a)]):
        o.deflectors.image_shift = Point(*vv)
        im1, _ = _acq(m)
        d, q = _xc(_filt(im1), f0)
        K[:, k] = -(_minv(ps) @ d) / a
    dev = np.abs(K - K_DEFAULT).max() / np.abs(K_DEFAULT).max()
    print("K nm/um", np.round(K * 1e-6, 2).tolist(), "dev", round(dev, 4))
    if not dev < 0.05:
        K = K_DEFAULT
    Ki = np.linalg.inv(K)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 4, (y1 - y0) / 4
    tiles = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx - hx, cy + hy), (cx + hx, cy + hy)]
    dets = []
    for ti, T in enumerate(tiles):
        o.deflectors.image_shift = Point(*(Ki @ (np.array(T) - S0)))
        img, ps = _acq(m)
        f = _filt(img)
        mad = 1.4826 * np.median(np.abs(f - np.median(f)))
        lab, n = ndi.label(f > 7 * mad)
        if n == 0:
            continue
        cm = np.array(ndi.center_of_mass(f, lab, range(1, n + 1))).reshape(-1, 2)
        h, w = f.shape
        q = np.c_[cm[:, 1] - (w - 1) / 2, cm[:, 0] - (h - 1) / 2]
        P = np.array(T) + (_minv(ps) @ q.T).T
        for pp in P:
            dets.append((ti, pp[0], pp[1]))
    o.deflectors.image_shift = Point(0.0, 0.0)
    count = 0
    if dets:
        dets = np.array(dets)
        tc = np.array(tiles)
        own = np.argmin(((dets[:, None, 1:] - tc[None]) ** 2).sum(2), 1) == dets[:, 0]
        D = dets[own][:, 1:]
        inr = (D[:, 0] >= x0) & (D[:, 0] < x1) & (D[:, 1] >= y0) & (D[:, 1] < y1)
        count = int(inr.sum())
    print("count", count, "time", round(time.time() - t0, 1))
    return {"count": count}
