
import math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, filters
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": ("Finds particles of a given size (volume-equivalent diameter) and aspect class within 3 um of "
                    "the start view. One 4096 px frame at 8300x (1.75 nm px, 7.1 um field) with strong defocus "
                    "(-8 um, Fresnel contrast), registered to a 1024 px reference at the start magnification so "
                    "positions are in the frame stage readout + image position. Dark blobs by hysteresis threshold, "
                    "rods vs compact by elongation, size from projected area."),
    "parameters": {"size_nm": "[min, max] equivalent diameter in nm",
                   "aspect": "[min, max] aspect ratio (1-1.6 round, 3-50 needles)"},
}

ROT = math.radians(-6.25)     # image rotation (image rows/cols -> specimen x/y), same at 20 kx and 8300x
SCALE = 0.9985                # true pixel / calibrated pixel
DEFOCUS_STEP = -8e-6
LOW_MAG = 8300
ELTHR = 2.0


def _hp(d):
    n = d.shape[0]
    k = max(1, n // 256)
    bg = ndi.median_filter(d[::k, ::k], size=15)
    bg = ndi.zoom(bg, n / bg.shape[0], order=1)[:n, :n]
    return d / np.maximum(bg, 1) - 1


def _acq(m, n, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
    return np.asarray(img.data, dtype=float), img.metadata.binary_result.pixel_size.x * 1e9


def _covered(d):
    n = d.shape[0]
    s = n // 16
    c = np.median(d[n // 2 - s:n // 2 + s, n // 2 - s:n // 2 + s])
    corners = [np.median(d[:s, :s]), np.median(d[:s, -s:]), np.median(d[-s:, :s]), np.median(d[-s:, -s:])]
    return c > 0 and min(corners) > 0.75 * c


def _acquire(m):
    o = m.optics
    i0 = o.intensity
    f = o.focusing.tem
    df0 = f.defocus
    mags = list(o.magnification.available_values)
    mag0 = o.magnification.value
    st = m.specimen.stage.position
    sx, sy = st.x * 1e9, st.y * 1e9
    try:
        di = 0.3
        o.intensity = i0 + di
        d20, px20 = _acq(m, 1024, 1.0)
        f.defocus = df0 + DEFOCUS_STEP
        o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / LOW_MAG)))
        d83, px83 = _acq(m, 4096, 2.0)
        tries = 0
        while not _covered(d83) and tries < 2:
            di += 0.15
            tries += 1
            o.intensity = i0 + di
            d83, px83 = _acq(m, 4096, 2.0)
    finally:
        try:
            f.defocus = df0
            o.magnification.value = mag0
            o.intensity = i0
        except Exception:
            pass
    return d20, px20, d83, px83, sx, sy


def _detect(d20, px20, d83, px83):
    n = d83.shape[0]
    r83 = _hp(d83)
    r20 = _hp(d20)
    z = px20 / px83
    sg = 2.0
    A = np.clip(ndi.zoom(ndi.gaussian_filter(r20, sg), z, order=1), -0.5, 0.5)
    na = A.shape[0]
    c0 = (n - na) // 2
    B = np.clip(ndi.gaussian_filter(r83, sg * z), -0.5, 0.5)[c0:c0 + na, c0:c0 + na]
    try:
        sh, _, _ = phase_cross_correlation(B, A, upsample_factor=20, normalization=None)
    except TypeError:
        sh, _, _ = phase_cross_correlation(B, A, upsample_factor=20)
    if np.hypot(*sh) > 0.2 * na:
        sh = np.zeros(2)
    cen20 = np.array([c0 + (na - 1) / 2.0] * 2) + sh
    rs = ndi.gaussian_filter(r83, 1.0)
    ns = 1.4826 * np.median(np.abs(rs - np.median(rs)))
    mask = filters.apply_hysteresis_threshold(-rs / ns, 3.0, 6.0)
    mask = ndi.binary_fill_holes(morphology.binary_closing(mask, morphology.disk(1)))
    c, s = math.cos(ROT), math.sin(ROT)
    p = px83 * SCALE
    dets = []
    for q in measure.regionprops(measure.label(mask)):
        if q.area < 6:
            continue
        di, dj = (q.centroid[0] - cen20[0]) * p, (q.centroid[1] - cen20[1]) * p
        el = q.major_axis_length / max(q.minor_axis_length, 1.0)
        da = math.sqrt(4 * q.area / math.pi) * px83
        dets.append((c * di - s * dj, s * di + c * dj, da, el))
    return dets, sh


def _select(dets, size, aspect, sx, sy, half=3000.0):
    lo, hi = float(size[0]), float(size[1])
    alo, ahi = float(aspect[0]), float(aspect[1])
    want_rod = ahi >= ELTHR + 0.5
    want_cmp = alo < ELTHR
    out = []
    for x, y, da, el in dets:
        rod = el >= ELTHR
        if (rod and not want_rod) or (not rod and not want_cmp):
            continue
        eq = da / 1.165 if rod else math.sqrt(max(da * da - 23.0, 1.0))
        if lo <= eq <= hi and abs(x) <= half and abs(y) <= half:
            out.append([sx + x, sy + y])
    return out


def run(microscope, **params):
    size = params.get("size_nm", [10, 30])
    aspect = params.get("aspect", [1.0, 1.6])
    d20, px20, d83, px83, sx, sy = _acquire(microscope)
    dets, sh = _detect(d20, px20, d83, px83)
    pos = _select(dets, size, aspect, sx, sy)
    print("detections", len(dets), "selected", len(pos), "reg shift px", [round(float(v), 2) for v in sh])
    return {"positions_nm": pos}
