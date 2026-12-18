"""Image registration and the preparation of a nano-beam diffraction pattern."""
import math

import numpy as np
from scipy import ndimage as ndi


def frame_shift(a, b, max_shift=None, expect=(0.0, 0.0)):
    """Movement (x, y in pixels) of the content of frame b relative to frame a: cross-correlation of the
    band-passed frames (2 to 12 px), the peak searched within max_shift of the expected movement."""
    def prep(u):
        u = u / max(float(u.mean()), 1e-9)
        u = ndi.gaussian_filter(u, 2.0) - ndi.gaussian_filter(u, 12.0)
        w = np.hanning(u.shape[0])
        return u * np.outer(w, w)
    A, B = np.fft.fft2(prep(a)), np.fft.fft2(prep(b))
    c = np.fft.fftshift(np.fft.ifft2(B * np.conj(A)).real)
    n = c.shape[0]
    if max_shift is not None:
        yy, xx = np.indices(c.shape)
        c = np.where(np.hypot(xx - n // 2 - expect[0], yy - n // 2 - expect[1]) <= max_shift, c, -np.inf)
    i, j = np.unravel_index(np.argmax(c), c.shape)

    def sub(m1, m0, p1):                                   # parabola through three points: sub-pixel peak
        d = m1 - 2 * m0 + p1
        return 0.0 if (not np.isfinite(d)) or d == 0 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))
    dj = sub(c[i, (j - 1) % n], c[i, j], c[i, (j + 1) % n])
    di = sub(c[(i - 1) % n, j], c[i, j], c[(i + 1) % n, j])
    return np.array([j - n // 2 + dj, i - n // 2 + di], float)


# --------------------------------------------------------------------------------------------- diffraction

def pattern_geometry(P):
    """Centre (x, y px) and radius (px) of the transmitted disc: the brightest connected area."""
    sm = ndi.gaussian_filter(P.astype(float), 2.0)
    mk = sm > 0.5 * sm.max()
    lab, k = ndi.label(mk)
    if k > 1:
        sizes = ndi.sum(mk, lab, range(1, k + 1))
        mk = lab == (1 + int(np.argmax(sizes)))
    cy, cx = ndi.center_of_mass(mk)
    return np.array([cx, cy]), math.sqrt(mk.sum() / math.pi)


def spot_map(P, centre, r_disc):
    """Pattern minus its radial background (support halo, tails of the central disc), summed over a spot disc."""
    n = P.shape[0]
    yy, xx = np.indices(P.shape)
    rr = np.hypot(xx - centre[0], yy - centre[1])
    ri = np.minimum(rr.astype(int), n)
    prof = np.array([np.median(P[ri == k]) if np.any(ri == k) else 0.0 for k in range(n + 1)])
    prof = ndi.median_filter(prof, 5)
    D = P - prof[ri]
    k = int(math.ceil(r_disc)) + 1
    ky, kx = np.indices((2 * k + 1, 2 * k + 1)) - k
    ker = (np.hypot(kx, ky) <= r_disc + 0.5).astype(float)
    S = ndi.convolve(D, ker, mode="constant")
    noise = 1.4826 * np.median(np.abs(S - np.median(S)))
    return S, noise, rr


def _sample(S, centre, pos_px):
    xy = centre[None, :] + pos_px
    return ndi.map_coordinates(S, [xy[:, 1], xy[:, 0]], order=1, mode="constant", cval=0.0)
