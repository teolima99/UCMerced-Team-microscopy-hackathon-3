"""Height map of tin balls from one sharp image: find the circles, then place a full sphere on the flat carbon for each circle.

The focus stack alone cannot give 100 nm of height with 4 um of depth of field. The outline can: a ball of radius r that rests on the
carbon has its top at 2 r, so a lateral measurement (12 nm pixels) becomes a height."""
import fast
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter, map_coordinates, shift
from scipy.optimize import least_squares


def register(frames, ref):
    """Shift every frame onto frame `ref` (the specimen drifts between frames), by phase correlation of the fine detail."""
    def f(a):
        a = a.astype(float)
        return np.fft.rfft2(gaussian_filter(a, 1) - gaussian_filter(a, 4))
    Fs = fast.each(f, frames)

    def one(k):
        a, c = frames[k], np.fft.irfft2(Fs[ref] * np.conj(Fs[k]), s=frames[k].shape)
        c = gaussian_filter(np.roll(c, (20, 20), (0, 1))[:41, :41], 0.7)
        i, j = np.unravel_index(np.argmax(c), c.shape)
        i, j = np.clip(i, 1, 39), np.clip(j, 1, 39)
        par = lambda m, o, p: 0.5 * (m - p) / (m - 2 * o + p - 1e-12)
        d = (i - 20 + par(c[i - 1, j], c[i, j], c[i + 1, j]), j - 20 + par(c[i, j - 1], c[i, j], c[i, j + 1]))
        return shift(a.astype(np.float32), d, order=1, mode="nearest")
    return np.array(fast.each(one, range(len(frames))))


def ring(r, w):
    n = int(np.ceil(r + w)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    d = np.hypot(x, y)
    a = np.clip(r - d + 0.5, 0, 1) * np.clip(d - r + w + 0.5, 0, 1)
    b = np.clip(d - r + 0.5, 0, 1) * np.clip(r + w - d + 0.5, 0, 1)
    return a / a.sum(), b / b.sum()


def detect(img, seen, rmin, rmax, min_contrast):
    """Candidate circles (x, y, r, contrast): bright rim inside, dark carbon outside, judged only where `seen` (not behind a larger ball).
    Pyramid, so that kernels stay small."""
    out, scale, im, m = [], 1.0, img * seen.astype(float), seen.astype(float)
    while True:
        radii = np.geomspace(2.2 if scale == 1 else 7, 19, 32 if scale == 1 else 15)
        radii = radii[(radii * scale > rmin * 0.75)] if 19 * scale > rmin else radii[:0]
        p = 22
        P, M = np.pad(im, p).astype(np.float32), np.pad(m, p).astype(np.float32)
        size = [next_fast_len(n + p, real=True) for n in P.shape]
        FP, FM = fast.each(lambda v: rfft2(v, size), (P, M))

        def one(r):
            a, b = ring(r, 1.5)
            n = len(a) // 2
            pa, pb, ma, mb = (irfft2(F * K, size)[n:n + P.shape[0], n:n + P.shape[1]] for F in (FP, FM) for K in (rfft2(a.astype(np.float32), size), rfft2(b.astype(np.float32), size)))
            q = pa / np.maximum(ma, .05) - pb / np.maximum(mb, .05)
            q[(ma < 0.2) | (mb < 0.2) | (ma * r * scale < 1.5)] = 0
            return q * np.minimum(1, 0.5 + ma)
        resp = np.array(fast.each(one, radii), np.float32) if len(radii) else np.zeros((1, 1, 1), np.float32)
        k, i, j = np.array(fast.peaks(resp, float(min_contrast), (2, 1, 1)), int).reshape(-1, 3).T
        ok = ((k > 0) | (scale == 1)) & (k < len(resp) - 1)
        k, i, j = k[ok], i[ok], j[ok]
        out += list(zip((j - p + 0.5) * scale - 0.5, (i - p + 0.5) * scale - 0.5, radii[k] * scale, resp[k, i, j]))
        if 15 * scale > rmax:
            return np.array(out)
        h, w = (s // 2 * 2 for s in im.shape)
        im, m = (v[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3)) for v in (im, m))
        scale *= 2


def refine(img, seen, x, y, r):
    """Outline with sub-pixel accuracy: steepest fall of the brightness along each radius, then a robust circle."""
    for it, half in enumerate((max(3.0, 0.12 * r), max(2.5, 0.03 * r))):
        n = int(np.clip(2 * np.pi * r / 1.5, 24, 1500))
        t = np.arange(n) * 2 * np.pi / n
        q = np.arange(-half, half + 0.01, 0.5)
        X, Y = x + np.outer(np.cos(t), r + q), y + np.outer(np.sin(t), r + q)
        inside = ((X > 1) & (Y > 1) & (X < img.shape[1] - 2) & (Y < img.shape[0] - 2)).all(1)
        inside &= map_coordinates(seen.astype(np.uint8), [Y, X], order=0, mode="nearest").all(1)
        if inside.sum() < 12:
            return None
        prof = map_coordinates(img, [Y, X], order=1, mode="nearest")
        prof = gaussian_filter(prof, (2 if r > 20 else 1, 1.5))
        g = -np.gradient(prof, axis=1)
        k = np.argmax(g, 1)
        good = inside & (g[np.arange(n), k] > 0.35 * np.median(g[inside].max(1))) & (k > 0) & (k < len(q) - 1)
        if good.sum() < 10:
            return None
        rr, tt = (r + q[k])[good], t[good]
        px, py = x + rr * np.cos(tt), y + rr * np.sin(tt)
        s = least_squares(lambda v: np.hypot(px - v[0], py - v[1]) - v[2], (x, y, r), loss="soft_l1", f_scale=0.5).x
        if np.hypot(s[0] - x, s[1] - y) > 0.3 * r + 2 or abs(s[2] - r) > 0.3 * r + 2:
            return None
        x, y, r = s
    return x, y, r


def halo(r_um):
    """The steepest fall of the bright rim lies outside the true outline by this much (um); measured on practice seeds 3 and 4."""
    return 0.014 if r_um > 0.5 else 0.005


def find_balls(frames, focus_um, pixel_um, wide=None, min_contrast=0.32):
    """Circles (x, y, r in pixels). `focus_um`: height at which each (registered) frame is focused. The last frame sees the carbon.
    `wide`: a frame with twice the field, for the large balls that the border cuts."""
    base = frames[-1]
    ground = np.median(base[base < np.median(base)])
    rim = np.percentile(gaussian_filter(base, 1), 98) - ground
    soft, seen = gaussian_filter(base, 0.5), np.ones(base.shape, bool)
    balls, B = [], np.zeros((0, 3))
    big = 0.3 / pixel_um                                       # larger balls first: they hide parts of the small ones
    for rmin, rmax in ((big, 4.3 / pixel_um), (big / 4, big), (0, big / 4)):
        c = detect(soft, seen, rmin, rmax, min_contrast * rim)
        c = c[c[:, 2] >= rmin]
        for x, y, r, q in c[np.argsort(-c[:, 3] * np.sqrt(c[:, 2]))]:
            if r > 8:                                         # outline measured where it is sharp: the frame focused at height r
                f = refine(frames[int(np.argmin(np.abs(focus_um - r * pixel_um)))], seen, x, y, r)
                if f is None:
                    continue
                x, y, r = f
            if balls:
                d = np.hypot(B[:, 0] - x, B[:, 1] - y)
                if np.any(d + 0.6 * r < B[:, 2]) or np.any(d < 0.5 * np.maximum(B[:, 2], r)):
                    continue                                   # inside an accepted ball, or the same ball again
            balls.append((x, y, r - halo(r * pixel_um) / pixel_um))
            B = np.vstack([B, balls[-1]])
        seen = spheres_height([(x, y, r + 2.5) for x, y, r in balls], base.shape, 1.0) == 0
    if wide is not None:
        w = wide.astype(np.float32)
        H, W = w.shape
        all_seen = np.ones(w.shape, bool)
        for x, y, r, q in detect(gaussian_filter(w, 0.5), all_seen, 0.2 / pixel_um, 2.2 / pixel_um, min_contrast * rim):
            f = refine(w, all_seen, x, y, r) if r >= 0.2 / pixel_um else None
            if f is None:
                continue
            x, y, r = 2 * f[0] - W / 2 + 0.5, 2 * f[1] - H / 2 + 0.5, 2 * f[2]      # same centre, pixels twice as large
            gap = np.hypot(max(0 - x, 0, x - W + 1), max(0 - y, 0, y - H + 1))
            inside = 0 < x < W and 0 < y < H
            B = np.array(balls)
            d = np.hypot(B[:, 0] - x, B[:, 1] - y)
            same = (d < 0.5 * np.maximum(B[:, 2], r)) | (d + 0.6 * r < B[:, 2])
            if not inside and gap < r and not same.any():
                balls.append((x, y, r - halo(r * pixel_um) / pixel_um))
    return np.array(balls)


def spheres_height(balls, shape, pixel_um):
    h = np.zeros(shape, np.float32)
    for x, y, r in balls:
        i0, i1 = max(0, int(y - r)), min(shape[0], int(y + r) + 2)
        j0, j1 = max(0, int(x - r)), min(shape[1], int(x + r) + 2)
        if i0 >= i1 or j0 >= j1:
            continue
        Y, X = np.mgrid[i0:i1, j0:j1]
        d2 = r * r - (X - x) ** 2 - (Y - y) ** 2
        z = np.where(d2 > 0, r + np.sqrt(np.maximum(d2, 0)), 0) * pixel_um
        h[i0:i1, j0:j1] = np.maximum(h[i0:i1, j0:j1], z)
    return h
