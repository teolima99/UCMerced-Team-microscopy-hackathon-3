"""Finding particles in an under-focus picture: compact dark objects, square outlines, long rods."""
import math

import numpy as np
from scipy import ndimage as ndi


def flatten(img, px_nm):
    """Picture divided by its slow background, in units of its own noise."""
    flat = img / np.maximum(ndi.gaussian_filter(img, 60.0 / px_nm), 1e-6)
    return flat


def squares(img, px_nm, sizes_nm, n_best=30, line_nm=None, step_deg=7.5):
    """Square outlines (cubes lying on a face): under focus every edge is a dark line inside and a bright line outside. One
    map per edge direction (edge of a given length, signed), then for each centre, size and angle the weakest of the
    four edges: a carbon strand has two parallel edges, never four. Returns dicts x, y (nm from the frame centre, x
    right, y down), size, angle, contrast (weakest edge in units of the noise of the edge maps)."""
    n = img.shape[0]
    f = flatten(img, px_nm)
    w = max(1.0, (line_nm or 2.5) / px_nm)                              # half width of the edge profile
    L = 0.6 * min(sizes_nm) / px_nm                                     # edge length that is looked at
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")
    F = np.fft.rfft2(np.clip(f - f.mean(), -6 * f.std(), 6 * f.std()))
    angs = np.arange(0, 360, step_deg)
    E = []
    for a in np.radians(angs):
        u, v = fx * math.cos(a) + fy * math.sin(a), -fx * math.sin(a) + fy * math.cos(a)      # across and along the edge
        k = 2j * math.pi * u * w * np.exp(-2 * (math.pi * u * w) ** 2) * np.sinc(v * L) * np.exp(-2 * (math.pi * v * 0.3 * w) ** 2)
        e = np.fft.irfft2(F * k, (n, n))                                   # > 0: dark inside (towards -normal), bright outside
        E.append(e)
    sig = 1.4826 * np.median(np.abs(E[0][::4, ::4]))
    for e in E[::8]:
        sig = min(sig, 1.4826 * np.median(np.abs(e[::4, ::4])))
    q = len(angs) // 4
    best, size, ang = np.full((n, n), -1.0), np.zeros((n, n)), np.zeros((n, n))
    for s in sizes_nm:
        h = s / 2 / px_nm
        for i in range(q):
            m = None
            for k in range(4):
                a = math.radians(angs[i + k * q])
                dy, dx = int(round(h * math.sin(a))), int(round(h * math.cos(a)))
                e = np.roll(E[i + k * q], (-dy, -dx), (0, 1))
                m = e if m is None else np.minimum(m, e)
            k = m > best
            best[k], size[k], ang[k] = m[k], s, angs[i]
    b = int(1.5 * max(sizes_nm) / px_nm / 2) + 2
    best[:b] = best[-b:] = -1
    best[:, :b] = best[:, -b:] = -1
    out = []
    r = 0.7 * min(sizes_nm) / px_nm
    mx = ndi.maximum_filter(best, size=2 * int(r) + 1)
    ys, xs = np.nonzero((best == mx) & (best > 4 * sig))
    for j in np.argsort(-best[ys, xs]):
        y, x = ys[j], xs[j]
        if any(math.hypot(x - q["px"][0], y - q["px"][1]) < 0.75 * q["size"] / px_nm for q in out):
            continue                                                       # a part of a better one
        if len(out) == n_best:
            break
        out.append(dict(x=(x - (n - 1) / 2) * px_nm, y=(y - (n - 1) / 2) * px_nm, size=float(size[y, x]),
                        contrast=float(best[y, x] / sig), angle=float(ang[y, x]), px=(x, y)))
    return out


def compact(img, px_nm, size_nm, n_best=40):
    """Dark compact objects: x, y (nm from the frame centre), size (diameter of a disc of the same area), contrast."""
    n = img.shape[0]
    f = flatten(img, px_nm)
    s = max(1.0, 1.0 / px_nm)
    g = ndi.gaussian_filter(f, s)
    sig = 1.4826 * np.median(np.abs(g - np.median(g)))
    mk = ndi.binary_fill_holes(g < np.median(g) - 5 * sig)
    lab, k = ndi.label(mk)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        h, w = m.shape
        d = math.sqrt(4 * m.sum() / math.pi) * px_nm
        if not size_nm[0] <= d <= size_nm[1] or max(h, w) > 1.6 * min(h, w) or m.sum() < 0.35 * h * w:
            continue
        cy, cx = ndi.center_of_mass(m)
        out.append(dict(x=(sl[1].start + cx - (n - 1) / 2) * px_nm, y=(sl[0].start + cy - (n - 1) / 2) * px_nm, size=d,
                        contrast=float((np.median(g) - g[sl][m].mean()) / sig)))
    return sorted(out, key=lambda q: -q["contrast"] * min(q["size"], 12.0))[:n_best]


def rods(img, px_nm, width_nm, length_nm):
    """Long straight dark objects that lie wholly in the frame: x, y of the middle, size (width), length, angle (rad)."""
    n = img.shape[0]
    f = flatten(img, px_nm)
    g = ndi.gaussian_filter(f, 1.0)
    med = np.median(g)
    sig = 1.4826 * np.median(np.abs(g - med))
    lab, k = ndi.label(ndi.binary_closing(g < med - 4 * sig, iterations=2))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * px_nm < 0.6 * length_nm[0]:
            continue
        if sl[0].start < 3 or sl[1].start < 3 or sl[0].stop > n - 3 or sl[1].stop > n - 3:
            continue
        m = ndi.binary_fill_holes(lab[sl] == i)
        y, x = np.nonzero(m)
        c = np.array([x.mean(), y.mean()])
        w, v = np.linalg.eigh(np.cov(np.stack([x, y])))
        a = v[:, 1]
        along, across = (np.stack([x, y], 1) - c) @ a, (np.stack([x, y], 1) - c) @ v[:, 0]
        length, width = along.max() - along.min() + 1, len(x) / (along.max() - along.min() + 1)
        if not (length_nm[0] <= length * px_nm <= length_nm[1] and width_nm[0] <= width * px_nm <= width_nm[1]):
            continue
        if np.ptp(across) > 2.0 * width + 4:                               # bent, branched, or two that cross
            continue
        mid = c + a * 0.5 * (along.max() + along.min()) + (sl[1].start, sl[0].start)
        out.append(dict(x=(mid[0] - (n - 1) / 2) * px_nm, y=(mid[1] - (n - 1) / 2) * px_nm, size=width * px_nm, length=length * px_nm,
                        angle=math.atan2(a[1], a[0]), contrast=float((med - f[sl][m].mean()) / sig)))
    return sorted(out, key=lambda q: math.hypot(q["x"], q["y"]))
