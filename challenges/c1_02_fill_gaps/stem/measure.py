"""What a microscopist reads from the image: atom columns, lattice, half vacancies, isolated atoms, particle outline."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def spots(a, px):
    """Brightness of atom-sized spots: blur of 40 pm minus blur of 110 pm."""
    return ndi.gaussian_filter(a, 40 / px) - ndi.gaussian_filter(a, 110 / px)


def refine(g, p, px):
    """Sub-pixel maximum: parabola through the spot image within 40 pm."""
    r = max(1, int(round(40 / px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    s = np.hypot(yy, xx) <= r + .01
    yy, xx = yy[s], xx[s]
    P = np.linalg.pinv(np.stack([np.ones(s.sum()), yy, xx, yy ** 2, xx ** 2, yy * xx], 1))
    i = np.clip(p[:, 0, None] + yy, 0, g.shape[0] - 1), np.clip(p[:, 1, None] + xx, 0, g.shape[1] - 1)
    _, b, c, d, e, f = P @ g[i].T
    D = 4 * d * e - f * f
    ok = (D > 0) & (d < 0)
    dy = np.where(ok, (-2 * e * b + f * c) / np.where(ok, D, 1), 0).clip(-r, r)
    dx = np.where(ok, (-2 * d * c + f * b) / np.where(ok, D, 1), 0).clip(-r, r)
    return p + np.stack([dy, dx], 1)


def peaks(g, px, level):
    n = 2 * max(1, int(round(50 / px))) + 1
    p = np.argwhere((g == ndi.maximum_filter(g, n)) & (g > level))
    b = int(np.ceil(100 / px))
    return p[((p >= b) & (p < np.array(g.shape) - b)).all(1)]


def spot_noise(var, px, n=129):
    """Spread that pixel noise of variance `var` leaves in the spot image."""
    d = np.zeros((n, n)); d[n // 2, n // 2] = 1
    return float(np.sqrt(var * (spots(d, px) ** 2).sum()))


def columns(a, px, kind="lattice", level=0.):
    """Positions (pixels) and heights. Lattice: higher than `level` (2.5 times the noise of the full scan) and than 0.35 of the
    typical column nearby. Atoms: above a fixed level (6 times the spread of the reference image, given back for later use)."""
    g = spots(a, px)
    if kind == "atoms":
        if not level:
            level = 6 * 1.4826 * np.median(np.abs(g - np.median(g)))
        p = peaks(g, px, level)
        return refine(g, p, px), g[tuple(p.T)], level
    p = peaks(g, px, level)
    if len(p) < 10:
        return p.astype(float), g[tuple(p.T)], level
    h = g[tuple(p.T)]
    t = cKDTree(p)
    _, i = t.query(p, k=min(25, len(p)))
    typical = np.maximum(np.percentile(h[i], 80, axis=1), 0.25 * np.percentile(h, 90))
    k = h > 0.35 * typical
    return refine(g, p[k], px), h[k], level


def match(ref, got, px, r=60):
    """One-to-one pairs closer than r pm. Returns indices and distances in pm."""
    if len(ref) == 0 or len(got) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    d, j = cKDTree(got).query(ref)
    _, i = cKDTree(ref).query(got)
    k = (i[j] == np.arange(len(ref))) & (d * px < r)
    return np.flatnonzero(k), j[k], d[k] * px


def acf(a, px):
    g = spots(a, px)
    g = g / np.sqrt(ndi.gaussian_filter(g ** 2, 300 / px) + 1e-6)
    n = 2 * g.shape[0]
    c = np.fft.ifft2(np.abs(np.fft.fft2(g - g.mean(), (n, n))) ** 2).real
    w = np.fft.ifft2(np.abs(np.fft.fft2(np.ones_like(g), (n, n))) ** 2).real
    return np.fft.fftshift(c / np.maximum(w, g.size * .2)) / (c[0, 0] / g.size)


def lattice(a, px):
    """Two shortest repeat vectors (pixels) of the image, from its self-similarity; None if there is no clear lattice."""
    c = acf(a, px)
    o = np.array(c.shape) // 2
    p = np.argwhere((c == ndi.maximum_filter(c, 2 * max(1, int(round(60 / px))) + 1)) & (c > .05))
    v = p - o
    d = np.hypot(*v.T) * px
    k = (d > 120) & (d < 2000) & ((v[:, 0] > 0) | ((v[:, 0] == 0) & (v[:, 1] > 0)))
    p, v, d = p[k], v[k], d[k]
    if len(p) < 2:
        return None
    h = c[tuple(p.T)]
    g = h > .75 * h.max()
    p, v, d = p[g], v[g], d[g]
    i = np.argsort(d)
    for j in i[1:]:
        if abs(v[i[0], 0] * v[j, 1] - v[i[0], 1] * v[j, 0]) > .4 * np.hypot(*v[i[0]]) * np.hypot(*v[j]):
            return refine(c, p[[i[0], j]], px) - o
    return None


def repeat(a, px, vec, m=3):
    """Length (pm) of the repeat vectors read again on another image, m cells away; nan if the peak is gone."""
    c = acf(a, px)
    o = np.array(c.shape) // 2
    out = []
    for v in vec:
        e = np.full(2, np.nan)
        k = m
        while k * np.hypot(*v) > .45 * a.shape[0]:
            k -= 1
        q = np.round(o + k * v).astype(int)
        r = int(np.ceil(60 / px))
        w = c[q[0] - r:q[0] + r + 1, q[1] - r:q[1] + r + 1]
        j = np.array(np.unravel_index(w.argmax(), w.shape))
        if (j > 0).all() and (j < 2 * r).all() and w.max() > .03:
            e = (refine(c, (q - r + j)[None], px)[0] - o) / k
        out.append(e)
    return np.array(out)


def plant(a, px, rng, level=0.):
    """Dims 6 % of the columns by half of their height, far from each other. Returns the image and the sites."""
    p, h, _ = columns(a, px, level=level)
    m = 250 / px
    ok = ((p > m) & (p < np.array(a.shape) - m)).all(1)
    i = rng.permutation(np.flatnonzero(ok))
    take = []
    for j in i:
        if len(take) >= max(6, .06 * len(p)):
            break
        if all(np.hypot(*(p[j] - p[q])) * px > 700 for q in take):
            take.append(j)
    if not take:
        return a, p[:0]
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    s = 50 / px                                             # size of a column; the gain of `spots` on such a spot:
    gain = s ** 2 / (s ** 2 + (40 / px) ** 2) - s ** 2 / (s ** 2 + (110 / px) ** 2)
    b = a.copy()
    for j in take:
        b -= .5 * h[j] / gain * np.exp(-((yy - p[j, 0]) ** 2 + (xx - p[j, 1]) ** 2) / (2 * s ** 2))
    return b, p[take]


def dimness(a, px, sites, vec):
    """For each site: how much weaker (0 = not at all, 1 = gone) it is than the same site in the neighbouring cells."""
    g = spots(a, px)
    v, w = vec
    sh = np.array([v, -v, w, -w, v + w, -v - w, v - w, w - v])
    q = sites[:, None] + sh[None]
    ok = ((q >= 0) & (q <= np.array(a.shape) - 1)).all(2)
    val = ndi.map_coordinates(g, q.reshape(-1, 2).T, order=1, mode="nearest").reshape(ok.shape)
    val[~ok] = np.nan
    with np.errstate(all="ignore"):
        near = np.nanmedian(val, 1)
    here = ndi.map_coordinates(g, sites.T, order=1)
    d = 1 - here / np.where(near > 0, near, np.nan)
    d[ok.sum(1) < 5] = np.nan
    return d


def outline(a, px):
    """Particle against support: the side of the Otsu threshold after a blur of 60 pm."""
    from skimage.filters import threshold_otsu
    g = ndi.gaussian_filter(a, 60 / px)
    return g > threshold_otsu(g)
