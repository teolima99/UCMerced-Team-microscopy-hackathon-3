"""Our own random scenes: a crystal support with a particle on top, seen as round columns, with a known clean image and Poisson dose.
Nothing is taken from the challenge's images."""
import numpy as np

N = 128


def lattice(r, a):
    t = r.uniform(0, np.pi); g = np.radians(r.uniform(58, 122)); b = a * np.exp(r.uniform(-.35, .35))
    A = np.array([[a * np.cos(t), a * np.sin(t)], [b * np.cos(t + g), b * np.sin(t + g)]])
    i = np.stack(np.meshgrid(np.arange(-45, 46), np.arange(-45, 46)), -1).reshape(-1, 2)
    p = i @ A + r.uniform(0, N, 2)
    if r.random() < .3: p = np.r_[p, p + (A[0] + A[1]) * r.uniform(.35, .65)]
    return p[(p > -6).all(1) & (p < N + 6).all(1)]


def scene(r):
    """Columns (x, y, height, width), clean image (tallest column about 1), dose in counts at height 1."""
    t = r.choice([np.pi / 2, r.uniform(0, 2 * np.pi)]); n = np.array([np.cos(t), np.sin(t)]); c0 = r.uniform(.3, .8) * N
    side = lambda p: p @ n - (n @ [N / 2, N / 2]) - (c0 - N / 2)                              # > 0: inside the support
    kinds, w1, w2 = r.random(), r.uniform(1.3, 3.4), r.uniform(1.2, 3.0)
    S = lattice(r, w1 * r.uniform(3., 5.5)); rough = r.uniform(0, 5)
    S = S[side(S) > rough * r.random(len(S))]
    P = lattice(r, w2 * r.uniform(2.9, 5.)); m = np.array([N / 2, N / 2]) + n * (c0 - N / 2) - n * r.uniform(5, 25) + np.array([-n[1], n[0]]) * r.uniform(-30, 30)
    R, q = r.uniform(14, 38), r.uniform(0, 2 * np.pi); k = r.integers(4, 8)
    face = np.array([[np.cos(q + 2 * np.pi * i / k), np.sin(q + 2 * np.pi * i / k)] for i in range(k)])
    P = P[((P - m) @ face.T < R * r.uniform(.6, 1.1, k)).all(1)]
    if kinds < .08: P = P[:0]
    elif kinds < .16: S = S[:0]
    if r.random() < .6: P = P[side(P) < r.uniform(-2, 4)]                                    # the particle sits on the surface
    elif len(P) and len(S): S = S[((S[:, None] - P[None]) ** 2).sum(-1).min(1) > (1.6 * max(w1, w2)) ** 2]
    h1, h2 = 1., np.exp(r.uniform(np.log(.2), np.log(1.6)))
    def dress(p, h, w, depth):
        z = h * np.clip(.35 + depth / r.uniform(5, 40), 0, 1) * np.exp(r.uniform(0, .2) * r.standard_normal(len(p)))
        return np.c_[p + r.uniform(0, .4) * r.standard_normal(p.shape), z, w * np.exp(.05 * r.standard_normal(len(p)))]
    C = np.r_[dress(S, h1, w1, side(S)), dress(P, h2, w2, (R - np.abs((P - m) @ face.T).max(1) if len(P) else np.zeros(0)) + 3)]
    for _ in range(r.integers(0, 5)):                                                        # lone columns on the surface
        C = np.r_[C, [[*(np.array([N / 2, N / 2]) + n * (c0 - N / 2 - r.uniform(0, 8)) + np.array([-n[1], n[0]]) * r.uniform(-60, 60)), r.uniform(.15, .6), r.uniform(1.2, 3)]]]
    keep = []
    for i in np.argsort(-C[:, 2]):
        if all(((C[i, :2] - C[j, :2]) ** 2).sum() > (1.45 * (C[i, 3] + C[j, 3]) / 1.) ** 2 for j in keep): keep.append(i)
    C = C[keep] if keep else C[:0]
    g = np.arange(N); ex, ey = (np.exp(-(g[None] - C[:, [k]]) ** 2 / (2 * C[:, [3]] ** 2)) for k in (0, 1))
    I = np.einsum("k,ky,kx->yx", C[:, 2], ey, ex)
    yy, xx = np.mgrid[:N, :N]; d = xx * n[0] + yy * n[1] - n @ [N / 2, N / 2] - (c0 - N / 2)
    I = I + r.uniform(0, .5) * (r.random() < .5) / (1 + np.exp(-d / r.uniform(3, 12))) * np.clip(1 + d / r.uniform(60, 300), .2, 2)
    for _ in range(r.integers(0, 3)):
        c, s = r.uniform(0, N, 2), r.uniform(8, 30); I = I + r.uniform(0, .35) * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * s * s))
    I = I + r.uniform(0, .04)
    inside = (C[:, :2] > -.5).all(1) & (C[:, :2] < N - .5).all(1)
    return C[inside], I, np.exp(r.uniform(np.log(1.2), np.log(400)))


def measure(I, dose, r):
    """One noisy image: scan-line jitter, Poisson counts, detector noise with some correlation along the fast scan."""
    if r.random() < .4:
        s = r.uniform(0, .6) * r.standard_normal(N); x = np.arange(N); I = np.stack([np.interp(x + a, x, q) for a, q in zip(s, I)])
    y = r.poisson(np.maximum(I, 0) * dose) / dose
    e = r.uniform(0, .04) * r.standard_normal((N, N))
    if r.random() < .5: k = r.uniform(0, .7); e = e + k * np.roll(e, 1, 1); y = (1 - k / 2) * y + k / 2 * np.roll(y, 1, 1) if r.random() < .4 else y
    return y + e


def normalise(y):
    lo, hi = np.percentile(y, [1, 99]); return ((y - lo) / max(hi - lo, 1e-9)).astype(np.float32), lo, hi
