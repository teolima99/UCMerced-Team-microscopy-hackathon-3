"""Random grain maps with known boundaries, and what an AFM with a blunt tip and an SDM channel would show of them.

Every constant is drawn at random for every image; the ranges are wide on purpose (they were checked against the
real images with compare_sim.py, not fitted). Family "A" trains the network. Family "B" is for testing only: grains
that nucleate at different times (curved boundaries), a blunter spherical tip, one-sided boundary contrast, 1/f noise.

Channels: height, error (simulated only: the kit has no error signal), amplitude, phase.
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

N, NM = 256, 1.953125
CH = ["height", "error", "amplitude", "phase"]


def grain_map(rng, family):
    """Labels, signed margin to the nearest other grain (pixels, 0 on the boundary) and the neighbour on the other side."""
    d = np.exp(rng.uniform(np.log(3.6), np.log(26)))         # mean grain diameter in pixels: 7-51 nm
    pad = 40
    L = N + 2 * pad
    p = rng.uniform(0, L, (max(8, int(L * L / (np.pi / 4 * d * d))), 2))
    for _ in range(rng.integers(0, 4)):                      # a few Lloyd steps: from irregular to regular grains
        q = rng.uniform(0, L, (40 * len(p), 2))
        i = cKDTree(p).query(q)[1]
        n = np.maximum(np.bincount(i, minlength=len(p)), 1)
        p = np.c_[np.bincount(i, q[:, 0], len(p)), np.bincount(i, q[:, 1], len(p))] / n[:, None]
    y, x = np.mgrid[:N, :N] + pad
    warp = [ndi.gaussian_filter(rng.normal(size=(N, N)), 6) * 6 * np.sqrt(4 * np.pi) * rng.uniform(0, 1.5) for _ in range(2)]
    g = np.c_[(y + warp[0]).ravel(), (x + warp[1]).ravel()]
    k = min(12, len(p))
    r, i = cKDTree(p).query(g, k=k)
    if family == "A":                                        # power diagram: straight boundaries, spread of sizes
        w = rng.normal(0, (rng.uniform(0, 0.35) * d) ** 2, len(p))
        cost = r ** 2 - w[i]
    else:                                                    # Johnson-Mehl: later nuclei start with a handicap, curved boundaries
        t = rng.uniform(0, rng.uniform(0.1, 0.6) * d, len(p))
        cost = r + t[i]
    o = np.argsort(cost, 1)[:, :2]
    a, b = np.take_along_axis(i, o, 1).T
    ca, cb = np.take_along_axis(cost, o, 1).T
    sep = np.linalg.norm(p[a] - p[b], axis=1)
    m = (cb - ca) / (2 * sep) if family == "A" else (cb - ca) / 2
    return a.reshape(N, N), b.reshape(N, N), m.reshape(N, N), p - pad, d, i.reshape(N, N, k), cost.reshape(N, N, k)


def pair_value(a, b, rng, draw):
    """One random number per boundary (unordered pair of grains)."""
    key = np.minimum(a, b).astype(np.int64) * 100003 + np.maximum(a, b)
    u, inv = np.unique(key, return_inverse=True)
    return draw(len(u))[inv.reshape(a.shape)]


def noise(rng, family):
    n = ndi.gaussian_filter1d(rng.normal(size=(N, N)), rng.uniform(0.5, 1.5), axis=1)   # lock-in / feedback time constant
    n /= n.std()
    n = n + rng.uniform(0, 0.6) * rng.normal(size=(N, 1))                                # offsets between lines
    if family == "B":
        f = np.abs(np.fft.rfftfreq(N * N))
        f[0] = f[1]
        o = np.fft.irfft(np.fft.rfft(rng.normal(size=N * N)) / np.sqrt(f), N * N).reshape(N, N)
        n = n + 0.7 * o / o.std()
    n = n - np.median(n, 1, keepdims=True)
    return n / n.std()


def simulate(seed, family="A", sdm_line=None):
    """sdm_line: fixed strength of the boundary line in the SDM channels, in units of the noise-free rms (None = random)."""
    rng = np.random.default_rng(seed)
    a, b, m, p, d, idx, cost = grain_map(rng, family)
    ng = len(p)
    # true surface, nm
    amp = rng.uniform(0.3, 1.0)
    h0 = rng.normal(0, 1, ng)
    tilt = rng.normal(0, rng.uniform(0, 0.8), (ng, 2)) / (d / 2)
    y, x = np.mgrid[:N, :N]
    soft = np.exp(-(cost - cost.min(-1, keepdims=True)) / (rng.uniform(0.5, 2.0) * (2 * d if family == "A" else 2)))
    soft /= soft.sum(-1, keepdims=True)
    hs = (soft * (h0[idx] + tilt[idx, 0] * (y[..., None] - p[idx, 0]) + tilt[idx, 1] * (x[..., None] - p[idx, 1]))).sum(-1)
    hidden = rng.uniform(0, 0.35)                            # share of boundaries without any groove in the topography
    depth = pair_value(a, b, rng, lambda n: rng.gamma(2.0, 0.5, n) * (rng.random(n) > hidden))
    width = rng.uniform(0.12, 0.4) * d
    s = hs * rng.uniform(0.3, 1.0) - rng.uniform(0.8, 2.5) * ndi.gaussian_filter(depth * np.exp(-m / width), 0.6)
    rough = ndi.gaussian_filter(rng.normal(size=(N, N)), rng.uniform(1.0, max(1.2, 0.3 * d)))     # bumps inside grains: false boundaries
    s = s + rng.uniform(0, 0.35) * rough / rough.std()
    s = amp * s / s.std()
    # tip: dilation by the tip shape
    R = rng.uniform(5, 30) if family == "A" else rng.uniform(15, 45)
    q = np.arange(-7, 8) * NM
    rr = q[:, None] ** 2 + q[None] ** 2
    tip = -rr / (2 * R) if family == "A" else np.sqrt(np.maximum(R * R - rr, 0)) - R
    t = ndi.grey_dilation(s, structure=tip, mode="nearest")
    t = t - t.mean()
    h = t + t.std() * rng.uniform(0.08, 0.3) * noise(rng, family)
    gy, gx = np.gradient(ndi.gaussian_filter(t, 0.7))
    lap = ndi.laplace(ndi.gaussian_filter(t, 1.0))
    gy, gx, lap, tt = (v / v.std() for v in (gy, gx, lap, t))
    err = -gx + rng.uniform(0.2, 0.6) * gy + 0
    out = [h, err + rng.uniform(0.5, 1.6) * noise(rng, family)]
    # SDM: value of the grain (permittivity, orientation), line at the boundary, topographic crosstalk, noise
    for _ in range(2):
        blur = rng.uniform(0.5, 2.0)
        grain = ndi.gaussian_filter(rng.normal(size=ng)[a], blur)
        ld = m if family == "A" else np.abs(m - 1.0 * (a > b))
        line = pair_value(a, b, rng, lambda n: rng.gamma(3.0, 1 / 3, n)) * np.exp(-0.5 * (ld / rng.uniform(0.6, 1.6)) ** 2)
        line = ndi.gaussian_filter(line, 0.5 * blur)
        unit = lambda v: (v - v.mean()) / v.std()
        ls = rng.uniform(0, 1) if sdm_line is None else sdm_line
        z = rng.choice([-1, 1]) * ls * unit(line) + rng.uniform(0, 0.8) * unit(grain)
        z = z + rng.uniform(0, 0.8) * (rng.normal() * gx + rng.normal() * gy + rng.normal() * lap + rng.normal() * tt) / 1.5
        out.append(z / max(z.std(), 0.3) + rng.uniform(0.6, 1.8) * noise(rng, family))
    return np.stack(out).astype(np.float32), a.astype(np.int32)


def normalise(im):
    """The same preparation for simulated and real images: remove line offsets and slow background, unit rms, clip spikes."""
    im = im - np.median(im, -1, keepdims=True)
    im = np.stack([z - ndi.gaussian_filter(z, 25) for z in im])
    im = im / im.std((1, 2), keepdims=True)
    im = np.clip(im, -4, 4)
    return (im / im.std((1, 2), keepdims=True)).astype(np.float32)


def make(n, family, start, procs=4, **kw):
    with Pool(procs) as p:
        im, lab = np.empty((n, 4, N, N), np.float16), np.empty((n, N, N), np.int16)
        for i, r in enumerate(p.imap(job, [((start + i, family), kw) for i in range(n)], chunksize=8)):
            im[i], lab[i] = r
    return im, lab


def job(args):
    a, kw = args
    im, lab = simulate(*a, **kw)
    return normalise(im), lab


if __name__ == "__main__":                                   # python simulate.py OUT.npz N FAMILY START
    im, lab = make(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    np.savez(sys.argv[1], im=im, lab=lab)
    print(im.shape, im.dtype)
