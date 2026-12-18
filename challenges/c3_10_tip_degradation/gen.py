"""Training scans for challenge 3.10, made on the GPU with the physics of the organisers' twin (code/simulator).

One sample = a surface, a tip history, the contact image, then feedback tails, drift and noise. Every draw is new:
no scan of the organisers is used. Surfaces: the twin's analytic ones, our own drawn ones, and measured AFM images from
a public set (real_surfaces.py). Lengths in nm."""
import os, sys
import numpy as np
import torch

KIT = os.environ.get("KIT310", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/3.10/kit"))
sys.path.insert(0, os.path.join(KIT, "code"))
from simulator import surfaces, tips  # noqa: E402

N = 1024
KINDS = ("pores", "grating", "beads", "circular_fibers", "linear_fibers", "bacteria", "strands", "mixed", "blocks", "shapes", "real")
REAL = os.environ.get("REAL310", "")                  # folder made by real_surfaces.py; without it no real surface is drawn
WEIGHT = np.array([24, 24, 24, 22, 20, 18, 12, 5, 3, 26, 34 if REAL else 0], float)
P_CLASS = [0.26, 0.16, 0.16, 0.26, 0.16]              # clean, blunting, fracture, double tip, debris
_bank = None


def _smooth(rng, shape, sigma):
    f = np.fft.rfft2(rng.standard_normal(shape))
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    z = np.fft.irfft2(f * np.exp(-2 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2)), shape)
    return z / z.std()


def strands(rng, pitch):
    """DNA-like: thin winding strands, some closed, 1 to 3 nm high, on a slightly rough substrate."""
    z = np.zeros((N, N), np.float32)
    size, width, height = N * pitch, rng.uniform(1.5, 8), rng.uniform(0.8, 3.5)
    for _ in range(int(rng.integers(4, 40 if pitch < 2 else 160))):
        n, step = int(rng.integers(30, 200)), width * 0.6
        turn = np.cumsum(rng.normal(0, rng.uniform(0.05, 0.3), n)) + rng.uniform(0, 2 * np.pi)
        if rng.random() < 0.4:
            turn += np.linspace(0, 2 * np.pi, n)
        x = rng.uniform(0, size) + np.cumsum(np.cos(turn)) * step
        y = rng.uniform(0, size) + np.cumsum(np.sin(turn)) * step
        r, h = int(np.ceil(2.5 * width / pitch)) + 1, height * rng.uniform(0.7, 1.2)
        for a, b in zip(x / pitch, y / pitch):
            i0, i1, j0, j1 = max(0, int(b) - r), min(N, int(b) + r + 1), max(0, int(a) - r), min(N, int(a) + r + 1)
            if i0 < i1 and j0 < j1:
                d2 = ((np.arange(i0, i1)[:, None] - b) ** 2 + (np.arange(j0, j1) - a) ** 2) * pitch ** 2
                np.maximum(z[i0:i1, j0:j1], h * np.exp(-d2 / (2 * (width / 2) ** 2)), out=z[i0:i1, j0:j1])
    return z + (rng.uniform(0.02, 0.25) * _smooth(rng, (N, N), rng.uniform(0.7, 4))).astype(np.float32)


def blocks(rng, pitch):
    """Flat-topped rectangles, discs and steps."""
    z, (yy, xx) = np.zeros((N, N), np.float32), np.mgrid[:N, :N].astype(np.float32)
    for _ in range(int(rng.integers(5, 40))):
        a, b, s, h, t = rng.uniform(0, N), rng.uniform(0, N), rng.uniform(15, 120), rng.uniform(3, 50), rng.uniform(0, np.pi)
        u, v = (xx - a) * np.cos(t) + (yy - b) * np.sin(t), (yy - b) * np.cos(t) - (xx - a) * np.sin(t)
        inside = np.hypot(u, v) < s if rng.random() < 0.4 else (abs(u) < s) & (abs(v) < s * rng.uniform(0.3, 1))
        z[inside] = np.maximum(z[inside], h)
    return z


def shapes(rng, pitch):
    """Drawn scenes in the style of SimuScan: polygons, stars, outlines, domes and squiggles, sparse or dense, on a flat
    substrate; relief about 2, 20 or 50 nm, often stored with 8-bit height steps as an image file would."""
    z = np.zeros((N, N), np.float32)
    relief = float(rng.choice([2.0, 20.0, 50.0]) * rng.uniform(0.5, 1.5))
    soft, sizes = rng.uniform(0.5, 4), (rng.uniform(6, 30), rng.uniform(30, 110))
    for _ in range(int(rng.integers(3, 45))):
        R, kind = rng.uniform(*sizes), rng.choice(["polygon", "star", "outline", "dome", "squiggle"], p=[.25, .15, .2, .25, .15])
        h, a, b, t0 = relief * rng.uniform(0.3, 1), rng.uniform(0, N), rng.uniform(0, N), rng.uniform(0, 2 * np.pi)
        m = int(R * 3.2) + 4
        i0, i1, j0, j1 = max(0, int(b) - m), min(N, int(b) + m), max(0, int(a) - m), min(N, int(a) + m)
        if i0 >= i1 or j0 >= j1:
            continue
        v, u = np.arange(i0, i1, dtype=np.float32)[:, None] - b, np.arange(j0, j1, dtype=np.float32)[None] - a
        rr, th = np.hypot(u, v), np.arctan2(v, u) - t0
        if kind == "dome":                                         # rod or sphere, round on top
            e = rng.uniform(1, 3.5)
            p, q = u * np.cos(t0) + v * np.sin(t0), v * np.cos(t0) - u * np.sin(t0)
            w = h * np.sqrt(np.clip(1 - (p / (R * e)) ** 2 - (q / R) ** 2, 0, None))
        elif kind == "squiggle":                                   # short open curve
            n = int(rng.integers(8, 40)); turn = np.cumsum(rng.normal(0, 0.5, n)) + t0; wd = rng.uniform(1.5, 5)
            px, py = np.cumsum(np.cos(turn)) * wd * 0.7, np.cumsum(np.sin(turn)) * wd * 0.7
            d2 = np.min((u[None] - (px - px.mean())[:, None, None]) ** 2 + (v[None] - (py - py.mean())[:, None, None]) ** 2, 0)
            w = h * np.exp(-d2 / (2 * (wd / 2) ** 2))
        else:
            k = int(rng.integers(3, 9)); f = np.mod(th, 2 * np.pi / k) - np.pi / k
            edge = R * np.cos(np.pi / k) / np.cos(f)               # regular polygon
            if kind == "star":
                edge = R * (1 - (1 - rng.uniform(0.35, 0.6)) * (1 - np.abs(f) / (np.pi / k)))
            d = edge - rr
            if kind == "outline":
                d = rng.uniform(1.5, 5) - np.abs(d)
            w = h * np.clip(d / soft + 0.5, 0, 1)
        np.maximum(z[i0:i1, j0:j1], w, out=z[i0:i1, j0:j1])
    if rng.random() < 0.6:
        z = np.round(z / relief * 255) / 255 * relief
    return z.astype(np.float32)


def real(rng, pitch):
    """A measured AFM image (see real_surfaces.py), flipped or turned at random, with its heights rescaled a little."""
    global _bank
    if _bank is None:
        _bank = np.load(os.path.join(REAL, "real_surfaces.npy"), mmap_mode="r")
    z = np.array(_bank[int(rng.integers(len(_bank)))], np.float32)
    lo, hi = np.percentile(z, [0.05, 99.95])
    z = np.clip(z, lo, hi) * float(np.exp(rng.normal(0, 0.35)))
    z *= min(1.0, 110.0 / max(float(np.ptp(z)), 1e-6))
    if rng.random() < 0.5: z = z.T
    if rng.random() < 0.5: z = z[::-1]
    if rng.random() < 0.5: z = z[:, ::-1]
    return np.ascontiguousarray(z)


def surface(rng, pitch):
    kind = KINDS[rng.choice(len(KINDS), p=WEIGHT / WEIGHT.sum())]
    make = lambda k: surfaces.generate_surface(k, seed=int(rng.integers(2 ** 62)), pixel_size_nm=pitch)
    if kind == "strands":
        z = strands(rng, pitch)
    elif kind == "blocks":
        z = blocks(rng, pitch)
    elif kind == "shapes":
        z = shapes(rng, pitch)
    elif kind == "real":
        z = real(rng, pitch)
    elif kind == "mixed":
        a, b = rng.choice(["beads", "linear_fibers", "circular_fibers", "bacteria"], 2, replace=False)
        z = np.maximum(make(a) * rng.uniform(0.5, 1), make(b) * rng.uniform(0.5, 1))
    else:
        z = make(kind)
        if rng.random() < 0.25:                       # a little outside the organisers' defaults
            z = z * rng.uniform(0.6, 1.4)
        if rng.random() < 0.15:
            z = z + (rng.uniform(0.02, 0.3) * _smooth(rng, (N, N), rng.uniform(0.7, 5))).astype(np.float32)
    return z.astype(np.float32), KINDS.index(kind)


def recipe(seed):
    """CPU part of one sample: surface, tip states as a table, labels."""
    rng = np.random.default_rng(seed)
    pitch = 1.0 if rng.random() < 0.5 else 5.0
    z, kind = surface(rng, pitch)
    cls = int(rng.choice(5, p=P_CLASS))
    sched, meta = tips.sample_tip_schedule(tips.CLASSES[cls], seed=int(rng.integers(2 ** 62)), pixel_size_nm=pitch)
    onset = meta["onset_line"]
    reff = np.array([max(s.radius_nm, s.plateau_radius_nm) for s in sched], np.float32)
    states, index, seen = [], np.zeros(N, np.int64), {}
    for y, s in enumerate(sched):
        if s not in seen:
            seen[s] = len(states); states.append(s)
        index[y] = seen[s]
    relief = float(np.ptp(z))
    h = tips.half_width_px(states, pitch, max(relief, 1e-3))
    h = min(h, 140)
    kern = None
    if len(states) < 4:
        kern = np.stack([tips.tip_kernel(s, pitch, h) for s in states])
    return dict(z=z, pitch=pitch, cls=cls, onset=onset, reff=reff, states=states, index=index, h=h, relief=relief, kern=kern, kind=kind)


def kernels(r, dev):
    if r["kern"] is not None:
        return torch.as_tensor(r["kern"], device=dev)
    u = torch.arange(-r["h"], r["h"] + 1, device=dev, dtype=torch.float32) * r["pitch"]      # blunting ramp: spherical caps on a cone
    d = torch.hypot(u[None], u[:, None])[None]
    R = torch.tensor([s.radius_nm for s in r["states"]], device=dev)[:, None, None]
    a = np.radians(15.0)
    t = R * np.cos(a)
    return -(R - torch.sqrt(R ** 2 - torch.minimum(d, t) ** 2) + torch.clamp(d - t, min=0) / np.tan(a))


def dilate(r, dev, chunk=48):
    """Contact image: each line with the tip it had. Same result as twin.dilate_rows."""
    z, h, K = torch.as_tensor(r["z"], device=dev), r["h"], kernels(r, dev)
    pad = torch.nn.functional.pad(z, (h, h, h, h), value=-1e9)
    idx = torch.as_tensor(r["index"], device=dev)
    out = torch.full((N, N), -1e9, device=dev)
    first = int(np.argmax(r["index"] > 0)) if len(r["states"]) > 1 else N
    for y0, y1, sel in ((0, first, [0]), (first, N, list(range(len(r["states"]))))):
        if y0 >= y1:
            continue
        sub = K[sel] if len(sel) == 1 else K[idx[y0:y1].unique()]
        ij = torch.nonzero(sub.amax(0) >= -r["relief"])
        T = K[idx[y0:y1]][:, ij[:, 0], ij[:, 1]] if len(sel) > 1 else K[0][ij[:, 0], ij[:, 1]][None]
        o, off = out[y0:y1], ij.tolist()
        same = T.shape[0] == 1 or bool((T == T[:1]).all())
        vals = T[0].tolist() if same else None
        buf = torch.empty_like(o)
        for n, (i, j) in enumerate(off):
            src = pad[y0 + 2 * h - i:y1 + 2 * h - i, 2 * h - j:2 * h - j + N]
            torch.add(src, vals[n] if same else T[:, n:n + 1], out=buf)
            torch.maximum(o, buf, out=o)
    return out


def measure(ideal, pitch, g):
    """ideal (B, N, N) -> trace and retrace with feedback tails, drift, tilt, bow, line noise and pixel noise (ranges of the twin)."""
    B, dev = ideal.shape[0], ideal.device
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, 1, device=dev, generator=g)
    x = torch.arange(N, device=dev, dtype=torch.float32)
    rate = torch.where(pitch.view(B, 1, 1) >= 5, torch.ones(B, 1, 1, device=dev), U(1.5, 2.5))
    drop = U(2, 8) * 2 / rate
    a, b, tau, tx, ty, bx, by = U(-.005, .005), U(-3, 3), U(30, 300), U(-2, 2), U(-2, 2), U(-3, 3), U(-1, 1)
    f = torch.fft.rfft(torch.randn(B, 2 * N, device=dev, generator=g)); k = torch.arange(N + 1, device=dev).clamp(min=1)
    f = f / k.sqrt(); f[:, 0] = 0
    pink = torch.fft.irfft(f, 2 * N); pink = pink / pink.std(1, keepdim=True, correction=0) * U(.03, .3)[:, :, 0]
    pink, sn = pink.view(B, N, 2), U(.02, .15)
    y, across = x[None, :, None], (2 * x / (N - 1) - 1)[None, None]
    down, out = 2 * y / (N - 1) - 1, []
    for ret in (0, 1):
        s = ideal.flip(2) if ret else ideal
        s = torch.cummax(s + x * drop, 2).values - x * drop
        s = s.flip(2) if ret else s
        t = y + .5 * ret + ((N - 1 - x) if ret else x) / (2 * N)
        out.append(s + a * t + b * (1 - torch.exp(-t / tau)) + tx * across + ty * down + bx * across ** 2 + by * down ** 2
                   + pink[:, :, ret, None] + sn * torch.randn(ideal.shape, device=dev, generator=g))
    return torch.stack(out, 1)


if __name__ == "__main__":                            # same contact image as the organisers' code?
    import time
    from simulator import twin
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    worst = 0
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10):
        r = recipe(seed); t = time.time(); mine = dilate(r, dev)
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time() - t
        ref = twin.dilate_rows(r["z"], [r["states"][i] for i in r["index"]], r["pitch"], half_width=r["h"])
        e = float(np.abs(mine.cpu().numpy() - ref).max()); worst = max(worst, e)
        print(f"{seed:3d} {KINDS[r['kind']]:16s} {tips.CLASSES[r['cls']]:17s} {r['pitch']:.0f} nm h={r['h']:3d} {t:6.2f} s  max difference {e:.1e} nm", flush=True)
    print("worst", worst)
