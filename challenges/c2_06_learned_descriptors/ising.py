"""Ising configurations with couplings Kx, Ky (nearest) and K2 (next-nearest), in units of kT, no field.

Heat-bath Monte Carlo on the GPU, one independent chain per configuration, periodic 64 x 64 lattice.
Each chain is annealed from infinite temperature during the first half of its sweeps.
"""
import os
import sys
import time

import numpy as np
import torch

L = 64
DISC = 0.06      # no training parameter this close to the middle of a test or development pair
DELTA = 0.04     # distance between the two parameter points of a pair
N_IMG = 200      # configurations per parameter point in the pairs
OUT = os.environ.get("C206_DATA", os.path.expanduser("~/projects/mic_hackathon_3/data/c2_06"))
DEV = os.environ.get("C206_DEVICE", "cuda")

FLIP = np.array([[.1, .1], [.2, 0], [.3, 0], [.35, 0], [.48, 0], [.5, 0], [.45, .05], [.35, .15]])


@torch.no_grad()
def simulate(K, sweeps, seed, cold=False, dev=DEV):
    """K: (n, 3) array of Kx, Ky, K2. Returns (n, L, L) int8 spins."""
    g = torch.Generator(dev).manual_seed(seed)
    K = torch.as_tensor(np.asarray(K), dtype=torch.float32, device=dev)
    n, h = len(K), L // 2
    kx, ky, k2 = [K[:, i, None, None] for i in range(3)]
    # four interpenetrating sublattices s[row parity][col parity]: no site interacts with its own sublattice
    if cold:
        s = [[torch.ones(n, h, h, device=dev) for _ in range(2)] for _ in range(2)]
    else:
        s = [[(torch.rand(n, h, h, device=dev, generator=g) < .5).float() * 2 - 1 for _ in range(2)] for _ in range(2)]
    for t in range(sweeps):
        ramp = 1. if cold else min(1., (t + 1) / (sweeps / 2))
        for r in (0, 1):
            for c in (0, 1):
                dr, dc = (1 if r == 0 else -1), (1 if c == 0 else -1)
                a, b, d = s[r][1 - c], s[1 - r][c], s[1 - r][1 - c]
                d2 = d + d.roll(dc, 2)
                f = kx * (a + a.roll(dc, 2)) + ky * (b + b.roll(dr, 1)) + k2 * (d2 + d2.roll(dr, 1))
                u = torch.rand(n, h, h, device=dev, generator=g)
                s[r][c] = (u < torch.sigmoid(2 * ramp * f)).float() * 2 - 1
    out = torch.empty(n, L, L, device=dev)
    for r in (0, 1):
        for c in (0, 1):
            out[:, r::2, c::2] = s[r][c]
    return out.to(torch.int8).cpu().numpy()


def run(K, sweeps, seed, chunk=8000):
    return np.concatenate([simulate(K[i:i + chunk], sweeps, seed + i) for i in range(0, len(K), chunk)])


# the parameter planes: (low, high) of each coordinate, and the map to Kx, Ky, K2
PLANES = {
    "j1j2": (np.array([[-.5, .5], [-.3, .3]]), lambda p: np.stack([p[:, 0], p[:, 0], p[:, 1]], 1)),
    "aniso": (np.array([[0., .5], [0., .5]]), lambda p: np.stack([p[:, 0], p[:, 1], 0 * p[:, 0]], 1)),
}


def pairs(plane, n, rng):
    """n pairs of close parameter points, (n, 2, 2)."""
    lo, hi = PLANES[plane][0].T
    mid = rng.uniform(lo + .03, hi - .03, (n, 2))
    a = rng.uniform(0, 2 * np.pi, n)
    d = DELTA / 2 * np.stack([np.cos(a), np.sin(a)], 1)
    return np.stack([mid - d, mid + d], 1)


def train_params(plane, n, held, rng, j1_only=False):
    lo, hi = PLANES[plane][0].T
    p = rng.uniform(lo, hi, (20 * n, 2))
    if j1_only:
        p[:, 1] = 0
    far = (np.linalg.norm(p[:, None] - held[None], axis=2) > DISC).all(1)
    return p[far][:n]


def onsager(K):
    """Exact nearest-neighbour correlation of the infinite square lattice with K2 = 0."""
    from scipy.special import ellipk
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    return (1 + 2 / np.pi * (2 * np.tanh(2 * K) ** 2 - 1) * ellipk(k ** 2)) / np.tanh(2 * K) / 2


def nn(s):
    s = s.astype(np.float32)
    return ((s * np.roll(s, 1, 1)).mean((1, 2)) + (s * np.roll(s, 1, 2)).mean((1, 2))) / 2


def check(sweeps):
    print("K1, K2: <ss'> annealed, cold start, exact (infinite lattice); standard errors in brackets")
    for k1, k2 in [(.1, 0), (.3, 0), (.4, 0), (.43, 0), (.5, 0), (-.4, 0), (.3, .1), (.4, -.2), (.5, .3), (.2, .3), (-.45, .2)]:
        K = np.tile([k1, k1, k2], (400, 1))
        a, b = nn(simulate(K, sweeps, 1)), nn(simulate(K, sweeps, 2, cold=True))
        e = f"{onsager(k1):.4f}" if k2 == 0 else "-"
        print(f"{k1:5.2f} {k2:5.2f}  {a.mean():.4f} ({a.std()/20:.4f})  {b.mean():.4f} ({b.std()/20:.4f})  {e}", flush=True)


def main():
    sweeps = 10000
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["check"]:
        return check(sweeps)
    rng = np.random.default_rng(206)
    for plane in PLANES:
        to_k = PLANES[plane][1]
        dev, test = pairs(plane, 20, rng), pairs(plane, 40, rng)
        held = np.concatenate([dev, test]).mean(1)
        jobs = {"dev": dev, "test": test, "train": train_params(plane, 10000, held, rng)}
        if plane == "j1j2":
            jobs["trainj1"] = train_params(plane, 10000, held, rng, j1_only=True)
        for name, p in jobs.items():
            t = time.time()
            rep = 2 if name.startswith("train") else N_IMG
            flat = np.repeat(p.reshape(-1, 2), rep, 0)
            s = run(to_k(flat), sweeps, int(rng.integers(1 << 30)))
            np.savez(f"{OUT}/{plane}_{name}.npz", p=p, s=s.reshape(*p.shape[:-1], rep, L, L))
            print(plane, name, s.shape, f"{time.time()-t:.0f} s", flush=True)

    # spin-flip test: points with and without spontaneous magnetisation, 400 samples each
    s = run(PLANES["j1j2"][1](np.repeat(FLIP, 400, 0)), sweeps, int(rng.integers(1 << 30)))
    np.savez(f"{OUT}/j1j2_flip.npz", p=FLIP, s=s)
    print("flip", s.shape, flush=True)


if __name__ == "__main__":
    main()
