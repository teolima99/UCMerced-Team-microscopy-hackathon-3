"""Baseline without a network: inverse Ising by pseudolikelihood (Aurell and Ekeberg 2012, arXiv 1107.3536).

Each atom is predicted from the 24 others of its 5 x 5 neighbourhood by logistic regression, one fit per image;
the 24 weights are the descriptor. They estimate the couplings, and no symmetry or range of interaction is given.
CPU only: C206_DEVICE=cpu python inverse.py. The ridge is chosen on the development pairs.
"""
import json
import time

import numpy as np

import descriptors as D
from evaluate import accuracy, images, orbit_ratio
from images import HARSH, USUAL
from ising import OUT, PLANES

NB = [(y, x) for y in range(-2, 3) for x in range(-2, 3) if (y, x) != (0, 0)]


def weights(s, ridge, steps=12):
    """s (n, 30, 30) -> (n, 24) couplings in units of kT, by Newton's method."""
    out = []
    for i in range(0, len(s), 250):
        q = s[i:i + 250].astype(np.float64)
        n, h, w = q.shape
        X = np.stack([q[:, 2 + y:h - 2 + y, 2 + x:w - 2 + x] for y, x in NB] + [np.ones((n, h - 4, w - 4))], -1).reshape(n, -1, 25)
        t = q[:, 2:-2, 2:-2].reshape(n, -1)
        J, R = np.zeros((n, 25)), ridge * np.eye(25)
        for _ in range(steps):
            m = np.tanh(np.einsum("nsk,nk->ns", X, J))
            grad = np.einsum("nsk,ns->nk", X, t - m) - ridge * J
            H = np.einsum("nsk,nsl->nkl", X * (1 - m ** 2)[..., None], X, optimize=True) + R
            step = np.linalg.solve(H, grad[..., None])[..., 0]
            J += step * np.minimum(1, .5 / (abs(step).max(1, keepdims=True) + 1e-12))
        out.append(J[:, :24])
    return np.concatenate(out)


def load(plane, split):
    z = np.load(f"{OUT}/{plane}_{split}.npz")
    s = z["s"].reshape(-1, 64, 64)
    start = np.random.default_rng(1).integers(0, 4, (len(s), 2))
    return z["p"], s, start


def main():
    res = {}
    weak = 10            # used where the weights are read as couplings; the chosen ridge is for telling points apart
    p, s, _ = load("j1j2", "dev")
    score = {r: accuracy(weights(s[:, 1:31, 1:31], r), len(p)).mean() for r in (10, 100, 300, 1000, 3000, 10000)}
    ridge = max(score, key=score.get)
    res["ridge"] = ridge
    print("ridge on development pairs:", {k: round(float(v), 3) for k, v in score.items()}, "->", ridge, flush=True)
    for plane, setting, tag in [("j1j2", USUAL, "j1j2"), ("j1j2", HARSH, "j1j2 harsh"), ("aniso", USUAL, "aniso")]:
        p, s, start = load(plane, "test")
        n, true = len(p), s[:, 1:31, 1:31]
        read = D.read_atoms(images(s, 10, start, setting=setting), start)
        W = weights(true, ridge)
        rows = {"inverse Ising, true atoms": W, "inverse Ising, atoms read from image": weights(read, ridge),
                "all physics, true atoms": D.physics(true)["all physics"], "all physics, atoms read from image": D.physics(read)["all physics"]}
        res[tag] = {k: accuracy(f, n).tolist() for k, f in rows.items()}
        for k, a in res[tag].items():
            print(f"{tag:11s} {k:38s} {np.mean(a):.3f} +- {np.std(a)/n**.5:.3f}", flush=True)
        if setting is USUAL:
            V = weights(true, weak)
            sg = true * (1 - 2 * (np.indices((30, 30)).sum(0) % 2))
            ops = {"rotate 90": np.rot90(true, 1, (1, 2)), "mirror": true[:, :, ::-1], "spin flip": -true, "stagger": sg}
            res[tag]["orbit"] = {o: orbit_ratio(V, weights(x, weak), 2 * n) for o, x in ops.items()}
            print(tag, "orbit", {o: round(v, 3) for o, v in res[tag]["orbit"].items()})
            # do the weights, averaged over the images of one parameter point, recover the couplings?
            K, M = PLANES[plane][1](p.reshape(-1, 2)), V.reshape(2 * n, -1, 24).mean(1)
            at = lambda *d: M[:, [NB.index(e) for e in d]].mean(1)
            near = {(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)}
            for name, true_k, est in [("Kx", K[:, 0], at((0, 1), (0, -1))), ("Ky", K[:, 1], at((1, 0), (-1, 0))), ("K2", K[:, 2], at((1, 1), (1, -1), (-1, 1), (-1, -1)))]:
                print(f"  {name}: slope {np.polyfit(true_k, est, 1)[0] if np.ptp(true_k) else np.nan:.2f}, rms error {np.sqrt(np.mean((est-true_k)**2)):.3f}")
            far = [i for i, e in enumerate(NB) if e not in near]
            print(f"  16 bonds that do not exist: rms weight {np.sqrt(np.mean(M[:, far]**2)):.3f}", flush=True)
    t = time.perf_counter()
    weights(read[:500], ridge)
    print(f"fit: {(time.perf_counter()-t)*2:.2f} ms per image")
    json.dump(res, open("results_inverse.json", "w"))


if __name__ == "__main__":
    main()
