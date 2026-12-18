"""How well does each descriptor tell two close parameter points apart, which symmetries does it respect, what does it cost?

python evaluate.py PLANE SPLIT [harsh]   (j1j2 | aniso, dev | test). Writes results_PLANE_SPLIT.json.
                                         harsh: imaging worse than anything in training
python evaluate.py flip | cost
"""
import functools
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import descriptors as D
from images import HARSH, USUAL, region, render
from ising import DEV, N_IMG, OUT, PLANES
from train import make



def images(s, seed, start, change=None, setting=USUAL):
    """Images of the same corner region of each configuration; the seed fixes the imaging settings."""
    out = []
    for i in range(0, len(s), 500):
        g = torch.Generator(DEV).manual_seed(seed + i)
        r = torch.as_tensor(s[i:i + 500], device=DEV)
        x = region(r, torch.zeros(len(r), 2, dtype=torch.long, device=DEV))
        out.append(render(-x if change == "flip" else x, g, torch.as_tensor(start[i:i + 500], device=DEV), setting)[:, 0].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed(net, img, dev=DEV):
    return np.concatenate([net(torch.as_tensor(img[i:i + 500].copy(), device=dev)[:, None]).float().cpu().numpy()
                           for i in range(0, len(img), 500)])


def accuracy(f, n_pairs, other=None):
    """f (pairs * 2 * N_IMG, d). Linear classifier fitted on half of the images of a pair, tested on the other half, and back.
    With `other`, the classifier is fitted on f and tested on `other` (the same images after a transformation)."""
    f = f.reshape(n_pairs, 2, N_IMG, -1)
    other = f if other is None else other.reshape(f.shape)
    y, h, acc = np.repeat([0, 1], N_IMG // 2), N_IMG // 2, []
    for p, q in zip(f, other):
        a = []
        for fit, tst in [(slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))]:
            x, z = p[:, fit].reshape(2 * h, -1), q[:, tst].reshape(2 * h, -1)
            mu, sd = x.mean(0), x.std(0) + 1e-6
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit((x - mu) / sd, y)
            a.append((lda.predict((z - mu) / sd) == y).mean())
        acc.append(np.mean(a))
    return np.array(acc)


def orbit_ratio(f, g, n_points):
    """|f(gx) - f(x)|^2 over |f(x') - f(x)|^2, x' another sample at the same parameters, after whitening.
    0: the descriptor ignores the operation. 1: the operation changes it as much as taking another sample."""
    a, b = f.reshape(n_points, N_IMG, -1), g.reshape(n_points, N_IMG, -1)
    within = (a - a.mean(1, keepdims=True)).reshape(-1, a.shape[-1])
    c = within.T @ within / len(within)
    W = np.linalg.inv(np.linalg.cholesky(c + 1e-4 * np.trace(c) / len(c) * np.eye(len(c))))
    num = (((b - a) @ W.T) ** 2).sum(-1).mean()
    den = (((a - np.roll(a, 1, 1)) @ W.T) ** 2).sum(-1).mean()
    return float(num / den)


def main(plane, split, harsh=""):
    view = functools.partial(images, setting=HARSH if harsh else USUAL)
    z = np.load(f"{OUT}/{plane}_{split}.npz")
    p, s = z["p"], z["s"].reshape(-1, 64, 64)
    n = len(p)
    rng = np.random.default_rng(1)
    start = rng.integers(0, 4, (len(s), 2))
    img = view(s, 10, start)
    # operations on the sample; stagger (every other atom flipped) is no symmetry: it turns K1 into -K1
    sg = s * (1 - 2 * (np.indices((64, 64)).sum(0) % 2)).astype(np.int8)
    ops = {"shift": view(s, 10, start + rng.integers(1, 6, (len(s), 2))), "rotate 90": np.rot90(img, 1, (1, 2)).copy(),
           "mirror": img[:, :, ::-1].copy(), "spin flip": view(s, 10, start, "flip"), "stagger (no symmetry)": view(sg, 10, start)}
    atoms = s[:, 1:31, 1:31]
    feats, opf = {}, {}

    # known answer: the best possible test between two known parameter points uses the bond sums
    dk = np.diff(PLANES[plane][1](p.reshape(-1, 2)).reshape(n, 2, 3), axis=1)[:, 0]
    feats["ceiling: couplings known"] = np.einsum("nic,nc->ni", D.bonds(atoms).reshape(n, -1, 3), dk).reshape(-1, 1)
    feats.update(D.physics(atoms))
    read = D.read_atoms(img, start)
    first = start // 2          # the first whole atom of the image
    true = np.stack([x[a:a + 30, b:b + 30] for x, (a, b) in zip(s, first)])
    ok = (read == true).mean((1, 2))
    print(f"atoms read correctly: median image {np.median(ok):.4f}, images below 99 % {(ok < .99).mean():.3f}", flush=True)
    feats["all physics, atoms read from image"] = D.physics(read)["all physics"]

    # data-driven baselines, fitted on training images
    tr = np.load(f"{OUT}/{plane}_train.npz")["s"][:4000, 0]
    st = rng.integers(0, 4, (len(tr), 2))
    ti = images(tr, 99, st)
    flat = lambda x: x.reshape(len(x), -1)
    pca = PCA(32, random_state=0, svd_solver="randomized").fit(flat(ti))
    spec = PCA(32, random_state=0, svd_solver="randomized").fit(D.power_spectrum(ti))
    km = MiniBatchKMeans(32, random_state=0, n_init=3, batch_size=4096).fit(D.windows(ti[:500], st[:500]).reshape(-1, 144))
    book = lambda x, o: np.concatenate([np.stack([np.bincount(km.predict(w), minlength=32) / len(w) for w in D.windows(x[i:i + 200], o[i:i + 200])])
                                        for i in range(0, len(x), 200)])
    feats["PCA of pixels"] = pca.transform(flat(img))
    feats["PCA of power spectrum"] = spec.transform(D.power_spectrum(img))
    feats["k-means windows (organisers)"] = book(img, start)
    for k, x in ops.items():
        opf[k] = {"PCA of pixels": pca.transform(flat(x)), "PCA of power spectrum": spec.transform(D.power_spectrum(x))}

    torch.manual_seed(0)
    nets = {"CNN, untrained": make("cnn").to(DEV).eval()}
    for f in sorted(glob.glob(f"{OUT}/net_{plane}_*.pt")):
        c = torch.load(f)
        net = make(c["kind"]).to(DEV).eval()
        net.load_state_dict(c["net"])
        nets[os.path.basename(f)[4:-3]] = net
    for k, net in nets.items():
        feats[k] = embed(net, img)
        for o, x in ops.items():
            opf[o][k] = embed(net, x)

    res = {"p": p.tolist(), "acc": {}, "orbit": {}, "moved": {}}
    for k, f in feats.items():
        a = accuracy(f, n)
        res["acc"][k] = a.tolist()
        line = f"{k:38s} {a.mean():.3f} +- {a.std()/n**.5:.3f}"
        if k in opf["shift"]:
            res["orbit"][k] = {o: orbit_ratio(f, v[k], 2 * n) for o, v in opf.items()}
            res["moved"][k] = {o: float(accuracy(f, n, v[k]).mean()) for o, v in opf.items()}
            line += "  orbit " + " ".join(f"{v:.2f}" for v in res["orbit"][k].values())
            line += "  moved " + " ".join(f"{v:.2f}" for v in res["moved"][k].values())
        print(line, flush=True)
    json.dump(res, open(f"results_{plane}_{split}{harsh}.json", "w"))


def flip():
    """Is the sign of the magnetisation, which no coupling depends on, still inside the descriptor?"""
    z = np.load(f"{OUT}/j1j2_flip.npz")
    s, p = z["s"], z["p"]
    start = np.random.default_rng(2).integers(0, 4, (len(s), 2))
    x, y = images(s, 20, start), images(s, 20, start, "flip")
    m = s[:, 1:31, 1:31].mean((1, 2))
    torch.manual_seed(0)
    nets = {"CNN, untrained": make("cnn").to(DEV).eval()}
    for f in sorted(glob.glob(f"{OUT}/net_j1j2_*.pt")):
        c = torch.load(f)
        nets[os.path.basename(f)[4:-3]] = make(c["kind"]).to(DEV).eval()
        nets[os.path.basename(f)[4:-3]].load_state_dict(c["net"])
    feats = {k: (embed(n, x), embed(n, y)) for k, n in nets.items()}
    phys = lambda a: D.physics(a[:, 1:31, 1:31])["correlation function"]
    feats["correlation function"] = (phys(s), phys(-s))
    res = {"p": p.tolist(), "abs_m": [], "sign": {}, "ratio": {}}
    for i in range(len(p)):
        res["abs_m"].append(float(abs(m[400 * i:400 * i + 400]).mean()))
    print("mean |m| of the image:", np.round(res["abs_m"], 2))
    print("A: accuracy of reading the sign of m from the descriptor (0.5 = not there)")
    print("B: change under spin flip / distance between samples with the same sign of m (whitened)")
    for k, (f, g) in feats.items():
        A, B = [], []
        for i in range(len(p)):
            q = slice(400 * i, 400 * i + 400)
            a, b, up = f[q], g[q], m[q] > 0
            sd = a.std(0) + 1e-6
            a, b = a / sd, b / sd
            hit = []
            for fit, tst in [(slice(0, 200), slice(200, None)), (slice(200, None), slice(0, 200))]:
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5]).fit(a[fit], up[fit])
                r = lda.predict(a[tst]) == up[tst]
                hit.append((r[up[tst]].mean() + r[~up[tst]].mean()) / 2)
            A.append(float(np.mean(hit)))
            w = np.concatenate([a[up] - a[up].mean(0), a[~up] - a[~up].mean(0)])
            c = w.T @ w / len(w)
            W = np.linalg.inv(np.linalg.cholesky(c + 1e-3 * np.trace(c) / len(c) * np.eye(len(c))))
            B.append(float((((b - a) @ W.T) ** 2).sum(1).mean() / (2 * ((w @ W.T) ** 2).sum(1).mean())))
        res["sign"][k], res["ratio"][k] = A, B
        print(f"{k:24s} A " + " ".join(f"{v:5.2f}" for v in A) + "   B " + " ".join(f"{v:6.2f}" for v in B), flush=True)
    json.dump(res, open("results_flip.json", "w"))


def cost():
    """Milliseconds per image on one CPU thread (and on the GPU for the network)."""
    torch.set_num_threads(1)
    s = np.load(f"{OUT}/j1j2_dev.npz")["s"].reshape(-1, 64, 64)[:500]
    start = np.random.default_rng(0).integers(0, 4, (500, 2))
    img = images(s, 1, start)
    res = {}

    def clock(name, f, rep=3):
        f()
        t = time.perf_counter()
        for _ in range(rep):
            f()
        res[name] = (time.perf_counter() - t) / rep / 500 * 1000
        print(f"{name:45s} {res[name]:.3f} ms per image", flush=True)
    clock("read atoms + all physics, CPU", lambda: D.physics(D.read_atoms(img, start)))
    clock("read atoms + two energies, CPU", lambda: (lambda a: (D.shell(a, (0, 1)), D.shell(a, (1, 1))))(D.read_atoms(img, start).astype(np.float32)))
    net = make("cnn").eval()
    print("CNN parameters", sum(q.numel() for q in net.parameters()))
    clock("learned CNN, CPU", lambda: embed(net, img, "cpu"))
    net = net.to(DEV)
    clock("learned CNN, GPU", lambda: embed(net, img))
    json.dump(res, open("results_cost.json", "w"))


if __name__ == "__main__":
    {"cost": cost, "flip": flip}[sys.argv[1]]() if len(sys.argv) == 2 else main(*sys.argv[1:])
