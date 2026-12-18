"""Two attempts to break the result. CPU only: C206_DEVICE=cpu python checks.py

1. Was the physics route handicapped by our atom reader? Physics descriptors from the brightness of the atoms, without a
   threshold, and with a threshold that never gives up; usual and harsh imaging.
2. Ordered phase: does a classifier fitted only on samples magnetised up work on samples magnetised down?
"""
import glob
import json
import os

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import descriptors as D
from evaluate import accuracy, embed, images
from images import HARSH, USUAL
from inverse import load, weights
from ising import OUT
from train import make

PAIRS = [(4, 5), (4, 6), (5, 6), (5, 7)]      # points of ising.FLIP, all in the ordered phase


def readers():
    res, ridge = {}, json.load(open("results_inverse.json"))["ridge"]
    for plane, setting, tag in [("j1j2", USUAL, "j1j2"), ("j1j2", HARSH, "j1j2 harsh"), ("aniso", USUAL, "aniso")]:
        p, s, start = load(plane, "test")
        img = images(s, 10, start, setting=setting)
        v = D.brightness(img, start)
        v = (v - v.mean((1, 2), keepdims=True)) / v.std((1, 2), keepdims=True)
        read = D.read_atoms(img, start, guard=0)
        true = np.stack([x[a:a + 30, b:b + 30] for x, (a, b) in zip(s, start // 2)])
        print(tag, f"atoms right without guard, median image {np.median((read == true).mean((1, 2))):.3f}")
        c = D.physics(v)["correlation function"]
        rows = {"correlation of brightness": c, "bond sums of brightness, x, y, diagonal": D.bonds(v) / 900,
                "all physics, threshold without guard": D.physics(read)["all physics"],
                "inverse Ising, threshold without guard": weights(read, ridge)}
        res[tag] = {k: accuracy(f, len(p)).tolist() for k, f in rows.items()}
        for k, a in res[tag].items():
            print(f"{tag:11s} {k:42s} {np.mean(a):.3f} +- {np.std(a)/len(a)**.5:.3f}", flush=True)
    return res


def up_to_down():
    s = np.load(f"{OUT}/j1j2_flip.npz")["s"]
    start = np.random.default_rng(2).integers(0, 4, (len(s), 2))
    x = images(s, 20, start)
    m = s[:, 1:31, 1:31].mean((1, 2))
    feats = {"all physics": D.physics(s[:, 1:31, 1:31])["all physics"], "correlation function": D.physics(s[:, 1:31, 1:31])["correlation function"]}
    for f in sorted(glob.glob(f"{OUT}/net_j1j2_*.pt")):
        c = torch.load(f, map_location="cpu")
        net = make(c["kind"]).eval()
        net.load_state_dict(c["net"])
        feats[os.path.basename(f)[4:-3]] = embed(net, x, "cpu")
    res = {}
    print("ordered phase, pairs of points", PAIRS, ": fitted on up, tested on up | fitted on up, tested on down")
    for k, f in feats.items():
        same, other = [], []
        for i, j in PAIRS:
            up = [400 * q + np.flatnonzero(m[400 * q:400 * q + 400] > 0) for q in (i, j)]
            dn = [400 * q + np.flatnonzero(m[400 * q:400 * q + 400] <= 0) for q in (i, j)]
            for h in (0, 1):
                fit, tst = [u[h::2] for u in up], [u[1 - h::2] for u in up]
                X = np.concatenate([f[q] for q in fit])
                y = np.repeat([0, 1], [len(q) for q in fit])
                mu, sd = X.mean(0), X.std(0) + 1e-6
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5]).fit((X - mu) / sd, y)
                score = lambda g: np.mean([(lda.predict((f[q] - mu) / sd) == c).mean() for c, q in enumerate(g)])
                same.append(score(tst)); other.append(score(dn))
        res[k] = [float(np.mean(same)), float(np.mean(other))]
        print(f"{k:24s} {res[k][0]:.3f} | {res[k][1]:.3f}", flush=True)
    return res


if __name__ == "__main__":
    json.dump({"up_to_down": up_to_down(), "readers": readers()}, open("results_checks.json", "w"))
