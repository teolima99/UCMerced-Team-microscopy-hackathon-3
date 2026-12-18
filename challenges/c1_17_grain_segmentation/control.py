"""The test most likely to prove us wrong: do the SDM channels see grain boundaries, or only an echo of the topography?
Surrogate SDM image = the part that a linear filter of the height predicts + the rest with its Fourier phases shuffled
(same spectrum and contrast, structures in random places). If the surrogate gives grains that agree with the height image
as well as the real SDM does, the SDM boundaries are only crosstalk. Second control: the SDM images of another field.
python control.py OUT_FOLDER"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from data import FILMS, load_all
from metrics import boundary_f1, grain_f1, mean_diameter
from net import SEEDS, load, predict, to_grains
from simulate import normalise


def topo_part(z, h, r=4):
    """Least-squares linear filter of the height, fitted on the whole image (generous to the crosstalk explanation)."""
    z, h = z - ndi.gaussian_filter(z, 25), h - ndi.gaussian_filter(h, 25)
    X = np.stack([np.roll(h, (dy, dx), (0, 1)).ravel() for dy in range(-r, r + 1) for dx in range(-r, r + 1)], 1)
    w = np.linalg.solve(X.T @ X + 1e-3 * np.trace(X.T @ X) / X.shape[1] * np.eye(X.shape[1]), X.T @ z.ravel())
    return (X @ w).reshape(z.shape), z


def surrogate(z, h, rng):
    t, z = topo_part(z, h)
    f = np.fft.fft2(z - t)
    phase = np.angle(np.fft.fft2(rng.normal(size=z.shape)))
    return t + np.fft.ifft2(np.abs(f) * np.exp(1j * phase)).real


if __name__ == "__main__":
    out = sys.argv[1]
    rng = np.random.default_rng(1)
    nets = load([f"{out}/net{s}.pt" for s in SEEDS])
    par = json.load(open(f"{out}/params.json"))
    d = list(load_all().values())
    pack = lambda ims: np.stack([normalise(np.stack([h, h, a, p])) for h, a, p in ims])
    seg = lambda x, sub, name: [to_grains(p, par[name]) for p in predict(nets, x, sub)]
    real = pack([(v["height"], v["amplitude"], v["phase"]) for v in d])
    H = seg(real, (0,), "height")
    both = seg(real, (0, 2, 3), "height+amplitude+phase")
    variants = {"real SDM": [real],
                "surrogate": [pack([(v["height"], surrogate(v["amplitude"], v["height"], rng), surrogate(v["phase"], v["height"], rng)) for v in d]) for _ in range(5)],
                "SDM of another field": [pack([(v["height"], d[(i + k) % 9]["amplitude"], d[(i + k) % 9]["phase"]) for i, v in enumerate(d)]) for k in (1, 4)]}
    res = {}
    for name, xs in variants.items():
        rows = []
        for x in xs:
            s = seg(x, (2, 3), "amplitude+phase")
            c = seg(x, (0, 2, 3), "height+amplitude+phase")
            rows.append([[grain_f1(a, b), boundary_f1(a, b), grain_f1(a, e), mean_diameter(e)] for a, b, e in zip(H, s, c)])
        r = np.mean(rows, 0)
        res[name] = r.tolist()
        for i, f in enumerate(FILMS):
            q = r[3 * i:3 * i + 3].mean(0)
            print(f"{name:22s} {f:5s} SDM-only against height: grain F1 {q[0]:.3f}, boundary F1 {q[1]:.3f} | height+SDM against height: grain F1 {q[2]:.2f}, mean size {q[3]:.1f} nm")
    json.dump(res, open(f"{out}/control.json", "w"), indent=1)
