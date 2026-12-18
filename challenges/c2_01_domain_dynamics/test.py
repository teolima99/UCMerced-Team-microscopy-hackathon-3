"""The test: forecast of frames 22-38 from frame 21. Settings were frozen with select_model.py (frames 0-21).

Usage: python test.py decoded.npz results_folder
"""
import json
import sys
from pathlib import Path

import numpy as np

import forecast as F
import learned
import walls as W

FROZEN = {
    "nothing moves": None,
    "one constant speed": ("constant", None, 3),
    "constant speed of each wall": ("constant", 5, 12),
    "speed of each wall, ageing": ("ageing", 5, 12),
    "learned": "learned",
}


def run(D, last, end):
    out = {}
    for name, c in FROZEN.items():
        if c is None:
            out[name] = np.repeat(D["m"][last][None], end - last, 0)
        elif c == "learned":
            out[name] = learned.forecast(D, last, end)
        else:
            out[name] = F.forecast(D["m"], D["v"], last, end, *c)[0]
    return out


def floor(true):
    """Best possible monotone forecast, made with the answer: what is left is flicker of the measured walls."""
    n = len(true)
    cost = np.stack([(~true[:k]).sum(0) + true[k:].sum(0) for k in range(n + 1)])
    k = cost.argmin(0)
    return np.stack([k > i for i in range(n)])


def bootstrap(a, b, true, tile=25, n=2000, seed=0):
    """Interval of the ratio of errors a / b, resampling 1 um tiles of the image."""
    e = []
    for p in (a, b):
        w = (p != true).mean(0)
        e.append(np.array([w[i:i + tile, j:j + tile].sum() for i in range(0, w.shape[0], tile) for j in range(0, w.shape[1], tile)]))
    i = np.random.default_rng(seed).integers(0, len(e[0]), (n, len(e[0])))
    return np.percentile(e[0][i].sum(1) / e[1][i].sum(1), [2.5, 97.5]).tolist()


if __name__ == "__main__":
    D = W.load(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
    m, res = D["m"], {}
    print("frames 22-38 from frame 21; unswitched area um2 at 21 and 38:", [round(m[i].sum() * W.PX ** 2, 2) for i in (21, 38)])
    pred, true = run(D, 21, 38), m[22:]
    pred["floor (uses the answer)"] = floor(true)
    for name, p in pred.items():
        s = F.score(p, true)
        s["regions"] = {k: F.score(p, true, g)["wrong"] for k, g in W.regions(m[0].shape).items()}
        s["vs_nothing"] = bootstrap(p, pred["nothing moves"], true)
        s["vs_constant_each_wall"] = bootstrap(p, pred["constant speed of each wall"], true)
        res[name] = s
        print(f"{name:28s} wrong {s['wrong']:.3f} last {s['wrong_last']:.3f} | area err {s['area_err']:.3f} last {s['area_err_last']:+.2f} |",
              {k: round(q, 2) for k, q in s["regions"].items()}, "ratio to nothing", np.round(s["vs_nothing"], 2), "to const", np.round(s["vs_constant_each_wall"], 2))
    print("other origins, 8 frames ahead (wrong um2)")
    res["origins"] = {}
    for o in (18, 21, 24, 27, 30):
        q = run(D, o, o + 8)
        res["origins"][o] = {k: F.score(p, m[o + 1:o + 9])["wrong"] for k, p in q.items()}
        print(o, {k: round(x, 2) for k, x in res["origins"][o].items()})
    json.dump(res, open(out / "test.json", "w"), indent=1)
    np.savez_compressed(out / "maps.npz", true=true, start=m[21], **{k.replace(" ", "_"): p for k, p in pred.items()})
