"""The organisers' own scoring on five kinds of new light and spoils (seeds 11-15) and on the photos as they are. -> results/filter.json

    python evaluate_filter.py [WORKERS]
"colour left out": each photo is corrected by a filter (glow, plate pattern and the network for spoiled wells) made without any photo of that colour, run or
24-hour recording. This is the fair number: "ours" was made from the same public photos that are scored here, with other light and other spoils.
Needs results/flags_left_out.npz (train_flags.py).
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import calibrate
from common import DATA, HERE, KIT, PHOTOS, our_filter, scoring

SEEDS = [None, 11, 12, 13, 14, 15]


def make(name):
    if name in ("camera", "starter"):
        return scoring.load_filter(os.path.join(KIT, "examples/camera_as_is.py" if name == "camera" else "starter_filter.py"))
    F = our_filter()
    par = dict(F.PAR)
    if name == "no glow":
        par["b"], par["pattern"] = 0.0, np.zeros(15)
    elif name == "colour left out":
        z, parts = np.load(os.path.join(HERE, "results", "flags_left_out.npz")), {}
        for c in ("green", "orange", "blue"):
            _, b, pattern, _ = calibrate.fit(calibrate.readings(c))
            parts[c] = dict({k.split("/")[1]: z[k] for k in z.files if k.startswith(c)}, b=b, pattern=pattern)
        order = iter(PHOTOS)  # scoring.score takes the photos in this same order; the filter itself is never told the colour

        def correct(image, info):
            p = next(order)
            assert info["wells"]["A1"] == list(p["wells"]["A1"])
            F.PAR = parts[p["set"].split("_")[1]]
            return F.correct(image, info)
        return correct
    F.PAR = par
    return F.correct


def job(a):
    name, seed = a
    r = scoring.score(make(name), DATA, light=seed is not None, anomalies=seed is not None, seed=seed or 0)
    return dict(filter=name, seed=seed, **r)


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        out = pool.map(job, [(n, s) for s in SEEDS for n in ("camera", "starter", "no glow", "ours", "colour left out")], chunksize=1)
    table = {}
    for hard in (False, True):
        for name in ("camera", "starter", "no glow", "ours", "colour left out"):
            rows = []
            for s in SEEDS:
                if (s is None) == hard:
                    continue
                rows.append(next(r for r in out if r["filter"] == name and r["seed"] == s))
            table[f"{'new light' if hard else 'as they are'} | {name}"] = {k: [round(float(np.mean([r[k] for r in rows])), 3), round(float(np.std([r[k] for r in rows])), 3)] for k in ("match", "stable", "kept", "flags_f1", "score")}
    for k, v in table.items():
        print(k, v)
    json.dump({"table (mean, sd over seeds)": table, "runs": out}, open(os.path.join(HERE, "results", "filter.json"), "w"), indent=1, default=float)
