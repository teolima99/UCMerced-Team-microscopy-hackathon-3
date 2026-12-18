"""Test with known truth: an artificial defect of known size, strength and path is written into the real scans.

python evaluate.py DATA_DIR SET REPEATS [first_seed]     appends rows to results/injection_setN.csv
python evaluate.py summary SET                           prints the table

Fixed before looking at any result:
  correct position   within 2 nm of the truth
  found              correct in at least 80 % of the scans where the artificial defect is visible (contrast above 3 x noise)
  data set 1         is used to choose settings, data set 2 only for the reported numbers
The real defects are closed for all methods. The artificial one has the bias dependence measured on real defect 1 of the
OTHER large series times STRENGTH, so it also vanishes between about -0.6 and -1.7 V. Its path is a slow curve plus a
displacement of 3 nm at strong negative bias, as seen in the real data; it is not drawn from the model of the tracker.
"""
import csv, sys
from pathlib import Path
import numpy as np
from analyse import load, OUT
from tracker import Series, find, hmm, sample, usable, respond
import baseline

STRENGTH = (0.1, 0.2, 0.4, 1.0)
HEAD = ["seed", "strength", "size_nm", "method", "visible", "share_all", "share_visible", "share_hidden", "median_err_visible_nm", "found", "coverage_2sd", "contrast_ratio"]


def real_profile(other):
    """Relative current change of real defect 1 of the other series, by bias."""
    rows = [r for r in csv.DictReader(open(OUT / f"iv_set{other}.csv")) if r["defect"] == "1"]
    return {float(r["bias_V"]): float(r["defect_nA"]) / float(r["background_nA"]) - 1 if r["seen"] == "1" else 0.0 for r in rows}


def closed(d, shape, px):
    """Zone of the real defects, scan by scan (they were found by analyse.py)."""
    import json
    info = [x for x in json.loads((OUT / "summary.json").read_text()) if x["set"] == d][0]
    pos = np.array([[float(r["y_nm"]), float(r["x_nm"])] for r in csv.DictReader(open(OUT / f"track_set{d}.csv"))])
    y, x = (np.arange(shape[1]) + .5) * px, (np.arange(shape[2]) + .5) * px
    m = np.zeros(shape, bool)
    for q in info["defects"]:
        c = pos + np.array(q["offset_nm"])
        m |= (np.abs(y[None, :, None] - c[:, :1, None]) < 12) & (np.abs(x[None, None, :] - c[:, 1, None, None]) < 14)
    return m


def path(rng, V, mask, px):
    """Random start in free space, slow curve of up to about 4 nm, 3 nm displacement below -1.2 V."""
    n, (h, w) = len(V), np.array(mask.shape[1:]) * px
    u = np.linspace(0, 1, n)
    while True:
        a = rng.uniform(-3, 3, 2)
        b, f = rng.uniform(-1, 1, 2), rng.uniform(0.5, 1.5)
        ang = rng.uniform(0, 2 * np.pi)
        p = np.array([rng.uniform(6, h - 6), rng.uniform(12, w - 12)]) + np.outer(u, a) + np.outer(np.sin(2 * np.pi * f * u), b)
        p = p + np.outer(V < -1.2, 3 * np.array([np.sin(ang), np.cos(ang)]))
        if (p[:, 1] < 8).any() or (p[:, 1] > w - 8).any() or (p[:, 0] < 3).any() or (p[:, 0] > h - 3).any():
            continue
        j, i = (p / px).astype(int).T
        if not mask[np.arange(n), j, i].any():
            return p


def run(root, d, seeds):
    s, V, px, zero, _ = load(root, d)
    mask = closed(d, s["i_t"].shape, px)
    prof = real_profile(3 - d)
    y, x = np.mgrid[0:256, 0:256] * px + px / 2
    noise = Series(s["i_t"], s["i_r"], V, px, mask=mask, zero=zero).sdboth
    level = np.median(s["i_t"], (1, 2)) - zero
    with open(OUT / f"injection_set{d}.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(HEAD)
        for seed in seeds:
            for strength in STRENGTH:
                rng = np.random.default_rng(1000 * d + seed)     # same place, path and size for all strengths
                p, size = path(rng, V, mask, px), rng.uniform(0.8, 2.5)
                spot = np.exp(-((y - p[:, 0, None, None]) ** 2 + (x - p[:, 1, None, None]) ** 2) / 2 / size ** 2).astype(np.float32)
                c = strength * np.array([prof[v] for v in V])
                tr, re = [zero + (s[k] - zero) * (1 + c[:, None, None] * spot) for k in ("i_t", "i_r")]
                visible = np.abs(c * level) > 3 * noise

                def score(name, pos, sd=None, ratio=np.nan):
                    err = np.hypot(*(pos - p).T)
                    ok = err < 2
                    inside = np.nan if sd is None else np.mean(np.abs(pos - p).max(1) < 2 * np.hypot(sd, 0.2))
                    vis = ok[visible].mean() if visible.any() else np.nan
                    w.writerow([seed, strength, round(size, 2), name, int(visible.sum()), *np.round([ok.mean(), vis, ok[~visible].mean(),
                                np.nanmedian(err[visible]) if visible.any() else np.nan], 3), int(vis >= .8), round(inside, 3), round(ratio, 3)])

                z = baseline.zmaps(tr, re, px, mask | ~usable(mask.shape[1:], px))
                pos, _ = baseline.track(z, px)
                score("threshold", pos)
                S = Series(tr, re, V, px, mask=mask, zero=zero)
                m = np.abs(np.where(S.mask, 0, S.z()))
                best = [np.unravel_index(q.argmax(), q.shape) for q in m]
                score("same-line filter, each scan alone", (np.array(best) + .5) * px)
                off, t, e = find(S)
                if t is None or not off:
                    score("tracker", np.full((len(V), 2), 1e3))
                else:
                    score("tracker", t["pos"], t["sd"])
                fh.flush()


def empty(root, d, repeats=10):
    """Number of defects reported where nothing was written: the real scans with their real defects closed, as they are
    and with the order of the scans shuffled."""
    s, V, px, zero, _ = load(root, d)
    mask = closed(d, s["i_t"].shape, px)
    z = baseline.zmaps(s["i_t"], s["i_r"], px, mask | ~usable(mask.shape[1:], px))
    hit = baseline.track(z, px)[1]
    S = Series(s["i_t"], s["i_r"], V, px, mask=mask, zero=zero)
    off, t, e = find(S)
    print(f"set {d}, nothing written: threshold method reports a defect in {hit.mean():.2f} of the scans; tracker reports {len(off)} defects, strongest evidence {e.max():.1f}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        rows = list(csv.DictReader(open(OUT / f"injection_set{sys.argv[2]}.csv")))
        for st in STRENGTH:
            for name in dict.fromkeys(r["method"] for r in rows):
                q = [r for r in rows if r["method"] == name and float(r["strength"]) == st]
                g = lambda k: np.array([float(r[k]) for r in q])
                print(f"{st:4.1f}  {name:34s} n={len(q):3d} visible scans {g('visible').mean():5.1f}  correct: all {g('share_all').mean():.2f} visible {np.nanmean(g('share_visible')):.2f} "
                      f"hidden {g('share_hidden').mean():.2f}  found {g('found').mean():.2f}  err {np.nanmedian(g('median_err_visible_nm')):.2f} nm  2sd {np.nanmean(g('coverage_2sd')) if name == 'tracker' else float('nan'):.2f}")
    elif sys.argv[1] == "empty":
        empty(sys.argv[2], int(sys.argv[3]))
    else:
        first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        run(sys.argv[1], int(sys.argv[2]), range(first, first + int(sys.argv[3])))
