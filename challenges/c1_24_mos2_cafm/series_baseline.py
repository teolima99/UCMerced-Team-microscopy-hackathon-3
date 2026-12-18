"""A fairer simple method, which like the tracker uses the whole series, and artificial defects that do not look like our filter.

python series_baseline.py tune DATA_DIR               threshold and radius chosen on data set 1 -> results/series_baseline_choice.json
python series_baseline.py run DATA_DIR VARIANT REPEATS  data set 2 -> results/series_baseline_VARIANT.csv   (VARIANT: same | other)
python series_baseline.py summary VARIANT
python series_baseline.py real DATA_DIR                real defect 1: simple method against tracker

Simple method: 1. average the strength of all scans and take the strongest place; 2. in each scan take the strongest spot within RADIUS of that place
if it passes the threshold; 3. draw straight lines in time between these detections. It is run on two maps: line median subtracted (as in baseline.py)
and our same-line filter.
Variant 'same': the artificial defects of evaluate.py, same seeds. Variant 'other': flat ellipse (2:1, any direction) with a sharp edge, which becomes a ring
below -1.2 V as real defect 2 does, and moves by 5 nm there instead of 3 (3 nm is the size of the rare jumps in the tracker's model)."""
import csv, itertools, json, sys
import numpy as np
from scipy.ndimage import gaussian_filter
import baseline, evaluate
from analyse import load, OUT
from tracker import Series, ZCAP, aligned, find, hmm, peaks, usable

CHOICE = OUT / "series_baseline_choice.json"


def follow(z, px, threshold, radius):
    a = np.abs(z)
    j, i = np.unravel_index(np.minimum(a, ZCAP).mean(0).argmax(), a.shape[1:])
    y, x = np.indices(a.shape[1:]) * px
    near = np.hypot(y - y[j, i], x - x[j, i]) < radius
    n, pos = np.arange(len(a)), np.full((len(a), 2), [(j + .5) * px, (i + .5) * px])
    best = [np.unravel_index(q.argmax(), q.shape) for q in np.where(near, a, 0)]
    hit = np.array([a[k][b] > threshold for k, b in enumerate(best)])
    if hit.any():
        p = (np.array(best) + .5) * px
        pos = np.stack([np.interp(n, n[hit], p[hit, c]) for c in (0, 1)], 1)
    return pos


class Scene:
    def __init__(self, root, d):
        self.s, self.V, self.px, self.zero, _ = load(root, d)
        self.d, self.mask, self.prof = d, evaluate.closed(d, self.s["i_t"].shape, self.px), evaluate.real_profile(3 - d)
        self.y, self.x = np.mgrid[0:256, 0:256] * self.px + self.px / 2
        s = Series(self.s["i_t"], self.s["i_r"], self.V, self.px, mask=self.mask, zero=self.zero)
        self.noise, self.level = s.sdboth, np.median(self.s["i_t"], (1, 2)) - self.zero

    def make(self, seed, strength, variant):
        rng = np.random.default_rng(1000 * self.d + seed)
        V, px = self.V, self.px
        p, size = evaluate.path(rng, V, self.mask, px), rng.uniform(0.8, 2.5)
        dy, dx = self.y - p[:, 0, None, None], self.x - p[:, 1, None, None]
        if variant == "other":
            extra = np.random.default_rng(5000 + seed); ang = extra.uniform(0, np.pi)
            step = p[V < -1.2].mean(0) - p[V >= -1.2].mean(0); step /= np.hypot(*step)
            q = p + np.outer(V < -1.2, 2 * step)                         # 3 + 2 = 5 nm; kept only if it stays in free space
            j, i = np.clip((q / px).astype(int), 0, 255).T
            if not self.mask[np.arange(len(V)), j, i].any() and (q[:, 1] > 8).all() and (q[:, 1] < 78).all():
                p = q; dy, dx = self.y - p[:, 0, None, None], self.x - p[:, 1, None, None]
            u, v = dy * np.sin(ang) + dx * np.cos(ang), dy * np.cos(ang) - dx * np.sin(ang)
            r = np.hypot(u / 1.4, v * 1.4) / (1.5 * size)
            spot = (r < 1).astype(np.float32)
            spot[V < -1.2] = ((r > .5) & (r < 1.2))[V < -1.2]
            spot = np.array([gaussian_filter(k, .3 / px) for k in spot])   # 0.3 nm: sharp for the tip, not for the filter
        else:
            spot = np.exp(-(dy ** 2 + dx ** 2) / 2 / size ** 2).astype(np.float32)
        c = strength * np.array([self.prof[v] for v in V])
        maps = [self.zero + (self.s[k] - self.zero) * (1 + c[:, None, None] * spot) for k in ("i_t", "i_r")]
        return p, np.abs(c * self.level) > 3 * self.noise, maps

    def zs(self, maps):
        z = baseline.zmaps(*maps, self.px, self.mask | ~usable(self.mask.shape[1:], self.px))
        S = Series(*maps, self.V, self.px, mask=self.mask, zero=self.zero)
        return z, np.where(S.mask, 0, S.z()), S


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "tune":
        A = Scene(sys.argv[2], 1); got = {}
        for seed in range(100, 112):
            for st in (0.2, 0.4, 1.0):
                p, vis, maps = A.make(seed, st, "same"); z, f, S = A.zs(maps)
                for name, m, px in (("line median", z, A.px), ("same-line filter", f, S.h)):
                    for th, r in itertools.product((2, 2.5, 3, 4, 5, 6), (4, 6, 8)):
                        got.setdefault(name, {}).setdefault((th, r), []).append((np.hypot(*(follow(m, px, th, r) - p).T) < 2).mean())
        best = {n: max(g, key=lambda k: np.mean(g[k])) for n, g in got.items()}
        print({n: (best[n], round(float(np.mean(got[n][best[n]])), 3)) for n in best}); CHOICE.write_text(json.dumps(best))
    elif what == "run":
        best, A, variant = json.loads(CHOICE.read_text()), Scene(sys.argv[2], 2), sys.argv[3]
        with open(OUT / f"series_baseline_{variant}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow("seed,strength,method,share_all,share_visible,share_hidden".split(","))
            for seed in range(int(sys.argv[4])):
                for st in (0.2, 0.4, 1.0):
                    p, vis, maps = A.make(seed, st, variant); z, f, S = A.zs(maps)
                    res = {"threshold per scan": baseline.track(z, A.px)[0], "series, line median": follow(z, A.px, *best["line median"]),
                           "series, same-line filter": follow(f, S.h, *best["same-line filter"])}
                    if st == 0.2 and variant == "same":                    # the tracker refuses weak defects; here it must answer, like the simple method
                        e = aligned(S, np.zeros((S.n, 2)))
                        res["tracker, refusal switched off"] = hmm(S, anchor=peaks(e, S, 0, (0, 0))[0][:2])["pos"]
                    if variant != "same":                                  # for 'same' the tracker's numbers are in injection_set2.csv
                        off, t, _ = find(S); res["tracker"] = t["pos"] if off else np.full((len(p), 2), 1e3)
                    for name, q in res.items():
                        ok = np.hypot(*(q - p).T) < 2
                        w.writerow([seed, st, name, *np.round([ok.mean(), ok[vis].mean() if vis.any() else np.nan, ok[~vis].mean()], 4)])
                    fh.flush()
    elif what == "real":                                               # real defect 1: distance between the simple method and the tracker
        best = json.loads(CHOICE.read_text())["same-line filter"]
        for d in (1, 2):
            s, V, px, zero, _ = load(sys.argv[2], d); S = Series(s["i_t"], s["i_r"], V, px, zero=zero)
            z = np.where(S.mask, 0, S.z()); t = find(S)[1]
            a = follow(z, S.h, *best); y, x = np.indices(z.shape[1:]) * S.h
            e = np.hypot(*(a - t["pos"]).T); k = t["sd"] < 1
            if np.median(e) > 10:                                      # it started on the other defect: close that one and repeat
                z[:, np.hypot(y - np.median(a[:, 0]), x - np.median(a[:, 1])) < 12] = 0; e = np.hypot(*(follow(z, S.h, *best) - t["pos"]).T)
            print(f"series {d}, real defect 1: simple method and tracker differ by {np.median(e):.2f} nm (median), 95 % within {np.percentile(e, 95):.2f} nm")
    else:
        rows = list(csv.DictReader(open(OUT / f"series_baseline_{sys.argv[2]}.csv")))
        for st, name in itertools.product(("0.2", "0.4", "1.0"), dict.fromkeys(r["method"] for r in rows)):
            q = np.array([[float(r[k]) for k in ("share_all", "share_visible", "share_hidden")] for r in rows if r["strength"] == st and r["method"] == name])
            if not len(q): continue
            print(f"{sys.argv[2]:6s} strength {st}  {name:26s} n={len(q)}  correct within 2 nm: all {q[:,0].mean():.2f}  visible {np.nanmean(q[:,1]):.2f}  hidden {q[:,2].mean():.2f}")
