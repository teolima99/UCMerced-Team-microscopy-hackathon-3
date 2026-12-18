"""python limit.py experimental|unused : is a column lost by the cleaning, or only dropped by the finder's brightness limit?

The kit's finder ignores every peak below 25 % of the brightness range. Here the same finder runs a second time with the limit at 1/16
(the same choice of peaks as taking the square root of the brightness first). Nothing else changes.
experimental: the 10 real images. The limit 1/16 was chosen after looking at them, so this explains, it is not a blind score.
unused: the synthetic scenes 30 to 229 of the same archive (200 scenes, 12 noise levels), never used before; the limit was fixed before this run.
Writes results/limit_<which>.csv and, for the real images, results/lost_columns.csv (one row per reference column)."""
import csv, sys
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from evaluate import direct, localization_metrics, match_coordinates, pooled, predict

LIMITS = (.25, 1 / 16)


def scaled(I): lo, hi = np.percentile(I, [1, 99]); return (I - lo) / max(hi - lo, 1e-12)                  # as the kit's finder does
def inside(p, e=3): return p[((p > e) & (p < 127 - e)).all(1)]


def ways(img):
    d = direct(img); w = {}
    for t in LIMITS: w["raw", t] = predict(img, threshold=t)["xy"]; w["smoothed", t] = predict(img, sigma=1., threshold=t)["xy"]; w["cleaned", t] = predict(d["clean"], threshold=t)["xy"]
    w["direct", "-"] = d["xy"]; return w, d["clean"]


def images(which):
    folder = "../../data/1.18/prepared/" + ("experimental" if which == "experimental" else "ladder-500")
    for m in csv.DictReader(open(folder + "/manifest.csv")):
        if which == "experimental" or 30 <= int(m["group_id"][-5:]) < 230:
            z = np.load(f"{folder}/{m['file']}"); yield m["image_id"], z["image"].astype(float), z["xy"], m["noise_level"]


if __name__ == "__main__":
    which = sys.argv[1]; R, cols, same, chance, rng = {}, [], [], [], np.random.default_rng(0)
    for n, (name, img, ref, noise) in enumerate(images(which)):
        W, clean = ways(img)
        for k, xy in W.items():
            for area, p, q in (("whole image", xy, ref), ("without 3 px border", inside(xy), inside(ref))):
                for level in ("all", noise): R.setdefault((level, area, *k), []).append(localization_metrics(p, q))
        if which != "experimental":
            if n % 600 == 599: print(n + 1, flush=True)
            continue
        A, B = scaled(img), scaled(clean); hit = {k: dict(zip(p[:, 1], d)) for k, xy in W.items() for p, d in [match_coordinates(xy, ref)]}
        peaks = np.argwhere(B == maximum_filter(B, 3))[:, ::-1]; near = lambda p: np.hypot(*(peaks - p).T).min() <= 2
        for c, p in enumerate(ref):
            j, i = np.clip(np.round(p).astype(int), 0, 127); s = np.s_[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]
            cols.append([name.split("-")[2], *np.round(p, 2), *(int(c in hit[m, t]) for m in ("raw", "cleaned") for t in LIMITS), int(near(p)), round(A[s].max(), 3), round(B[s].max(), 3), round(uniform_filter(A, 3)[i, j], 3), round(uniform_filter(B, 3)[i, j], 3)])
            if all(c in hit[m, 1 / 16] for m in ("raw", "smoothed", "cleaned")) and c in hit["direct", "-"]: same.append([hit[m, 1 / 16][c] for m in ("raw", "smoothed", "cleaned")] + [hit["direct", "-"][c]])
        q = rng.uniform(4, 123, (4000, 2)); chance += [near(p) for p in q[np.hypot(*(q[:, None] - ref[None]).transpose(2, 0, 1)).min(1) > 4]]
    out = csv.writer(open(f"results/limit_{which}.csv", "w", newline="")); out.writerow("noise_level area image limit images missed extra f1 mean_error_px".split())
    for (level, area, m, t), r in sorted(R.items(), key=lambda q: (q[0][0] != "all", q[0][0], q[0][1] != "whole image")):
        if which == "experimental" and level != "all": continue
        p = pooled(r); row = [level, area, m, t, len(r), p["fn"], p["fp"], round(p["f1"], 4), round(p["mean_error_px"], 4)]; out.writerow(row)
        if level in ("all", "noise-00", "noise-11"): print(*row)
    if cols:
        w = csv.writer(open("results/lost_columns.csv", "w", newline="")); w.writerow("image x y raw_limit_025 raw_limit_006 cleaned_limit_025 cleaned_limit_006 peak_in_cleaned brightest_raw brightest_cleaned mean3x3_raw mean3x3_cleaned".split()); w.writerows(cols)
        c = np.array([r[3:] for r in cols], float); lost = c[:, 2] == 0
        print(f"columns {len(c)}; not found in the cleaned image {lost.sum()}, of these with a peak in it {int(c[lost, 4].sum())}, brightest pixel at most {c[lost, 6].max():.3f}; not found in raw {(c[:, 0] == 0).sum()}")
        print(f"chance: a random place more than 4 px from any column has a peak within 2 px in {np.mean(chance):.2f} of {len(chance)} cases")
        g = lost & (c[:, 0] == 1); print(f"lost by cleaning, found in raw: {g.sum()}; median brightest pixel raw {np.median(c[g, 5]):.3f} cleaned {np.median(c[g, 6]):.3f}; mean of 3x3 pixels raw {np.median(c[g, 7]):.3f} cleaned {np.median(c[g, 8]):.3f}")
        print(f"error on the same {len(same)} columns, px: raw, smoothed, cleaned, direct", np.round(np.mean(same, 0), 3))
