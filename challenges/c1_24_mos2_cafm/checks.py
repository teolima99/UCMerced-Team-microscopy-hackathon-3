"""Checks on the real data, after analyse.py: python checks.py DATA_DIR > results/checks.txt"""
import csv, json, sys
import numpy as np
from analyse import load, measure, OUT, DISC, slope
from tracker import Series, find
import baseline

root = sys.argv[1]
info = json.loads((OUT / "summary.json").read_text())


def rows(name):
    return list(csv.DictReader(open(OUT / name)))


def col(r, k):
    return np.array([float(x[k]) for x in r])


print("1. Does the current repeat, and does the ratio defect / background repeat? (bias +0.5 V and above)")
iv = {d: rows(f"iv_set{d}.csv") for d in (1, 2, 3, 4)}
typical = lambda a: float(np.exp(np.median(np.abs(np.log(a)))))
data = {}
for d in (1, 2):
    s, V, px, zero, _ = load(root, d)
    pos = np.array([[float(r["y_nm"]), float(r["x_nm"])] for r in rows(f"track_set{d}.csv")])
    off = [np.array(q["offset_nm"]) for q in info[d - 1]["defects"]]
    m = np.array([[[measure(s[c][i], px, pos[i] + o, [pos[i] + q for q in off if q is not o]) for c in ("i_t", "i_r")] for i in range(len(V))] for o in off])
    data[d] = (s, V, px, zero, pos, off, m)
    bg = m[..., 1] - zero
    ratio = (m[..., 0] + bg) / bg
    up = V >= 0.5
    for k in range(len(off)):
        b, r = bg[k].mean(1)[up].reshape(-1, 2), ratio[k].mean(1)[up].reshape(-1, 2)
        print(f"  set {d} defect {k+1}: first against second scan, typical factor: background current {typical(b[:,0]/b[:,1]):.3f}, ratio {typical(r[:,0]/r[:,1]):.3f};"
              f" trace against retrace: ratio {typical(ratio[k][up,0]/ratio[k][up,1]):.3f}")
for k in ("1", "2"):
    a, b = [[r for r in iv[d] if r["defect"] == k and float(r["bias_V"]) >= 0.5] for d in (1, 2)]
    ba, bb = col(a, "background_nA"), col(b, "background_nA")
    ra, rb = [(col(q, "ratio_scan1") + col(q, "ratio_scan2")) / 2 for q in (a, b)]
    print(f"  set 1 against set 2, defect {k}: background current, factor {np.exp(np.median(np.log(ba/bb))):.2f} (largest {np.max(ba/bb):.1f}); ratio, factor {np.exp(np.median(np.log(ra/rb))):.2f}, range {np.min(ra/rb):.2f} to {np.max(ra/rb):.2f}")
    # the same at equal background current instead of equal bias
    o = np.argsort(ba)
    lo, hi = max(ba.min(), bb.min()), min(ba.max(), bb.max())
    use = (bb > lo) & (bb < hi)
    f = np.interp(np.log(bb[use]), np.log(ba[o]), ra[o]) / rb[use]
    print(f"      at equal background current: factor {np.exp(np.median(np.log(f))):.2f}, range {f.min():.2f} to {f.max():.2f}")

print("\n2. Position of the pattern at strong negative bias against weak negative bias (nm; + x is to the right, + y down)")
for d in (1, 2):
    c = rows(f"centres_set{d}.csv")
    for k in ("1", "2"):
        q = [r for r in c if r["defect"] == k and float(r["round_share"]) > .5]
        v, p = col(q, "bias_V"), np.c_[col(q, "x_nm"), col(q, "y_nm")]
        s_, w_ = (v <= -1.6), (v <= -.2) & (v >= -.8)
        if s_.sum() and w_.sum():
            print(f"  set {d} defect {k}: dx, dy = {np.round(p[s_].mean(0) - p[w_].mean(0), 2)}  ({s_.sum()} and {w_.sum()} biases)")
for d in (3, 4):
    t = rows(f"track_set{d}.csv")
    v, p, sd = col(t, "bias_V"), np.c_[col(t, "x_nm"), col(t, "y_nm")], col(t, "sd_nm")
    s_, w_ = (v <= -1.9), (v <= -.3) & (v >= -.6)
    print(f"  set {d} (tracker only): dx, dy = {np.round(p[s_].mean(0) - p[w_].mean(0), 2)}")
print("  ordinary drift for comparison, largest change of position between scans at +0.5 V or above:")
for d in (1, 2):
    t = rows(f"track_set{d}.csv")
    v, p, tm = col(t, "bias_V"), np.c_[col(t, "x_nm"), col(t, "y_nm")], col(t, "time_s")
    u = v >= .5
    print(f"    set {d}: x {np.ptp(p[u,0]):.2f} nm, y {np.ptp(p[u,1]):.2f} nm in {np.ptp(tm[u]):.0f} s")

print("\n3. Is the contrast a copy of the topography? Mean of all 82 scans in the frame of the defect (same measure as the current)")
for d in (1, 2):
    s, V, px, zero, pos, off, m = data[d]
    rng = np.random.default_rng(0)
    for k, o in enumerate(off):
        for name, ch in (("height", ("h_t", "h_r")), ("z sensor", ("z_t", "z_r")), ("deflection", ("d_t", "d_r"))):
            val = lambda q: np.nanmean([measure(s[c][i], px, pos[i] + q, ())[0] for c in ch for i in range(0, len(V))])
            here = val(o)
            free = []
            while len(free) < 25:
                q = np.array([rng.uniform(5, 80), rng.uniform(16, 70)]) - pos.mean(0)
                if min(np.hypot(*(q - w)) for w in off) > 12:
                    free.append(val(q))
            print(f"  set {d} defect {k+1} {name:10s}: {here*1e3:7.1f} pm; elsewhere {np.mean(free)*1e3:6.1f} +- {np.std(free)*1e3:.1f} pm")

print("\n4. Tracker fed with one scan direction only: distance between the two tracks")
for d in (1, 2):
    s, V, px, zero = data[d][:4]
    S = Series(s["i_t"], s["i_r"], V, px, zero=zero)
    ta, tb = [find(S, which=w) for w in (0, 1)]
    e = np.hypot(*(ta[1]["pos"] - tb[1]["pos"]).T)
    known = (ta[1]["sd"] < 1) & (tb[1]["sd"] < 1)
    print(f"  set {d}: defects {len(ta[0])} and {len(tb[0])}; median {np.median(e[known]):.2f} nm, 95 % {np.percentile(e[known],95):.2f} nm where both say the position is known ({known.sum()} scans), {np.median(e[~known]) if (~known).any() else 0:.2f} nm elsewhere")

print("\n5. Real defects with the simple methods")
for d in (1, 2):
    s, V, px, zero, pos, off, m = data[d]
    z = baseline.zmaps(s["i_t"], s["i_r"], px, np.zeros(s["i_t"].shape, bool))
    yy, xx = np.mgrid[0:z.shape[1], 0:z.shape[2]] * px + px / 2
    for k, o in enumerate(off):
        hit = np.array([np.abs(z[i][np.hypot(yy - pos[i, 0] - o[0], xx - pos[i, 1] - o[1]) < 2]).max() > baseline.THRESHOLD for i in range(len(V))])
        ours = np.array([r["seen"] == "1" for r in iv[d] if r["defect"] == str(k + 1)])
        here = m[k, ..., 0].mean(1)
        still = np.array([np.mean([measure(s[c][i], px, pos[0] + o, ())[0] for c in ("i_t", "i_r")]) for i in range(len(V))])
        last = np.arange(len(V)) >= len(V) // 2
        strong = np.abs(here) > 2e-3
        print(f"  set {d} defect {k+1}: visible in both scans at {ours.sum()} of 41 biases; threshold per scan {np.sum(hit[::2] & hit[1::2])}; "
              f"without drift correction the contrast in the second half of the series is {100 * np.median((still / here)[last & strong]):.0f} % of the corrected one (median), worst {100 * np.min((still / here)[last & strong]):.0f} %")
