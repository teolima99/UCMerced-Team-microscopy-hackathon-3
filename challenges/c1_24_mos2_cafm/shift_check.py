"""python shift_check.py DATA_DIR -> results/shift_check.csv and results/shift_check.txt
Why does the pattern sit further right at strong negative bias? Series 2 starts 94 s after series 1 ends, at the same -2 V, so both form one film in time.
Landmarks of each scan: the small spot with LESS current in defect 1 (it exists at both ends of the bias range) and the middle of defect 2 (below -1.5 V the
middle of its ring). Positions within a scan do not depend on drift between scans. Nothing here is fitted to a model of the shift."""
import csv, sys
import numpy as np
from scipy.ndimage import gaussian_filter
from analyse import load, OUT

START = {1: ((55, 57), (27, 24)), 2: ((52, 56), (25, 23))}      # nm, rough places read from the maps; the search radius is 6 nm


def landmarks(im, px, V, start):
    im = im * np.sign(V)                                                       # larger = more current
    im = im - np.median(im, 1, keepdims=True)
    y, x = np.indices(im.shape) * px + px / 2
    fine = gaussian_filter(im, .6 / px) - gaussian_filter(im, 2.5 / px)        # small spots only
    noise = 1.4826 * np.median(np.abs(fine - np.median(fine)))
    m = np.where(np.hypot(y - start[0][0], x - start[0][1]) < 6, -fine, -np.inf)
    j, i = np.unravel_index(m.argmax(), m.shape)
    g = gaussian_filter(im, .8 / px) * (1 if V < -1.5 else -1)                 # ring: more current; otherwise the spot: less current
    w = np.where(np.hypot(y - start[1][0], x - start[1][1]) < 8, np.clip(g, 0, None), 0)
    strong = w.max() / (1.4826 * np.median(np.abs(g - np.median(g))))
    w = np.where(w > .4 * w.max(), w, 0)
    return (y[j, i], x[j, i], m[j, i] / noise), ((w * y).sum() / w.sum(), (w * x).sum() / w.sum(), strong)


rows, t0 = [], None
for d in (1, 2):
    s, V, px, zero, t = load(sys.argv[1], d)
    t0 = t[0] if t0 is None else t0
    for n in range(len(V)):
        if abs(V[n]) < .15:
            continue
        a, b = landmarks((s["i_t"][n] + s["i_r"][n]) / 2, px, V[n], START[d])
        rows.append([d, n, t[n] - t0, V[n], *a, *b])
R = np.array(rows)
with open(OUT / "shift_check.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("series,scan,time_s,bias_V,y1_nm,x1_nm,strength1,y2_nm,x2_nm,strength2".split(",")); w.writerows([[int(r[0]), int(r[1]), round(r[2]), r[3], *np.round(r[4:], 2)] for r in R])
clear1, clear2 = R[:, 6] > 7, R[:, 9] > 7
out = []
for d in (1, 2):
    for name, lo, hi in (("strong negative (-2.0 to -1.7 V)", -2.05, -1.65), ("weak negative (-0.7 to -0.3 V)", -.75, -.25), ("+0.5 to +2 V", .45, 2.05)):
        q = (R[:, 0] == d) & (R[:, 3] > lo) & (R[:, 3] < hi)
        for k, (c, cy, cx) in enumerate(((clear1, 4, 5), (clear2, 7, 8)), 1):
            p = R[q & c]
            if len(p) > 1:
                out.append(f"series {d} defect {k} {name:34s}: x {p[:, cx].mean():6.2f} (first {p[0, cx]:.2f}, last {p[-1, cx]:.2f})  y {p[:, cy].mean():6.2f}  in {len(p)} scans, {p[0, 2]:.0f} to {p[-1, 2]:.0f} s")
both = clear1 & clear2
for name, lo, hi in (("strong negative", -2.05, -1.65), ("weak negative", -.75, -.25), ("+0.5 to +2 V", .45, 2.05)):
    for d in (1, 2):
        q = both & (R[:, 0] == d) & (R[:, 3] > lo) & (R[:, 3] < hi)
        if q.sum():
            dx = R[q, 5] - R[q, 8]
            out.append(f"distance in x between the defects, series {d}, {name}: {dx.mean():.2f} +- {dx.std():.2f} nm ({q.sum()} scans)")
# departure from a smooth drift: straight line in time between the last clear weak-negative scans of series 1 and the first ones of series 2
weak = (R[:, 3] > -.75) & (R[:, 3] < -.25)
for k, (c, cy, cx) in enumerate(((clear1, 4, 5), (clear2, 7, 8)), 1):
    p, q, s_ = R[weak & c & (R[:, 0] == 1)][-4:], R[weak & c & (R[:, 0] == 2)][:4], R[c & (R[:, 3] < -1.65)]
    for name, col in (("x", cx), ("y", cy)):
        line = np.interp(s_[:, 2], [p[:, 2].mean(), q[:, 2].mean()], [p[:, col].mean(), q[:, col].mean()])
        dep = s_[:, col] - line
        out.append(f"defect {k}, strong negative bias, distance in {name} from a smooth drift: {dep.mean():.2f} nm (range {dep.min():.2f} to {dep.max():.2f}, {len(dep)} scans); at -2.0 V {dep[np.abs(s_[:, 3] + 2) < .05].mean():.2f}, at -1.7 or -1.8 V {dep[s_[:, 3] > -1.85].mean():.2f}")
# a force between tip and sample grows as V^2 and would act at +2 V too
for k, (c, cx) in enumerate(((clear1, 5), (clear2, 8)), 1):
    f = lambda lo, hi: R[c & (R[:, 0] == 2) & (R[:, 3] > lo) & (R[:, 3] < hi)][:, cx].mean()
    out.append(f"defect {k}, series 2, x at +1.8 to +2 V minus x at +0.5 to +1 V: {f(1.75, 2.05) - f(.45, 1.05):.2f} nm")
# trace against retrace: friction or a slow amplifier would move them apart
for d in (1, 2):
    s, V, px, zero, t = load(sys.argv[1], d)
    for name, lo, hi in (("strong negative", -2.05, -1.65), ("weak negative", -.75, -.25)):
        dd = []
        for n in np.nonzero((V > lo) & (V < hi))[0]:
            a, b = [landmarks(s[k][n], px, V[n], START[d])[1] for k in ("i_t", "i_r")]
            if min(a[2], b[2]) > 5: dd.append(a[1] - b[1])
        out.append(f"trace minus retrace, defect 2, series {d}, {name}: {np.mean(dd):.2f} +- {np.std(dd):.2f} nm ({len(dd)} scans)")
(OUT / "shift_check.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
