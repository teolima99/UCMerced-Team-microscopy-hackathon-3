"""Real data: find and follow the defects of the four series, write their I-V curves and the bias ranges where they are lost.

python analyse.py DATA_DIR            (DATA_DIR holds "Dataset 1" ... "Dataset 4"); writes results/*.csv and results/summary.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from cafm_io import read_set
from tracker import Series, find, centre, COMMON

OUT = Path(__file__).parent / "results"
DISC = 2.0                  # nm, the current of a defect is the mean inside this radius
FAR = (8.0, 14.0)           # nm, its background: same scan lines, this far on both sides
ROUND = 0.5                 # a centre is accepted if a round shape explains this share of the variance


def load(root, d):
    s, m = read_set(root, d)
    V = np.array([round(x["SurfaceVoltage"], 1) + 0.0 for x in m])
    px = m[0]["ScanSize"] * 1e9 / s["i_t"].shape[2]
    zero = float(np.median(s["i_t"][V == 0]))          # amplifier reading at zero bias, nA
    return s, V, px, zero, np.array([x["Seconds"] for x in m])


def measure(im, px, c, others=()):
    """Mean contrast in the disc around c against the same lines, and that background (nA)."""
    ny, nx = im.shape
    y, x = (np.arange(ny) + .5) * px, (np.arange(nx) + .5) * px
    far = FAR if nx * px > 30 else (4.0, 10.0)
    rows = np.nonzero(np.abs(y - c[0]) < DISC)[0]
    if len(rows) < DISC / px or not (0 < c[1] < nx * px):
        return np.nan, np.nan
    dx = x - c[1]
    free = np.ones(nx, bool)
    for o in others:
        if abs(o[0] - c[0]) < 10:
            free &= np.abs(x - o[1]) > 8
    sides = [free & (dx > far[0]) & (dx < far[1]), free & (dx < -far[0]) & (dx > -far[1])]
    sides = [s for s in sides if s.sum() * px > 0.8]
    if not sides:
        return np.nan, np.nan
    strip = im[rows]
    bg = np.mean([strip[:, s].mean(1) for s in sides], 0)
    inside = np.hypot((y[rows] - c[0])[:, None], dx[None]) < DISC
    w = inside.sum(1)
    return float(((strip * inside).sum(1) - bg * w).sum() / w.sum()), float((bg * w).sum() / w.sum())


def refine(s, V, px, offsets, track):
    """Group position per bias from the symmetry centres of the defects that are round and clear; else the tracker."""
    pos, sd, how = track["pos"].copy(), track["sd"].copy(), np.array(["tracker"] * len(V), dtype=object)
    wide = s["i_t"].shape[2] * px > 30
    if not wide:                       # a 10 nm image does not contain enough of the defect for a symmetry centre
        return pos, sd, how, []
    log = []
    for i in range(0, len(V), 2):      # the two scans of one bias together
        im = gaussian_filter(np.mean([s[k][j] for k in ("i_t", "i_r") for j in (i, i + 1)], 0), 0.3 / px)
        good = []
        for k, o in enumerate(offsets):
            c, share = centre(im, px, track["pos"][i:i + 2].mean(0) + np.array(o[:2]))
            log.append((i, k, V[i], *c, share))
            if share > ROUND:
                good.append(c - np.array(o[:2]))
        if good:
            pos[i:i + 2] = np.mean(good, 0)
            sd[i:i + 2] = 0.5 if len(good) == 1 else max(0.2, np.std(good, 0).max())
            how[i:i + 2] = "centre"
    return pos, sd, how, log


def quiet_spots(shape, px, pos, offsets, n=80, seed=0):
    """Positions that never come close to a defect: they tell what the measurement gives where there is nothing."""
    rng, out = np.random.default_rng(seed), []
    w, h = shape[1] * px, shape[0] * px
    while len(out) < n:
        c = np.array([rng.uniform(3, h - 3), rng.uniform(15, w - 15)])
        if all(np.hypot(*(pos + np.array(o[:2]) - c).T).min() > 10 for o in offsets):
            # its background must not touch a defect either
            if all((np.abs(pos[:, 0] + o[0] - c[0]).min() > 10) for o in offsets):
                out.append(c)
    return out


def slope(V, I):
    """dI/dV by a straight line through 5 neighbouring bias steps."""
    g = np.full(len(V), np.nan)
    for i in range(2, len(V) - 2):
        g[i] = np.polyfit(V[i - 2:i + 3], I[i - 2:i + 3], 1)[0]
    return g


def analyse(root, d):
    s, V, px, zero, t = load(root, d)
    S = Series(s["i_t"], s["i_r"], V, px, zero=zero)
    offsets, track, emap = find(S)
    pos, sd, how, log = refine(s, V, px, offsets, track)
    n, K = len(V), len(offsets)
    wide = s["i_t"].shape[2] * px > 30
    A, B = np.full((K, n, 2), np.nan), np.full((K, n, 2), np.nan)
    for k, o in enumerate(offsets):
        for i in range(n):
            c = pos[i] + np.array(o[:2])
            rest = [pos[i] + np.array(q[:2]) for q in offsets if q is not o]
            for j, ch in enumerate(("i_t", "i_r")):
                A[k, i, j], B[k, i, j] = measure(s[ch][i], px, c, rest)
    a, b = A.mean(2), B.mean(2) - zero
    if wide:
        spots = quiet_spots(s["i_t"].shape[1:], px, pos, offsets)
        null = np.array([[np.mean([measure(s[ch][i], px, c)[0] for ch in ("i_t", "i_r")]) for c in spots] for i in range(n)])
        noise = 1.4826 * np.median(np.abs(null - np.median(null, 1, keepdims=True)), 1)
        zn = null / noise[:, None]
    else:                             # no free place: amplifier noise in the flat range and a share of the current
        flat = (V <= -0.9) & (V >= -1.4)
        noise = np.sqrt(np.nanstd(a[:, flat]) ** 2 + (np.where(V > 0, COMMON, 0.01) * np.nanmean(b, 0)) ** 2)
        null = zn = None
    z = a / noise
    seen = np.zeros((K, n), bool)     # both scans of the bias, each on its own, with the same sign
    for i in range(0, n, 2):
        seen[:, i] = seen[:, i + 1] = (np.abs(z[:, i:i + 2]).min(1) > 3) & (z[:, i] * z[:, i + 1] > 0)
    located = sd < 1.0
    out = dict(set=d, px_nm=px, zero_pA=zero * 1e3, scans=n, saturated=int((np.abs(s["i_t"]) > 19.5).sum() + (np.abs(s["i_r"]) > 19.5).sum()),
               max_abs_nA=float(max(np.abs(s["i_t"]).max(), np.abs(s["i_r"]).max())),
               defects=[dict(id=k + 1, offset_nm=[round(float(v), 2) for v in o[:2]], evidence=round(o[2], 1)) for k, o in enumerate(offsets)])
    if zn is not None:
        pair = (np.abs(zn[0::2]) > 3) & (np.abs(zn[1::2]) > 3) & (zn[0::2] * zn[1::2] > 0)
        out["false_seen_share"] = float(pair.mean())
    with open(OUT / f"track_set{d}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "time_s", "bias_V", "y_nm", "x_nm", "sd_nm", "method", "tracker_y", "tracker_x", "tracker_sd"])
        for i in range(n):
            w.writerow([i, round(t[i] - t[0]), V[i], *np.round(pos[i], 3), round(sd[i], 3), how[i], *np.round(track["pos"][i], 3), round(track["sd"][i], 3)])
    with open(OUT / f"centres_set{d}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "defect", "bias_V", "y_nm", "x_nm", "round_share"])
        w.writerows([[r[0], r[1] + 1, r[2], *np.round(r[3:], 3)] for r in log])
    with open(OUT / f"iv_set{d}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["defect", "bias_V", "background_nA", "defect_nA", "contrast_pA_scan1", "contrast_pA_scan2", "noise_pA",
                    "ratio_scan1", "ratio_scan2", "dIdV_background_nS", "dIdV_defect_nS", "seen", "position_known"])
        for k in range(K):
            v = V[::2]
            bg, df = b[k].reshape(-1, 2).mean(1), (a[k] + b[k]).reshape(-1, 2).mean(1)
            o = np.argsort(v)
            gb, gd = np.empty(len(v)), np.empty(len(v))
            gb[o], gd[o] = slope(v[o], bg[o]), slope(v[o], df[o])
            for i in o[::-1]:
                r = (a[k] + b[k])[2 * i:2 * i + 2] / b[k][2 * i:2 * i + 2]
                w.writerow([k + 1, v[i], *np.round([bg[i], df[i]], 6), *np.round(a[k][2 * i:2 * i + 2] * 1e3, 3), round(noise[2 * i:2 * i + 2].mean() * 1e3, 3),
                            *np.round(r, 4), *np.round([gb[i], gd[i]], 5), int(seen[k, 2 * i]), int(located[2 * i:2 * i + 2].all())])
        for k in range(K):
            v = V[::2]
            out["defects"][k]["seen_V"] = sorted(v[seen[k, ::2]].tolist())
            out["defects"][k]["not_seen_V"] = sorted(v[~seen[k, ::2]].tolist())
    out["position_not_known_V"] = sorted(set(V[~located].tolist()))
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    res = []
    for d in (1, 2, 3, 4):
        res.append(analyse(sys.argv[1], d))
        print(json.dumps(res[-1]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
