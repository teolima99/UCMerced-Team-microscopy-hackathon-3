"""Which lines can be skipped in the NEXT frame? Decided before the frame starts, from the previous frames only.

Closed loop: no frame is ever seen complete. Frame 1 of a sequence is measured on evenly spaced lines; from then on the
rule sees only its own filled-in frames and their uncertainty, names the lines to measure in the next frame, and the rest is filled.

Rule ("planned"): the cost of skipping all lines between i and j is what straight interpolation would have got wrong there in
the last filled frame, plus the variance of that frame where it was itself filled in, plus `prior` times the average cost of a gap
of that length (from the tuning recordings). The cheapest set of K lines is found exactly by dynamic programming.

usage: python next_frame.py tune            grid on the tuning recordings only, writes results/next_frame_params.json
       python next_frame.py test            frozen parameters, all recordings, with and without our choices about the data, writes results/next_frame_rows.csv and prints the tables
Only numpy, scipy, Pillow are needed (no network)."""
import os, re, sys, csv, json, datetime as dt, itertools, multiprocessing as mp
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA", os.path.join(HERE, "../../data/1.2/Images"))
G = 41                                     # longest step between two measured lines that the rule may plan
BUDGETS = (.15, .25, .4, .5)               # share of the lines that is measured


def norm01(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def recording(t):
    """Recordings by the clock, not by calendar day: the run of June 9-11, 2020 has no pause at midnight, nor has that of June 16-17."""
    d = t.strftime("%Y-%m-%d")
    return {"2020-06-04": "A", "2020-06-05": "A", "2020-06-09": "B", "2020-06-10": "B", "2020-06-11": "B",
            "2020-06-16": "C", "2020-06-17": "C"}.get(d, "D " + d)


def same_lines(a, b):
    """Share of the lines of a that are the lines of b, up to a scale: not a new measurement."""
    if b is None or a.shape != b.shape: return 0.
    a, b = (z - z.mean(1, keepdims=True) for z in (a.astype(float), b.astype(float))); n = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return float(np.mean((a * b).sum(1) > .99999 * np.maximum(n, 1e-9)))


def patched(a):
    """Scan broken off and shown over an older one: one line away from the border jumps by more than a tenth of the full range."""
    return bool((np.abs(np.diff(a.astype(float), axis=0)).mean(1)[4:-4] > .1 * np.ptp(a)).any())


def sequences(crop=0, keep_stopped=False, keep_repeats=False, drop_patched=False):
    """list of (recording, [names], [frames]); a sequence breaks after a pause of more than 4 frame numbers or 100 minutes.
    Left out: a file that repeats more than half of the lines of the one before it (the same scan saved twice: its "previous frame" would be the answer),
    and the scan that stopped after a few lines. drop_patched: also leave out images made of two scans."""
    fr, raw = [], None
    for f in sorted(os.listdir(DATA)):
        m = re.match(r"(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d)__(\d+)", f)
        if not m or "newedit" in f: continue
        a = np.array(Image.open(os.path.join(DATA, f)))
        if a.ndim == 3:
            if not (a[..., 0] == a[..., 1]).all(): continue
            a = a[..., 0]
        if not keep_stopped and (a.std(1) == 0).mean() > .5: continue                           # scan stopped after a few lines (one file: 2020-06-17, frame 86)
        twice, raw = same_lines(a, raw) > .5, a
        if twice and not keep_repeats or drop_patched and patched(a): continue
        a = norm01(a); a = a[crop:len(a) - crop]; t = dt.datetime.fromisoformat(f"{m[1]} {m[2]}:{m[3]}:{m[4]}")
        fr.append((t, int(m[5]), f, a))
    out, last = [], None
    for t, n, f, a in fr:
        if last is None or recording(t) != recording(last[0]) or not 0 < n - last[1] <= 4 or (t - last[0]).total_seconds() > 6000 or a.shape != last[2]:
            out.append((recording(t), [], []))
        out[-1][1].append(f); out[-1][2].append(a); last = (t, n, a.shape)
    return [s for s in out if len(s[1]) > 1]


# ------------------------------------------------------------------ filling
def linear(x, rows):
    """Straight interpolation between measured lines, along each column; constant beyond the ends."""
    H = len(x); r = np.arange(H); k = np.searchsorted(rows, r, "right") - 1
    a = rows[np.clip(k, 0, len(rows) - 1)]; b = rows[np.clip(k + 1, 0, len(rows) - 1)]
    w = np.where(b > a, (r - a) / np.maximum(b - a, 1), 0.)[:, None]
    return ((1 - w) * x[a] + w * x[b]).astype(np.float32)


def fill(x, rows, prev=None, beta=0.):
    """Linear, plus `beta` times the fine detail that the previous frame had between the same lines."""
    y = linear(x, rows)
    if prev is not None and beta: y = y + beta * (prev - linear(prev, rows))
    y = np.clip(y, 0, 1); y[rows] = x[rows]
    return y


# ------------------------------------------------------------------ cost of a gap, and the cheapest plan
def gap_cost(p, v):
    """C[i, g]: squared error per column if the lines i+1 .. i+g-1 are skipped. v: variance of each line of p (H,).
    Also the cost of skipping everything before line j (top) or after line i (bottom)."""
    H = len(p); C = np.full((H, G), np.inf); C[:H - 1, 1] = 0
    for g in range(2, G):
        n = H - g
        if n <= 0: break
        c = np.zeros(n)
        for k in range(1, g):
            w = k / g; c += ((p[k:k + n] - (1 - w) * p[:n] - w * p[g:g + n]) ** 2).mean(1) + v[k:k + n]
        C[:n, g] = c
    top, bot = np.full(H, np.inf), np.full(H, np.inf)
    for j in range(min(G, H)):
        top[j] = ((p[:j] - p[j]) ** 2).mean(1).sum() + v[:j].sum() if j else 0
        i = H - 1 - j; bot[i] = ((p[i + 1:] - p[i]) ** 2).mean(1).sum() + v[i + 1:].sum() if j else 0
    return C, top, bot


def smooth_cost(C, top, bot, s):
    """The cell moves between frames: average the cost over gaps shifted by a few lines."""
    if not s: return C, top, bot
    D = C.copy(); H = len(C)
    for g in range(2, G):
        if H - g > 0: D[:H - g, g] = gaussian_filter1d(C[:H - g, g], s, mode="nearest")
    return D, top, bot


def plan(C, top, bot, K):
    """Exactly K measured lines with the lowest summed cost (dynamic programming). Returns (lines, predicted cost)."""
    H = len(C); best = top.copy(); back = np.zeros((K, H), int)
    E = np.full((G, H), np.inf)
    for g in range(1, G): E[g, g:] = C[:H - g, g]
    for k in range(1, K):
        cand = np.full((G, H), np.inf)
        for g in range(1, G): cand[g, g:] = best[:H - g] + E[g, g:]
        back[k] = cand.argmin(0); best = cand.min(0)
    j = int(np.argmin(best + bot)); cost = float((best + bot)[j]); rows = [j]
    for k in range(K - 1, 0, -1):
        j = j - back[k][j]; rows.append(j)
    return np.array(rows[::-1]), cost


def even(H, K, shift=0.):
    """Evenly spaced lines, first and last included; shift moves the inner lines by a share of the step."""
    r = np.linspace(0, H - 1, K)
    if shift: r[1:-1] += shift * (r[1] - r[0])
    return np.unique(np.round(r).astype(int))


# ------------------------------------------------------------------ closed loop
def variance(rows, H, table):
    """Variance of each line of a filled frame: average squared error at that place in a gap of that length (tuning recordings)."""
    v = np.zeros(H)
    for a, b in zip(rows[:-1], rows[1:]):
        g = min(b - a, G - 1)
        for k in range(1, b - a): v[a + k] = table[g, min(k, g - 1)]
    v[:rows[0]] = table[G - 1].max(); v[rows[-1] + 1:] = table[G - 1].max()
    return v


def run(seq, frac, policy, beta, par, table):
    """One sequence under one policy. par = (prior, unc, smooth). Returns a list of dict, one per frame after the first."""
    rec, names, X = seq; H = len(X[0]); K = int(round(frac * H)); out = []
    prior = np.array([0 if g < 2 else table[g, 1:g].sum() for g in range(G)])
    rows = even(H, K); p = fill(X[0], rows); v = variance(rows, H, table); rng = np.random.default_rng(0)
    for t in range(1, len(X)):
        x = X[t]; pred = np.nan
        if policy == "copy": y = p_full = X[t - 1]                       # nothing measured: the true previous frame is repeated (generous)
        else:
            if policy == "even": rows = even(H, K)
            elif policy == "even, shifted": rows = even(H, K, .5 * (t % 2))
            elif policy == "random": rows = np.sort(rng.choice(H, K, replace=False))
            elif policy == "same plan for all":                          # fixed lines from the average cost of the tuning recordings: is it only the place in the image?
                if t == 1: rows = plan(*static_cost(H), K)[0]
            elif policy == "planned once" and t > 1: pass                # the plan made for frame 2 is kept: does it need renewing?
            else:                                                       # planned (from its own last frame) or hindsight (from the true frame: the limit)
                src, u = (x, 0 * v) if policy == "hindsight" else (p, par[1] * v)
                C, top, bot = gap_cost(src, u)
                if policy != "hindsight":
                    C, top, bot = smooth_cost(C, top, bot, par[2])
                    C = C + par[0] * prior[None]
                top[1:] = np.inf; bot[:-1] = np.inf                          # first and last line always measured, as in the even rule
                rows, pred = plan(C, top, bot, K)
            y = fill(x, rows, p, beta)
        miss = np.ones(H, bool)
        if policy != "copy": miss[rows] = False
        e = ((y - x) ** 2).mean(1)
        out.append(dict(recording=rec, name=names[t], budget=frac, policy=policy, beta=beta, measured=int((~miss).sum()), lines=H,
                        mse=float(e[miss].mean()), pred=pred / miss.sum(), first=int(0 in rows), rows=" ".join(map(str, rows))))
        p, v = y, variance(rows, H, table)
    return out


_static = {}


def static_cost(H):
    """Average gap cost at each line over the tuning recordings (first and last line always measured)."""
    if H not in _static:
        crop = ((200 if H <= 200 else 256) - H) // 2                    # the same lines cut as in the frames under test
        X = [a for s in sequences(crop) if s[0] in TUNE for a in s[2][::6] if len(a) == H]
        if not X:                                                       # 2022 frames have 256 lines, all tuning frames 200: stretch those
            X = [a[np.round(np.linspace(0, len(a) - 1, H)).astype(int)] for q in sequences(crop) if q[0] in TUNE for a in q[2][::6]]
        c = [gap_cost(a, np.zeros(H)) for a in X]
        C, top, bot = (np.mean([z[i] for z in c], 0) for i in range(3)); top[1:] = np.inf; bot[:-1] = np.inf
        _static[H] = (C, top, bot)
    return _static[H]


def gap_table(seqs):
    """table[g, k]: mean squared error of straight interpolation at place k of a gap of g lines."""
    T = np.zeros((G, G)); X = [a for s in seqs for a in s[2][::4]]
    for g in range(2, G):
        for k in range(1, g):
            w = k / g
            T[g, k] = np.mean([((a[k:len(a) - g + k] - (1 - w) * a[:-g] - w * a[g:]) ** 2).mean() for a in X])
    return T


def _job(a): return run(*a)


def many(jobs):
    with mp.Pool(int(os.environ.get("NPROC", 8))) as p: return [r for o in p.map(_job, jobs, chunksize=1) for r in o]


TUNE = ("A", "B")                           # recordings used for the table and the parameters; C and D are the test


def tune():
    S = [s for s in sequences() if s[0] in TUNE]; T = gap_table(S)
    S = [(s[0], s[1][:40], s[2][:40]) for s in S]
    print("tuning sequences", [(s[0], len(s[1])) for s in S], flush=True)
    res = []
    trial = [(pol, (0, 0, 0), b) for pol in ("even", "even, shifted") for b in (0., .3, .6)]
    trial += [("planned", q, b) for b in (0., .3, .6) for q in itertools.product((.01, .02, .05, .1, .3), (0., .1, .3, 1.), (1, 2, 3))]
    def score(pol, par, beta):
        r = many([(s, f, pol, beta, par, T) for s in S for f in (.15, .25, .5)])
        m = [np.mean([x["mse"] for x in r if x["budget"] == f]) * 1e3 for f in (.15, .25, .5)]
        res.append((float(np.mean(np.log(m))), pol, beta, par, m)); print(f"{res[-1][0]:.3f} {pol:14s} beta {beta} par {par} MSE x1e-3", np.round(m, 3), flush=True)
    for q in trial: score(*q)
    best = {pol: min(r for r in res if r[1] == pol) for pol in ("even", "even, shifted", "planned")}
    json.dump(dict(table=T.tolist(), **{k: dict(beta=b[2], par=b[3], score=b[0]) for k, b in best.items()}), open(f"{HERE}/results/next_frame_params.json", "w"))
    print("BEST", best)


RULES = ["copy", "random", "even", "even, shifted", "same plan for all", "planned once", "planned", "hindsight"]
SHOWN = {"copy": "copy the last frame, measure nothing", "random": "random lines", "even": "even lines, always the same", "even, shifted": "even lines, shifted every other frame",
         "same plan for all": "one fixed plan from the tuning recordings", "planned once": "planned from frame 1, never renewed", "planned": "PLANNED AGAIN FOR EVERY FRAME", "hindsight": "limit: planned on the frame itself"}


def ratio(X, f, base="even"):
    """frames, error of the plan / error of the baseline (means over the frames), share of frames where the plan is better, for budget f"""
    a, b = ({r["name"]: r["mse"] for r in X if r["policy"] == q and r["budget"] == f} for q in (base, "planned")); a, b = np.array([[a[k], b[k]] for k in a]).T
    return len(a), b.mean() / a.mean(), (b < a).mean(), a, b


def by_recording(rows):
    """The unit that counts is the recording, not the frame: frames of one night show the same cell."""
    rng = np.random.default_rng(0); print("\nplanned / even, one line per recording"); recs = sorted({r["recording"] for r in rows}); R = {}
    for c in recs:
        z = [ratio([r for r in rows if r["recording"] == c], f) for f in BUDGETS]; R[c] = [q[1] for q in z]
        print(f"   {c:13s}{'(tuning)' if c in TUNE else '        '} {z[0][0]:4d} frames  " + "  ".join(f"{f:.0%} {q[1]:.2f}" for f, q in zip(BUDGETS, z)))
    D = np.log([R[c] for c in recs if c[0] == "D"]); bt = np.exp([D[rng.integers(len(D), size=len(D))].mean(0) for _ in range(10000)]); lo, hi = np.percentile(bt, [2.5, 97.5], 0)
    print(f"   2022, {len(D)} days, every day counts once, geometric mean (95 % range, days drawn again): " + "  ".join(f"{f:.0%} {m:.2f} ({a:.2f}-{b:.2f})" for f, m, a, b in zip(BUDGETS, np.exp(D.mean(0)), lo, hi)))
    out = []
    for f in BUDGETS:                                                   # blocks of 6 frames (50 minutes): spread inside this one night only
        n, m, _, a, b = ratio([r for r in rows if r["recording"] == "C"], f); i = (rng.integers(n - 5, size=(10000, n // 6 + 1))[:, :, None] + np.arange(6)).reshape(10000, -1)[:, :n]
        lo, hi = np.percentile(b[i].mean(1) / a[i].mean(1), [2.5, 97.5]); out.append(f"{f:.0%} {m:.2f} ({lo:.2f}-{hi:.2f})")
    print("   C alone, range inside the night (blocks of 50 minutes drawn again; says nothing about another cell): " + "  ".join(out))


def choices():
    """Planned / even without our choices about the data, test recordings only."""
    P = json.load(open(f"{HERE}/results/next_frame_params.json")); T = np.array(P["table"]); print("\nour choices about the data, one by one: planned / even (share of frames better)")
    for crop, *o in ((3, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (3, 1, 0, 0), (0, 1, 0, 0), (3, 0, 1, 0), (3, 0, 0, 1)):
        S = [s for s in sequences(crop, *o) if s[0] not in TUNE]; rows = many([(s, f, q, P[q]["beta"], P["planned"]["par"], T) for s in S for f in BUDGETS for q in ("even", "planned")])
        print(f"   {crop} lines cut, stopped scan {'kept' if o[0] else 'left out'}, scans saved twice {'kept' if o[1] else 'left out'}, images made of two scans {'left out' if o[2] else 'kept'}")
        for t in "CD":
            z = [ratio([r for r in rows if r["recording"][0] == t], f) for f in BUDGETS]
            print(f"      {'June 16-17, 2020' if t == 'C' else '2022            '} {z[0][0]} frames: " + "  ".join(f"{f:.0%} {q[1]:.2f} ({q[2]:.0%})" for f, q in zip(BUDGETS, z)), flush=True)


def test(crop=0):
    P = json.load(open(f"{HERE}/results/next_frame_params.json")); T = np.array(P["table"]); S = sequences(crop)
    par = P["planned"]["par"]; beta = {"even": P["even"]["beta"], "even, shifted": P["even, shifted"]["beta"]}
    static_cost(200 - 2 * crop); static_cost(256 - 2 * crop)
    rows = many([(s, f, q, beta.get(q, P["planned"]["beta"]), par, T) for s in S for f in BUDGETS for q in RULES])
    more = many([(s, f, "even", beta["even"], par, T) for s in S if s[0] not in TUNE for f in np.arange(.1, .96, .05).round(2)])
    print(f"\nparameters (prior, unc, smooth) {par}, fine detail of the previous frame in the fill: {beta | {'planned': P['planned']['beta']}}; {crop} lines cut at top and bottom")
    part = {"C  (June 16-17, 2020)": lambda r: r == "C", "D  (2022, all days)": lambda r: r[0] == "D", "A+B  (tuning recordings, for comparison)": lambda r: r in TUNE}
    for title, sel in part.items():
        X = [r for r in rows if sel(r["recording"])]; n = len({r["name"] for r in X})
        print(f"\n{title}: {n} frames. Mean squared error x 0.001 on the lines not measured, by share of lines measured"); print(" " * 44 + "".join(f"{f:8.0%}" for f in BUDGETS))
        for q in RULES:
            print(f"{SHOWN[q]:44s}" + "".join(f"{np.mean([r['mse'] for r in X if r['policy'] == q and r['budget'] == f]) * 1e3:8.3f}" for f in BUDGETS))
        for f in BUDGETS:
            a, b = ({r["name"]: r["mse"] for r in X if r["policy"] == q and r["budget"] == f} for q in ("even", "planned")); k = list(a); ra = np.array([b[i] / a[i] for i in k])
            prd = [(r["pred"], r["mse"]) for r in X if r["policy"] == "planned" and r["budget"] == f]
            line = f"   {f:.0%}: planned / even = {np.mean(list(b.values())) / np.mean(list(a.values())):.2f}; median of the frames {np.median(ra):.2f}; planned better in {np.mean(ra < 1):.0%} of {len(k)}; predicted against real error, correlation {np.corrcoef(np.array(prd).T)[0, 1]:.2f}"
            if title[0] in "CD":                                             # how many even lines reach the same error
                bs = sorted({r["budget"] for r in more}); cur = [np.mean([r["mse"] * (1 - r["measured"] / r["lines"]) for r in more if sel(r["recording"]) and r["budget"] == z]) for z in bs]   # per pixel of the whole image
                goal = np.mean([r["mse"] * (1 - r["measured"] / r["lines"]) for r in X if r["policy"] == "planned" and r["budget"] == f])
                line += f"; even lines need {np.interp(-goal, -np.array(cur), bs):.0%}"
            print(line)
    C1 = {r["name"]: r["mse"] for r in rows if r["recording"] == "C" and r["policy"] == "planned" and r["budget"] == .25}
    print("\nrecording C, 25 %, three worst frames of the planned rule:", sorted(((round(v * 1e3, 3), k[:25]) for k, v in C1.items()))[-3:])
    print("recording D by day, 25 %: " + "; ".join(f"{d[2:]} n={sum(r['recording'] == d and r['policy'] == 'even' and r['budget'] == .25 for r in rows)} planned/even "
          f"{np.mean([r['mse'] for r in rows if r['recording'] == d and r['policy'] == 'planned' and r['budget'] == .25]) / np.mean([r['mse'] for r in rows if r['recording'] == d and r['policy'] == 'even' and r['budget'] == .25]):.2f}" for d in sorted({r["recording"] for r in rows if r["recording"][0] == "D"})))
    if crop:
        by_recording(rows)
        keep = [r for r in rows if r["recording"] not in TUNE]
        with open(f"{HERE}/results/next_frame_rows.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, [k for k in keep[0] if k != "rows"], extrasaction="ignore"); w.writeheader(); w.writerows(keep)


def lag():
    """Does the gain need frames close in time? Recording C again, using only every 2nd, 3rd or 6th frame."""
    P = json.load(open(f"{HERE}/results/next_frame_params.json")); T = np.array(P["table"]); s = [s for s in sequences(3) if s[0] == "C"][0]
    print("\nrecording C with frames farther apart, 3 lines cut: planned / even, ratio of the mean errors")
    for k in (1, 2, 3, 6):
        S = [(s[0], s[1][i::k], s[2][i::k]) for i in range(k)]
        r = many([(q, f, p, P[p]["beta"], P["planned"]["par"], T) for q in S for f in BUDGETS for p in ("even", "planned")])
        m = {(p, f): np.mean([x["mse"] for x in r if x["policy"] == p and x["budget"] == f]) for p in ("even", "planned") for f in BUDGETS}
        print(f"   every {k * 8.33:.0f} min ({sum(len(q[1]) - 1 for q in S)} frames): " + "  ".join(f"{f:.0%} {m['planned', f] / m['even', f]:.2f}" for f in BUDGETS))


if __name__ == "__main__":
    if sys.argv[1] == "tune": tune()
    else: test(0); test(3); choices(); lag()
