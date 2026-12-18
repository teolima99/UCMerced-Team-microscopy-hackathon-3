"""Baselines, network and tables; next_frame_net.py uses them and prints the tables of the README (it also leaves out scans saved twice).
Run alone: validation / test sessions with the kit's masks and the kit's evaluate.py.
usage: python evaluate_all.py [N_IMAGES_PER_CASE] [N_SCAN_FRAMES]
Prints: split, main table (pattern x amount), calibration, scan-prediction table. Test sessions are read only here."""
import sys, time, json, glob, base64, io, warnings
import numpy as np, torch
from scipy.stats import spearmanr
from common import *
from splits import split_series, frames_of
import scar
import evaluate as kit
from skimage.restoration import inpaint_biharmonic
warnings.filterwarnings("ignore")

NIMG = int(sys.argv[1]) if len(sys.argv) > 1 else 24
NSCAN = int(sys.argv[2]) if len(sys.argv) > 2 else 60
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
ser = load_series(); sp = split_series(ser)
print("SPLIT", {k: v for k, v in sp.items()}, flush=True)

# ------------------------------------------------------------ models (ensemble if several seeds)
models = []
for f in sorted(glob.glob(f"{OUT}/model_s*.pt")) or sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights/model_s*.pt"))):   # trained here, else the ones in the repository
    ck = torch.load(f, map_location=dev); m = UNet(ck["width"]).to(dev); m.load_state_dict(ck["sd"]); m.eval(); models.append(m)
print("models", len(models), flush=True)


def net(x, known, prev=None):
    """known: bool, True = measured. Returns mean, Laplace scale b (ensemble: mixture spread)."""
    mus, bs = zip(*[predict(m, x, known, prev, dev) for m in models])
    mus, bs = np.stack(mus), np.stack(bs)
    mu = mus.mean(0)
    b = np.sqrt((bs ** 2).mean(0) + mus.var(0)) if len(models) > 1 else bs[0]
    return mu, b


# ------------------------------------------------------------ baselines
def linear_lines(x, known):
    """Linear interpolation along each column between measured lines (rows); constant beyond the ends."""
    out = x.copy(); rows = np.arange(x.shape[0])
    for j in range(x.shape[1]):
        k = known[:, j]
        if k.sum() == 0: out[:, j] = x[known].mean() if known.any() else .5
        elif (~k).any(): out[~k, j] = np.interp(rows[~k], rows[k], x[k, j])
    return out


def biharmonic(x, known):
    return inpaint_biharmonic(x, ~known).astype(np.float32)


# ------------------------------------------------------------ test masks
LEVELS = {
    "random_rows": [("random_rows", dict(fraction=f)) for f in (.1, .25, .5, .75)],
    "regular_rows": [("regular_rows", dict(interval=10)), ("regular_rows", dict(interval=4)), ("regular_rows", dict(interval=2)), ("regular_rows", dict(interval=4, keep_every=True))],
    "pixel_runs": [("pixel_runs", dict(fraction_lines=1.0, length_range=(l, l + 1), gap_range=(g, g + 1))) for l, g in ((8, 72), (10, 30), (20, 20), (30, 10))],
    "lakes": [("lakes", dict(n_lakes=n)) for n in (2, 5, 10, 20)],
    "cut": [("cut", dict(frac=f, side="below")) for f in (.1, .25, .5, .75)],
}


def pick(keys, n, seed):
    """images of the given sessions (name, array, previous frame or None, frame before that), spread evenly in time."""
    items = []
    for s in keys:
        names, arrs = ser[s]; fr = frames_of(names)
        for i, a in enumerate(arrs):
            pv = arrs[i - 1] if (i > 0 and fr[i] is not None and fr[i - 1] is not None and 0 < fr[i] - fr[i - 1] <= 2) else None
            items.append((names[i], a, pv))
    idx = np.linspace(0, len(items) - 1, min(n, len(items))).astype(int)
    return [items[i] for i in idx]


def mets(gt, rec, miss, b=None):
    return kit.compute_metrics(gt, rec, miss, None if b is None else 1.4 * b, data_range=1.0)


def run_table(keys, tag, n):
    items = pick(keys, n, 0)
    rows = []; cal = []
    for pat, lv in LEVELS.items():
        for li, spec in enumerate(lv):
            for ii, (name, gt, pv) in enumerate(items):
                miss = scar.make_mask(gt.shape, [spec], seed=1000 * li + ii)
                if miss.sum() == 0 or miss.all(): continue
                known = ~miss; x = np.where(known, gt, 0).astype(np.float32)
                res = {}
                res["linear"] = (linear_lines(x, known), None)
                res["biharmonic"] = (biharmonic(x, known), None)
                if models:
                    res["unet"] = net(x, known)
                    if pv is not None: res["unet+prev"] = net(x, known, pv)
                for meth, (rec, b) in res.items():
                    rec = np.where(known, gt, np.clip(rec, 0, 1)).astype(np.float32)   # measured pixels exact
                    r = mets(gt, rec, miss, b); r.update(dict(pattern=pat, level=li, method=meth, name=name))
                    rows.append(r)
                    if b is not None:
                        cal.append((meth, pat, li, np.abs(gt - rec)[miss], b[miss]))
    return rows, cal


def summarise(rows, group=("pattern", "level", "method"), keys=("missing_fraction", "MSE", "PSNR", "SSIM", "Pearson", "gradient_Pearson", "spectrum_error")):
    import collections
    g = collections.defaultdict(list)
    for r in rows: g[tuple(r[k] for k in group)].append(r)
    out = []
    for k, v in g.items():
        out.append(dict(zip(group, k), n=len(v), **{m: float(np.mean([x[m] for x in v])) for m in keys}))
    return out


def print_table(rows):
    s = summarise(rows)
    pats = list(LEVELS)
    print("\nMAIN TABLE (mean over test frames; metrics on missing pixels only; images normalised to [0,1]; MSE x1e-3)")
    print(f"{'pattern':13s}{'lvl':>4s}{'miss%':>7s}  " + "".join(f"{m:>26s}" for m in ("linear", "biharmonic", "unet", "unet+prev")))
    print(" " * 26 + "".join(f"{'MSE   PSNR  SSIM  corr':>26s}" for _ in range(4)))
    for p in pats:
        for li in range(4):
            line = [x for x in s if x["pattern"] == p and x["level"] == li]
            if not line: continue
            mf = np.mean([x["missing_fraction"] for x in line]) * 100
            cells = []
            for m in ("linear", "biharmonic", "unet", "unet+prev"):
                z = [x for x in line if x["method"] == m]
                cells.append(f"{z[0]['MSE'] * 1e3:6.2f} {z[0]['PSNR']:5.1f} {z[0]['SSIM']:5.3f} {z[0]['Pearson']:5.3f}" if z else "-")
            print(f"{p:13s}{li:4d}{mf:7.1f}  " + "".join(f"{c:>26s}" for c in cells))
    print("\nOVERALL (mean over all patterns and levels)")
    for m in ("linear", "biharmonic", "unet", "unet+prev"):
        z = [r for r in rows if r["method"] == m]
        if z: print(f"{m:11s} n={len(z):5d} MSE {np.mean([r['MSE'] for r in z]) * 1e3:7.3f}e-3  PSNR {np.mean([r['PSNR'] for r in z]):6.2f}  SSIM {np.mean([r['SSIM'] for r in z]):.4f}  Pearson {np.mean([r['Pearson'] for r in z]):.4f}  grad_corr {np.mean([r['gradient_Pearson'] for r in z]):.4f}  spectrum_err {np.mean([r['spectrum_error'] for r in z]):.4f}  dist_dist {np.mean([r['distribution_distance'] for r in z]) * 1e3:.2f}e-3")


# ------------------------------------------------------------ calibration
Q = {50: np.log(2), 90: np.log(10), 95: np.log(20)}      # Laplace: P(|e| <= q b) = 1 - exp(-q)


def coverage(err, b, s=1.0):
    return {k: float(np.mean(err <= q * s * b)) for k, q in Q.items()}


def calibration(cal, s, label):
    print(f"\nCALIBRATION {label} (scale factor s = {s:.3f}; nominal 50/90/95%)")
    for meth in sorted({c[0] for c in cal}):
        e = np.concatenate([c[3] for c in cal if c[0] == meth]); b = np.concatenate([c[4] for c in cal if c[0] == meth])
        c0, c1 = coverage(e, b), coverage(e, b, s)
        print(f"{meth:10s} all  before: " + " ".join(f"{c0[k]:.3f}" for k in Q) + "   after: " + " ".join(f"{c1[k]:.3f}" for k in Q))
        for pat in LEVELS:
            z = [c for c in cal if c[0] == meth and c[1] == pat]
            e = np.concatenate([c[3] for c in z]); b = np.concatenate([c[4] for c in z]); c1 = coverage(e, b, s)
            print(f"{'':10s} {pat:12s} after: " + " ".join(f"{c1[k]:.3f}" for k in Q))
        e = np.concatenate([c[3] for c in cal if c[0] == meth]); b = np.concatenate([c[4] for c in cal if c[0] == meth]) * s
        qs = np.quantile(b, np.linspace(0, 1, 11)); print("  error against stated spread (deciles of stated scale): stated_b  mean|err|  ratio(|err|/b, ideal 1)")
        for i in range(10):
            sel = (b >= qs[i]) & (b <= qs[i + 1])
            print(f"   {np.mean(b[sel]):.4f}  {np.mean(e[sel]):.4f}  {np.mean(e[sel]) / np.mean(b[sel]):.2f}")
        print(f"  Spearman(stated b, |err|) = {spearmanr(b, e)[0]:.3f}")


# ------------------------------------------------------------ scan prediction
def pick_rows_adaptive(x_full, known0, prev, K, rounds=3, mode="unc"):
    """Add lines to `known0` until K lines are measured, choosing where the model is least sure (mode 'unc'),
    or where the previous two frames changed most (mode 'change', prev = (f_{t-1}, f_{t-2}))."""
    known = known0.copy(); H = known.shape[0]
    need = K - int(known[:, 0].sum())
    per = int(np.ceil(need / rounds))
    while need > 0:
        take = min(per, need)
        if mode == "unc":
            _, b = net(np.where(known, x_full, 0).astype(np.float32), known, prev)
            score = b.mean(1)
        else:
            score = np.abs(prev[0] - prev[1]).mean(1)
        score = score.astype(np.float64).copy(); score[known[:, 0]] = -1
        for _ in range(take):
            r = int(np.argmax(score)); known[r, :] = True; score[r] = -1
            for d, w in ((1, .4), (2, .7)):
                for rr in (r - d, r + d):
                    if 0 <= rr < H and score[rr] > 0: score[rr] *= w
        need -= take
    return known


def scan_prediction(keys, n):
    items = []
    for s in keys:
        names, arrs = ser[s]; fr = frames_of(names)
        for i in range(2, len(arrs)):
            if all(fr[i - k] is not None for k in range(3)) and fr[i] - fr[i - 1] <= 2 and fr[i - 1] - fr[i - 2] <= 2:
                items.append((names[i], arrs[i], arrs[i - 1], arrs[i - 2]))
    idx = np.linspace(0, len(items) - 1, min(n, len(items))).astype(int); items = [items[i] for i in idx]
    print(f"\nSCAN PREDICTION: {len(items)} test frames, each with its two previous frames")
    res = {}
    rng = np.random.default_rng(0)
    for frac in (.25, .4, .5):
        for name, gt, p1, p2 in items:
            H = gt.shape[0]; K = int(round(frac * H))
            pols = {}
            reg = np.zeros(H, bool); reg[np.round(np.linspace(0, H - 1, K)).astype(int)] = True; pols["regular"] = reg
            for r in range(3):
                rd = np.zeros(H, bool); rd[rng.choice(H, K, replace=False)] = True; pols[f"random{r}"] = rd
            half = np.zeros(H, bool); half[np.round(np.linspace(0, H - 1, K // 2)).astype(int)] = True
            kn = np.repeat(half[:, None], gt.shape[1], 1)
            pols["adaptive"] = pick_rows_adaptive(gt, kn, p1, K, mode="unc")[:, 0]
            pols["change"] = pick_rows_adaptive(gt, kn, (p1, p2), K, mode="change")[:, 0]
            for pn, rows_known in pols.items():
                known = np.repeat(rows_known[:, None], gt.shape[1], 1); miss = ~known
                x = np.where(known, gt, 0).astype(np.float32)
                for variant, pv in (("prev", p1), ("noprev", None)):
                    if variant == "noprev" and pn not in ("regular", "random0"): continue
                    rec, b = net(x, known, pv); rec = np.where(known, gt, np.clip(rec, 0, 1))
                    m = mets(gt, rec.astype(np.float32), miss)
                    key = (frac, pn.rstrip("012") if pn.startswith("random") else pn, variant)
                    res.setdefault(key, []).append((name, m["MSE"], m["PSNR"], m["SSIM"], m["Pearson"]))
    print("fraction of lines measured | policy | frames | MSE x1e-3 | PSNR | SSIM | corr   (model with / without previous frame as input)")
    for key in sorted(res):
        v = np.array([r[1:] for r in res[key]])
        print(f"{key[0]:.2f} {key[1]:9s} {key[2]:7s} n={len(v):4d} {v[:, 0].mean() * 1e3:7.3f} {v[:, 1].mean():6.2f} {v[:, 2].mean():.4f} {v[:, 3].mean():.4f}")
    print("paired MSE difference against regular (negative = better), mean +- s.e.m. over frames; share of frames better")
    for frac in (.25, .4, .5):
        base = {r[0]: r[1] for r in res[(frac, "regular", "prev")]}
        for pol in ("random", "adaptive", "change"):
            d = np.array([r[1] - base[r[0]] for r in res[(frac, pol, "prev")]])
            print(f"{frac:.2f} {pol:9s} diff {d.mean() * 1e3:8.3f}e-3 +- {d.std(ddof=1) / np.sqrt(len(d)) * 1e3:.3f}e-3   better in {np.mean(d < 0) * 100:.0f}% of frames")
    return res


def figure(keys, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    name, gt, pv = pick(keys, 8, 0)[3]
    specs = [("random_rows", dict(fraction=.5)), ("pixel_runs", dict(fraction_lines=1.0, length_range=(20, 21), gap_range=(20, 21))), ("lakes", dict(n_lakes=6))]
    fig, ax = plt.subplots(3, 6, figsize=(12, 5.8))
    for r, sp_ in enumerate(specs):
        miss = scar.make_mask(gt.shape, [sp_], seed=3); known = ~miss; x = np.where(known, gt, 0).astype(np.float32)
        mu, b = net(x, known); mu = np.where(known, gt, mu); b = np.where(known, 0, b)
        s = np.where(known, np.nan, gt)
        for c, (im, t, kw) in enumerate([(np.where(known, gt, np.nan), "measured", dict(cmap="viridis", vmin=0, vmax=1)), (mu, "U-Net mean", dict(cmap="viridis", vmin=0, vmax=1)),
                                          (gt, "truth", dict(cmap="viridis", vmin=0, vmax=1)), (linear_lines(x, known), "linear", dict(cmap="viridis", vmin=0, vmax=1)),
                                          (b, "stated scale b", dict(cmap="magma")), (np.where(known, np.nan, np.abs(gt - mu)), "true |error|", dict(cmap="magma", vmin=0, vmax=float(np.nanmax(b)) if np.nanmax(b) > 0 else 1))]):
            ax[r, c].imshow(im, **kw); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0: ax[r, c].set_title(t)
        ax[r, 0].set_ylabel(sp_[0])
    plt.tight_layout(); plt.savefig(path, dpi=45); plt.close()
    d = base64.b64encode(open(path, "rb").read()).decode()
    print("FIGURE_B64_BEGIN", len(d))
    for i in range(0, len(d), 3000): print("FIG", d[i:i + 3000])
    print("FIGURE_B64_END")


if __name__ == "__main__":
    t0 = time.time()
    vrows, vcal = run_table(sp["val"], "val", max(6, NIMG // 3))
    ve = np.concatenate([c[3] for c in vcal if c[0] == "unet"]); vb = np.concatenate([c[4] for c in vcal if c[0] == "unet"])
    s = float(np.quantile(ve / vb, .9) / Q[90])        # one scale factor, fitted on validation so that the 90 % interval covers 90 %
    print(f"validation done {time.time() - t0:.0f}s; scale factor fitted on validation: {s:.3f}", flush=True)
    calibration(vcal, s, "VALIDATION (where s was fitted)")
    trows, tcal = run_table(sp["test"], "test", NIMG)
    print(f"test table done {time.time() - t0:.0f}s", flush=True)
    print_table(trows)
    calibration(tcal, s, "TEST (s from validation)")
    json.dump(dict(rows=[{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in r.items()} for r in trows], scale=s), open(f"{OUT}/test_rows.json", "w"))
    scan_prediction(sp["test"], NSCAN)
    figure(sp["test"], f"{OUT}/fig.png")
    print(f"all done {time.time() - t0:.0f}s")
