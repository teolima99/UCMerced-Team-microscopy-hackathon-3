"""python evaluate.py ours|validation|test|experimental : four ways to measure the same columns, the kit's scorer, and their confidence.

raw, gaussian: the kit's finder. cleaned: the same finder on the network's clean image. direct: the network's own columns.
Image confidence of `direct` = the F1 the network expects of itself: sum of p over what it reports, against what it left out."""
import csv, sys
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scenes import measure, normalise, scene
from net import Net
sys.path.insert(0, "../../ext/michack3-trustworthy-atoms/src")
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import localization_metrics, pooled, selective_curve, match_coordinates

net = Net().eval(); net.load_state_dict(torch.load("../../outputs/1.18/net.pt", map_location="cpu"))
THR = .5


def direct(img, thr=THR, tta=True):
    """Average over the 8 symmetries of the square; their spread is a second, independent error estimate."""
    x, lo, hi = normalise(img); outs = []
    with torch.no_grad():
        for k in range(8 if tta else 1):
            z = np.rot90(x, k % 4); z = z[:, ::-1] if k > 3 else z
            o = net(torch.from_numpy(z.copy())[None, None])[0].numpy(); d = o[1:3].copy()
            if k > 3: o = o[:, :, ::-1]; d = np.stack([-d[0], d[1]])[:, :, ::-1]
            for _ in range(k % 4): o = np.rot90(o, -1, (1, 2)); d = np.stack([-d[1], d[0]]); d = np.rot90(d, -1, (1, 2))
            outs.append(np.r_[o[:1], d, o[3:]])
    o = np.mean(outs, 0); p = 1 / (1 + np.exp(-o[0])); peak = (p == maximum_filter(p, 3)) & (p > .08)
    i, j = np.nonzero(peak); q = p[i, j]; xy = np.c_[j + o[1, i, j], i + o[2, i, j]]
    order, keep = np.argsort(-q), []
    for a in order:                                                                          # two peaks closer than 2.5 px: one column
        if all(((xy[a] - xy[b]) ** 2).sum() > 6.25 for b in keep): keep.append(a)
    q, xy, e = q[keep], xy[keep], np.exp(o[3, i, j])[keep]; s = np.minimum(q / .9, 1); on = q > thr
    tp, rest = s[on].sum(), s[~on].sum(); conf = 2 * tp / (on.sum() + tp + rest + 1e-9) if on.any() else 0.
    return dict(xy=xy[on], confidence=s[on], error=e[on], image_confidence=float(conf), clean=o[4] * (hi - lo) + lo)


def methods(img):
    d = direct(img); c = predict(d["clean"])
    return dict(raw=predict(img), gaussian=predict(img, sigma=1.0), cleaned=c, direct=d)


def load(which):
    if which == "ours":
        r = np.random.default_rng(99)
        for k in range(200):
            C, I, dose = scene(r); yield f"own-{k:03d}", measure(I, dose, r), C[:, :2], "dose %s" % ("<10" if dose < 10 else "<60" if dose < 60 else ">60")
        return
    folder = "../../data/1.18/prepared/" + ("experimental" if which == "experimental" else "ladder-30")
    for m in csv.DictReader(open(folder + "/manifest.csv")):
        if which in ("experimental", m["split"]):
            z = np.load(f"{folder}/{m['file']}"); yield m["image_id"], z["image"].astype(float), z["xy"], m["noise_level"]


if __name__ == "__main__":
    which = sys.argv[1]; R, shift = {}, []
    for name, img, ref, noise in load(which):
        M = methods(img)
        for k, v in M.items():
            R.setdefault(k, []).append(dict(localization_metrics(v["xy"], ref), image_confidence=v["image_confidence"], image_id=name, noise=noise))
        # cleaning against raw, seen without the truth: how many columns appear, vanish, move
        a, b = M["raw"]["xy"], M["cleaned"]["xy"]; pr, dist = match_coordinates(a, b)
        shift.append((len(b) - len(pr), len(a) - len(pr), dist.mean() if len(dist) else np.nan))
    print(which, "images", len(R["raw"]))
    for k, rows in R.items():
        p = pooled(rows); c = selective_curve(rows); f = np.array([q["f1"] for q in rows]); u = np.array([q["image_confidence"] for q in rows])
        rk = lambda a: np.argsort(np.argsort(a)); rho = np.corrcoef(rk(f), rk(u))[0, 1]
        print(f"{k:9s} F1 {p['f1']:.4f} precision {p['precision']:.4f} recall {p['recall']:.4f} error {p['mean_error_px']:.4f} px | failed images (F1<0.8) {(f < .8).mean():.3f} | failures kept at 25,50,75,100% " + " ".join("%.3f" % q["accepted_failure_rate"] for q in c) + f" | reliable yield {c[-1]['reliable_yield']:.3f} | rank corr confidence-F1 {rho:.2f} | |conf-F1| {np.abs(f-u).mean():.3f}")
    for n in sorted({q["noise"] for q in R["raw"]}):
        print("  ", n, " ".join(f"{k} {pooled([q for q in r if q['noise'] == n])['f1']:.3f}/{pooled([q for q in r if q['noise'] == n])['mean_error_px']:.2f}" for k, r in R.items()))
    s = np.array(shift); print("cleaned vs raw per image: new %.1f lost %.1f shift %.2f px" % tuple(np.nanmean(s, 0)))
