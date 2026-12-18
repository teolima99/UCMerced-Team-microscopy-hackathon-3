"""python walls.py DATA_DIR -> walls.json, map.png (after run.py, whose forecasts are drawn). Do the GPT picks lie on the domain walls?
A description made AFTER looking at all the picks on the image: it is no forecast and no blind test.
Wall = line where the phase of the piezoresponse jumps between its two levels (about 180 degrees apart). Control = the 20 patches offered at the same step.
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from loader import load_all
from features import build, ALL
from model import fit, probs
from evaluate import START, param_boot

HERE = os.path.dirname(os.path.abspath(__file__))
GPT = ("gpt0", "gpt1", "gpt2")


def up_down(phase, blur):
    """True / False: the two phase levels. The axis of the two levels is found from the data (doubled angle)."""
    u = np.exp(1j * np.deg2rad(phase))
    axis = np.angle((u ** 2).mean()) / 2
    s = np.real(u * np.exp(-1j * axis))
    return (ndimage.gaussian_filter(s, blur) if blur else s) > 0


def wall_distance(phase, blur=1.0, smallest=30):
    """Distance (px) of every pixel from the nearest wall, and the two levels. Islands under `smallest` pixels are filled."""
    a = up_down(phase, blur)
    for v in (True, False):
        lab, n = ndimage.label(a == v)
        size = ndimage.sum(a == v, lab, range(1, n + 1))
        for i in np.nonzero(size < smallest)[0]:
            a[lab == i + 1] = not v
    edge = (a != ndimage.minimum_filter(a, 3)) | (a != ndimage.maximum_filter(a, 3))
    return ndimage.distance_transform_edt(~edge), a


def against_offered(v, y, rng, draws=20000):
    """v [n,20]: a number for every patch. Mean of the picks, mean of the offered, and where the picks stand among random choices of one offered patch per step."""
    n = len(y); got = v[np.arange(n), y].mean()
    r = v[np.arange(n), rng.integers(0, 20, (draws, n))].mean(1)
    return dict(picked=float(got), offered=float(v.mean()), random_95=np.percentile(r, [2.5, 97.5]).tolist(), random_lowest=float(r.min()), random_highest=float(r.max()))


def main(D):
    d = np.load(D + "/image.npy"); T = load_all(D + "/raw"); P = np.load(D + "/cand_pos.npz"); rng = np.random.default_rng(0)
    amp = d[2].T
    ways = {"phase 1, smoothed 1 px (main)": (3, 1.0), "phase 2, smoothed 1 px": (4, 1.0), "phase 1, not smoothed": (3, 0), "phase 1, smoothed 3 px": (3, 3.0)}
    dist = {k: wall_distance(d[c].T, b) for k, (c, b) in ways.items()}
    main_way = next(iter(ways)); far, level = dist[main_way]
    out = {}
    for k in GPT:
        xy = P[k]; X, y = build(T[k], xy); n = len(y); at = lambda m: m[xy[..., 1], xy[..., 0]]
        o = {"ways": {w: against_offered(at(m), y, rng) for w, (m, _) in dist.items()}}
        dw = at(far)
        o["share_within_5px"] = against_offered((dw <= 5).astype(float), y, rng)
        o["first_20_steps"] = against_offered(dw[:20], y[:20], rng)
        # picks that open a new place: farther than 20 px from every earlier pick, against the offered patches that are also farther than 20 px
        got, ref = [], []
        for t in range(1, n):
            past = xy[np.arange(t), y[:t]]
            new = np.linalg.norm(xy[t][:, None] - past[None], axis=2).min(1) > 20
            if new[y[t]]:
                got.append(dw[t, y[t]]); ref.append(dw[t][new])
        r = np.array([[q[rng.integers(len(q))] for q in ref] for _ in range(5000)]).mean(1)
        o["new_places_only"] = dict(steps=len(got), picked=float(np.mean(got)), offered=float(np.mean([q.mean() for q in ref])), random_95=np.percentile(r, [2.5, 97.5]).tolist())
        # weight of the wall distance beside the numbers we already had (per standard deviation within the step)
        z = (dw - dw.mean(1, keepdims=True)) / dw.std(1, keepdims=True)
        names = ["d_min", "rough", "grad", "wall"]
        Z = np.dstack([X[:, :, [ALL.index(a) for a in names[:3]]], z])[1:]
        w = fit(Z, y[1:]); W = param_boot(Z, y[1:], [0, 1, 2, 3], 1.0)
        o["weights"] = {a: [float(w[i]), *np.percentile(W[:, i], [2.5, 97.5]).tolist()] for i, a in enumerate(names)}
        # would it have helped to forecast? weights from earlier steps only
        hit = lambda s: float(np.mean([np.argmax(s(t)) == y[t] for t in range(START, n)]))
        logit = lambda cols: hit(lambda t: probs(Z[t - 1:t, :, :][:, :, cols], fit(Z[:t - 1][:, :, cols], y[1:t]))[0])
        o["forecast"] = {"nearest to an earlier pick": hit(lambda t: -X[t, :, ALL.index("d_min")]), "nearest to a wall": hit(lambda t: -dw[t]),
                         "weights: earlier pick": logit([0]), "weights: earlier pick + wall": logit([0, 3]), "weights: all four": logit([0, 1, 2, 3])}
        out[k] = o; print(k, json.dumps(o, indent=1), flush=True)
    json.dump(out, open(os.path.join(HERE, "walls.json"), "w"), indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.6), gridspec_kw=dict(height_ratios=[4.4, 1.9]), constrained_layout=True)
    what = {"gpt0": "on the walls", "gpt1": "a little away from the walls", "gpt2": "inside the domains"}
    for j, k in enumerate(GPT):
        a, xy, n = ax[0, j], P[k], len(T[k]); y = np.array([T[k][i]["selected_candidate"] for i in range(n)]); p = xy[np.arange(n), y]
        a.imshow(amp, cmap="gray", vmin=np.percentile(amp, 1), vmax=np.percentile(amp, 99)); a.contour(level, [.5], colors="#35c6d6", linewidths=1)
        guess = np.load(D + f"/forward_{k}.npy")[1].argmax(1) == y; late = np.arange(n) >= START   # the simple rule of run.py, learned from earlier steps only
        for m, c, e, lab in ((~late, "#ffffff", "#e4322b", "picked, steps 1-20 (no forecast)"), (late & ~guess, "#e4322b", "white", "picked, missed by the one-number rule"), (late & guess, "#ffd92f", "black", "picked, forecast right by the rule")):
            a.plot(p[m, 0], p[m, 1], "o", ms=6, mfc=c, mec=e, mew=1, label=lab)
        a.set_xticks([]); a.set_yticks([])
        s = out[k]["ways"][main_way]; a.set_title(f"{k}: {what[k]}\nmean distance to a wall {s['picked']:.1f} px (offered {s['offered']:.1f})", fontsize=12)
        b = ax[1, j]; dw = far[xy[..., 1], xy[..., 0]]; e = np.arange(0, 46, 3)
        b.hist(dw.ravel(), e, weights=np.full(dw.size, 1 / dw.size), color="#b8bcc2", label="offered (2000 patches)")
        b.hist(dw[np.arange(n), y], e, weights=np.full(n, 1 / n), histtype="step", lw=2, color="#e4322b", label="picked (100)")
        b.set_xlabel("distance to the nearest domain wall (px)"); b.set_ylabel("share"); b.legend(frameon=False, fontsize=9)
        b.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False, fontsize=11)
    bar = 51.2; ax[0, 0].plot([12, 12 + bar], [246, 246], color="white", lw=4); ax[0, 0].text(12, 240, "1 µm", color="white", weight="bold")
    fig.savefig(os.path.join(HERE, "map.png"), dpi=90, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
