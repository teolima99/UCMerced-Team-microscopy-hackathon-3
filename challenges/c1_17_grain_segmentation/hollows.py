"""Two checks of the outlines. 1. Hollows: how many outlined "grains" have a centre lower than their rim, and are such outlines
right where the true grains are known? 2. Magnification: the real height images enlarged by 10 and 20 %: do the sizes follow?
Both also for a watershed with a wide band-pass (14 pixels instead of 3), the width whose sizes follow the magnification best of
3, 4, 6, 9, 14. Width 6: sizes only.
CPU, one image at a time, about 3 minutes. python hollows.py OUT_FOLDER [GRAINBOT_FOLDER]"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import t as student

from channels import height_watershed
from data import FILMS, load_all
from grainbot import masked_f1, outlined
from metrics import diameters, mean_diameter, percentiles, relief, without_hollows
from real import acf_length
from net import SEEDS, load, predict, to_grains
from simulate import normalise, simulate


def mean_kept(z, lab):
    d, w = without_hollows(z, lab)
    return float(np.average(d, weights=w))


def by_film(name, m):
    """Mean of three fields per film, and the differences with their 95 % intervals (Welch)."""
    m = np.reshape(m, (3, 3))
    v = m.var(1, ddof=1) / 3
    t = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        h = student.ppf(0.975, (v[i] + v[j]) ** 2 / (v[i] ** 2 / 2 + v[j] ** 2 / 2)) * np.sqrt(v[i] + v[j])
        t.append(f"{FILMS[i]}-{FILMS[j]} {m[i].mean() - m[j].mean():+.1f} +- {h:.1f}")
    print(f"   {name:24s}", "  ".join(f"{f} {a.mean():.1f} +- {np.sqrt(b):.1f}" for f, a, b in zip(FILMS, m, v)), "| 95 %:", ", ".join(t), flush=True)
    return m.tolist()


def right(true, pred):
    """Labels of pred that share more than half of the joint area with a true grain (true = 0: not labelled, not counted)."""
    m = true > 0
    t, p = true[m], pred[m]
    c = np.zeros((true.max() + 1, pred.max() + 1))
    np.add.at(c, (t, p), 1)
    u = c.sum(1, keepdims=True) + c.sum(0, keepdims=True) - c
    return set(np.where((c / np.maximum(u, 1) > 0.5).any(0))[0])


def labelled(folder, px):
    for i in range(1, 8):
        im = Image.open(f"{folder}/validationdata/JPEGImages/{i}.jpg").convert("RGB").convert("L").resize((px, px), Image.BOX)
        t = outlined(f"{folder}/validationdata/SegmentationClass/{i}.png").astype(np.int32)
        yield normalise(np.stack([np.array(im, float)] * 4)), np.array(Image.fromarray(t).resize((px, px), Image.NEAREST))


def films(family, start, n=60):
    """Those of the first n test films whose mean grain is 20-45 nm, like ours."""
    for s in range(start, start + n):
        im, lab = simulate(s, family)
        if 20 <= mean_diameter(lab) <= 45:
            yield normalise(im), np.unique(lab, return_inverse=True)[1].reshape(lab.shape) + 1


def compare(cases, methods):
    """Share of right outlines among the hollows and among the others; share of hollows among the true grains."""
    n, true_hollow, f1 = {k: np.zeros((2, 2), int) for k in methods}, [], {k: [] for k in methods}
    for x, true in cases:
        true_hollow += [r < 0 for r in relief(x[0], true).values()]
        for k, f in methods.items():
            lab = f(x)
            ok = right(true, lab)
            f1[k].append(masked_f1(true, lab))
            for i, r in relief(x[0], lab).items():
                n[k][int(r < 0), int(i in ok)] += 1
    res = {k: dict(hollows=int(v[1].sum()), hollows_right=int(v[1, 1]), others=int(v[0].sum()), others_right=int(v[0, 1]), grain_f1=float(np.mean(f1[k]))) for k, v in n.items()}
    for k, v in res.items():
        print(f"   {k:18s} hollows {v['hollows']:5d} = {100 * v['hollows'] / (v['hollows'] + v['others']):.1f} % of the outlines, right {100 * v['hollows_right'] / max(v['hollows'], 1):.0f} %;"
              f" others right {100 * v['others_right'] / v['others']:.0f} %; F1 {v['grain_f1']:.3f}")
    print(f"   true grains: {100 * np.mean(true_hollow):.1f} % of {len(true_hollow)} are hollows", flush=True)
    return res | {"true_grains": len(true_hollow), "true_hollows": int(np.sum(true_hollow))}


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = sys.argv[1]
    nets = load([f"{out}/net{s}.pt" for s in SEEDS])
    par = json.load(open(f"{out}/params.json"))
    water = lambda x: height_watershed(x[0], *par["baseline"])
    wide = lambda x: height_watershed(x[0], *par["baseline"][:2], 14)
    middle = lambda x: height_watershed(x[0], *par["baseline"][:2], 6)
    net = lambda x: to_grains(predict(nets, x[None], (0,))[0], par["height"])
    net3 = lambda x: to_grains(predict(nets, x[None], (0, 2, 3))[0], par["height+amplitude+phase"])
    data, z, res = load_all(), np.load(f"{out}/real_grains.npz"), {"films": {}, "labelled": {}, "simulated": {}, "zoom": {}}
    print("nine real fields, no truth")
    for k in ("baseline", "height", "height_amplitude_phase"):
        a = np.concatenate([list(relief(v["height"], lab).values()) for v, lab in zip(data.values(), z[k])])
        print(f"   {k:24s} hollows {100 * (a < 0).mean():.1f} % of {len(a)}, deeper than 0.1 nm {100 * (a < -0.1).mean():.1f} %")
        res["films"][k] = dict(outlines=len(a), hollow=float((a < 0).mean()), deeper=float((a < -0.1).mean()))
    print("mean diameter in nm")
    prep = [normalise(np.stack([v["height"]] * 4)) for v in data.values()]
    for k, m in (("watershed", [mean_diameter(x) for x in z["baseline"]]), ("watershed, width 6", [mean_diameter(middle(x)) for x in prep]),
                 ("watershed, width 14", [mean_diameter(wide(x)) for x in prep]),
                 ("network", [mean_diameter(x) for x in z["height"]]),
                 ("network, no hollows", [mean_kept(v["height"], x) for v, x in zip(data.values(), z["height"])])):
        res["films"][k + ", nm"] = by_film(k, m)
    res["films"]["autocorrelation radius, nm"] = by_film("autocorrelation radius", [acf_length(v["height"]) for v in data.values()])
    print("10 / 50 / 90 % of the diameter in nm, mean +- s.e. of three fields")
    for k, f, lab in (("watershed", lambda h, x: diameters(x), z["baseline"]), ("network, no hollows", without_hollows, z["height"])):
        q = np.array([percentiles(*f(v["height"], x)) for v, x in zip(data.values(), lab)]).reshape(3, 3, 3)
        res["films"][k + ", percentiles"] = q.tolist()
        for i, film in enumerate(FILMS):
            print(f"   {k:20s} {film:5s}", " / ".join(f"{a:.1f} +- {b:.1f}" for a, b in zip(q[i].mean(0), q[i].std(0, ddof=1) / np.sqrt(3))), flush=True)
    if len(sys.argv) > 2:
        for px in (128, 192, 256):
            print(f"seven labelled real images, {px} pixels")
            res["labelled"][px] = compare(labelled(sys.argv[2], px), {"watershed": water, "watershed, width 14": wide, "network, height": net})
    for fam, start in (("A", 600000), ("B", 700000)):
        print(f"simulated films with a mean grain of 20-45 nm, kind {fam}")
        res["simulated"][fam] = compare(films(fam, start), {"watershed": water, "network, height": net, "network, all SDM": net3})
    print("real height images enlarged: mean diameter in nm and growth")
    for k, f in (("watershed", water), ("watershed, width 14", wide), ("network", net), ("network, no hollows", net)):
        rows = []
        for v in data.values():
            row = []
            for q in (1.0, 1.1, 1.2):                        # the same centre area (213 pixels) at three magnifications
                g = (np.arange(int(256 / 1.2 * q)) - 256 / 1.2 * q / 2) / q + 127.5
                h = ndi.map_coordinates(v["height"], np.meshgrid(g, g, indexing="ij"), order=3, mode="reflect")
                n = h.shape[0] // 8 * 8                      # the network halves the image three times
                lab = f(normalise(np.stack([h[:n, :n]] * 4)))
                row.append(mean_kept(h[:n, :n], lab) if "hollows" in k else mean_diameter(lab))
            rows.append(row)
        r = np.array(rows)
        g = 100 * (r[:, 1:] / r[:, :1] - 1)
        res["zoom"][k] = dict(size=r.tolist(), growth=g.mean(0).tolist(), se=(g.std(0, ddof=1) / 3).tolist())
        print(f"   {k:16s} {r.mean(0).round(1)} enlarged by 10 %: {g[:, 0].mean():+.1f} +- {g[:, 0].std(ddof=1) / 3:.1f} %, by 20 %: {g[:, 1].mean():+.1f} +- {g[:, 1].std(ddof=1) / 3:.1f} %", flush=True)
    json.dump(res, open(f"{out}/hollows.json", "w"), indent=1)
