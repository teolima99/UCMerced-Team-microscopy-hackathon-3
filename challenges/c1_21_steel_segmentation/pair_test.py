"""Fields that were labelled twice, held out of training: does the model agree with a mask as well as the two masks agree with each other?
Also: paired bootstrap over validation images, B0 against the final model. Needs the saved probabilities of train.py."""
import json
import numpy as np
from scipy.ndimage import distance_transform_edt
from data import load, split
from make_split import PAIRS, common
from metrics import image_row, summary
from train import OUT

show = lambda s: {k: round(float(s[k]), 4) for k in ("mIoU", "IoU_martensite", "fraction_error", "fraction_abs_error", "boundary_F1")}


def near_edge(p, g, width=4):
    """Share of the disagreeing pixels that lie within `width` pixels of a phase boundary of g."""
    d = np.where(g == 1, distance_transform_edt(g == 1), distance_transform_edt(g != 1))
    bad = (p != g) & (g != 255)
    return (bad & (d <= width)).sum(), bad.sum()


ids = split("val_3")
for name in ("B0_pairs", "P4_both_tta_pairs"):
    prob = np.mean([np.load(OUT / f"val_{name}_{s}.npy").astype(np.float32) for s in (0, 1)], 0)
    pred = {n: (p > 0.5).astype(np.uint8) for n, p in zip(ids, prob)}
    rows, edge = {"mask A against mask B": [], "model against mask A": [], "model against mask B": [], "model on image A against model on image B": []}, {}
    for a, b, r, c in PAIRS:
        (xa, ya), (xb, yb) = load(f"train/{a}"), load(f"train/{b}")
        _, r, c = max((np.corrcoef(*[p.astype(float).ravel() for p in common(xa, xb, r + i, c + j)])[0, 1], r + i, c + j) for i in range(-3, 4) for j in range(-3, 4))
        ma, mb = common(ya, yb, r, c)
        pa, pb = common(pred[f"train/{a}"], pred[f"train/{b}"], r, c)
        bad = (ma == 255) | (mb == 255)
        ma, mb = np.where(bad, 255, ma), np.where(bad, 255, mb)
        for k, p, g in (("mask A against mask B", np.where(bad, 0, ma), mb), ("model against mask A", pa, ma), ("model against mask B", pb, mb),
                        # control: no annotator here, only the change of image and what is left of the shift between the two
                        ("model on image A against model on image B", np.where(bad, 0, pa), np.where(bad, 255, pb))):
            rows[k].append(image_row(p.astype(np.uint8), g))
            edge.setdefault(k, []).append(near_edge(p, g))
    for k, v in rows.items():
        e = np.sum(edge[k], 0)
        print("PAIRS", name, "|", k, json.dumps(show(summary(v))), f"disagreement within 4 pixels of a boundary {100 * e[0] / e[1]:.0f} %", flush=True)
    per = {k: np.array([summary([r])["IoU_martensite"] for r in v]) for k, v in rows.items()}
    m = (per["model against mask A"] + per["model against mask B"]) / 2
    print("PAIRS", name, "| pairs where the model agrees better than the masks do:", int((m > per["mask A against mask B"]).sum()), "of", len(m))

rng = np.random.default_rng(0)
for part, seeds, extra in (("val", (0, 1, 2), ""), ("val_2", (0, 1), "_split2")):
    g = [load(n)[1] for n in split(part)]
    rows = {n: [[image_row((p > 0.5).astype(np.uint8), y) for p, y in zip(np.load(OUT / f"val_{n}{extra}_{s}.npy"), g)] for s in seeds] for n in ("B0", "P4_both_tta")}
    diff = []
    for _ in range(2000):
        j = rng.integers(0, len(g), len(g))
        mean = lambda n, key: np.mean([summary([rows[n][s][i] for i in j])[key] for s in range(len(seeds))])
        diff.append([mean("P4_both_tta", k) - mean("B0", k) for k in ("mIoU", "fraction_abs_error")])
    lo, mid, hi = np.percentile(diff, [2.5, 50, 97.5], axis=0)
    print("BOOT", part, f"P4 - B0: mIoU {mid[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], fraction error {mid[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}] points", flush=True)
