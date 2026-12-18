"""Scores and figure for the test images from the log of predict_test.py: python report.py test_masks.txt B0 FINAL"""
import base64, json, sys, zlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from data import DATA, HERE, decode, load, split
from metrics import image_row, summary
from threshold import segment

log, base, final = sys.argv[1:4]
ids = split("test")
truth = {i: load(i) for i in ids}
masks = {}
for line in open(log):
    if line.startswith("MASK "):
        _, name, seed, i, code = line.split()
        masks.setdefault(f"{name} {seed}", {})[i] = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(code)), np.uint8)).reshape(512, 512)
masks["Otsu threshold"] = {i: segment(truth[i][0], 2) for i in ids}
paper = lambda i: decode(np.array(Image.open(DATA.parent / "authors_nnunet" / (i.split("/")[1] + ".png")).convert("RGB")))[:512, :512]
masks["nnU-Net of the authors"] = {i: (paper(i) == 1).astype(np.uint8) for i in ids}

rows = {n: [image_row(m[i], truth[i][1]) for i in ids] for n, m in masks.items()}
scores = {n: summary(r) for n, r in rows.items()}
(HERE / "test_scores.json").write_text(json.dumps({n: {k: round(float(v), 4) for k, v in s.items()} for n, s in scores.items()}, indent=1))
for n, s in scores.items():
    print(f"{n:26s}", " ".join(f"{k} {v:.3f}" for k, v in s.items()))
iou = lambda n: np.array([summary([r])["mIoU"] for r in rows[n]])
a, b = iou(f"{base} mean"), iou(f"{final} mean")
print("per image mIoU", base, a.round(3), final, b.round(3), "difference", (b - a).mean().round(4), "images better", int((b > a).sum()), "of", len(ids))
print("martensite % truth", [round(r["frac_gt"], 1) for r in rows[f"{final} mean"]], "final", [round(r["frac_pred"], 1) for r in rows[f"{final} mean"]], "base", [round(r["frac_pred"], 1) for r in rows[f"{base} mean"]])

one = lambda n, j: np.array([[summary([rows[k][i] for i in j])[m] for m in ("mIoU", "fraction_abs_error")] for k in rows if k.startswith(n + " ") and k[-1].isdigit()]).mean(0)
everything, rng = range(len(ids)), np.random.default_rng(0)
boot = np.percentile([one(final, j) - one(base, j) for j in rng.integers(0, len(ids), (2000, len(ids)))], [2.5, 97.5], axis=0)
print("mean of single seeds (mIoU, fraction error):", base, one(base, everything).round(4), final, one(final, everything).round(4), "difference, 95 % over images:", boot.round(4).tolist())
order = np.argsort(b)
show = [ids[order[0]], ids[order[len(ids) // 2]], ids[order[-1]]]
fig, ax = plt.subplots(3, 5, figsize=(15, 9.4))
for r, i in enumerate(show):
    x, y = truth[i]
    phase = lambda m: np.where(y[..., None] == 255, np.uint8([120, 120, 120]), np.where(m[..., None] == 1, np.uint8([245, 205, 70]), np.uint8([45, 60, 95])))
    p, q = masks[f"{base} mean"][i], masks[f"{final} mean"][i]
    err = np.repeat((x[..., None] * 0.6).astype(np.uint8), 3, 2)
    err[(q == 1) & (y == 0)] = (230, 80, 50)
    err[(q == 0) & (y == 1)] = (60, 160, 240)
    for c, (im, t) in enumerate([(x, f"SEM image {i.split('/')[1]}"), (phase(y), f"Labels, martensite {image_row(q, y)['frac_gt']:.1f} %"),
                                 (phase(p), f"B0, {image_row(p, y)['frac_pred']:.1f} %, mIoU {a[ids.index(i)]:.2f}"),
                                 (phase(q), f"B2, {image_row(q, y)['frac_pred']:.1f} %, mIoU {b[ids.index(i)]:.2f}"), (err, "B2 errors: red added, blue missed")]):
        ax[r, c].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[r, c].set_title(t, fontsize=11); ax[r, c].axis("off")
fig.suptitle("Internal test: worst, middle and best image of the final model. Yellow martensite, blue ferrite, grey ignored (damage). Image side 16 µm.", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=80)
