"""Figure: noise series (from results/test_log.txt, the printout of `evaluate.py test`) and the 10 experimental images one by one (computed here, seconds).
Run in this folder: python figure.py -> figure.png, results/experimental_per_image.csv"""
import csv, pathlib, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import load, methods, localization_metrics

C = dict(raw=("#9c9c9c", "s", "raw image, kit's finder"), gaussian=("#f47230", "D", "smoothed, kit's finder"), cleaned=("#00b894", "^", "cleaned by our network, kit's finder"), direct=("#257de0", "o", "our network reads the columns"))
D = {k: [] for k in C}
for l in open("results/test_log.txt"):
    m = re.match(r" +noise-(\d+) (.*)", l)
    if m: w = m[2].split(); [D[w[2 * j]].append(tuple(map(float, w[2 * j + 1].split("/")))) for j in range(4)]
rows, keep = [], []
for name, img, ref, _ in load("experimental"):
    M = methods(img); keep.append((name, img, ref, M)); rows.append([name.split("-")[2], len(ref)] + [round(v, 4) for k in C for q in [localization_metrics(M[k]["xy"], ref)] for v in (q["f1"], q["mean_error_px"])])
pathlib.Path("results").mkdir(exist_ok=True); w = csv.writer(open("results/experimental_per_image.csv", "w", newline="")); w.writerow(["image", "reference_columns"] + [f"{k}_{q}" for k in C for q in ("f1", "error_px")]); w.writerows(rows)
F = np.array([[r[2 + 2 * j] for j in range(4)] for r in rows]); r = np.random.default_rng(0); b = r.integers(0, len(F), (10000, len(F)))
for j, k in ((1, "gaussian"), (2, "cleaned"), (3, "direct")): d = F[:, j] - F[:, 0]; print(f"{k} minus raw, F1 per image: mean {d.mean():+.3f}, 95 % bootstrap over images {np.percentile(d[b].mean(1), 2.5):+.3f} to {np.percentile(d[b].mean(1), 97.5):+.3f}; better in {(d > 0).sum()}, worse in {(d < 0).sum()} of {len(d)}")
# the same without the border: the kit's finder reports bright spots cut by the frame, the reference does not list them
for e in (3, 5):
    inn = lambda p: p[((p > e) & (p < 127 - e)).all(1)]; G = {k: [localization_metrics(inn(M[k]["xy"]), inn(ref)) for _, _, ref, M in keep] for k in C}
    print(f"without {e} pixels of border, mean F1 per image:", ", ".join(f"{k} {np.mean([q['f1'] for q in v]):.3f}" for k, v in G.items()))
n = lambda k: sum(localization_metrics(M[k]["xy"], ref)["fp"] for _, _, ref, M in keep) if "fp" in localization_metrics(keep[0][3][k]["xy"], keep[0][2]) else None
print("keys of the kit's scorer:", list(localization_metrics(keep[0][3]["raw"]["xy"], keep[0][2])), "| false columns:", {k: n(k) for k in C}, "| image size", keep[0][1].shape)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8"}); fig = plt.figure(figsize=(15.5, 8.2), dpi=115); g = fig.add_gridspec(2, 12, height_ratios=[1, 1.0], hspace=.42, wspace=2.2)
for p, (q, t) in enumerate((("share found, F1 (1 = perfect)", "A  Synthetic test: finding columns"), ("position error, pixels", "B  Synthetic test: placing them"))):
    a = fig.add_subplot(g[0, 4 * p:4 * p + 4])
    for k, (c, m, n) in C.items(): a.plot(range(12), [v[p] for v in D[k]], m + "-", color=c, lw=2, ms=6, mec="white", mew=.7, label=n)
    a.set_xlabel("noise level of the dataset (0 = least noise)"); a.set_ylabel(q); a.set_title(t, loc="left", fontsize=11); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right")]
    if p == 0: a.legend(frameon=False, fontsize=8.5, loc="lower left")
a = fig.add_subplot(g[0, 8:12])
for j, (k, (c, m, n)) in enumerate(C.items()): a.plot(range(len(F)), F[:, j], m, color=c, ms=7, mec="white", mew=.7)
a.set_xticks(range(len(F))); a.set_ylim(.82, 1.01); a.set_xlabel("experimental image"); a.set_ylabel("F1"); a.set_title("C  Ten experimental images, one by one", loc="left", fontsize=11); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right")]
i = int(np.argmin(F[:, 2])); name, img, ref, M = keep[i]
for j, (k, (c, m, n)) in enumerate(C.items()):
    a = fig.add_subplot(g[1, 3 * j:3 * j + 3]); I = M["direct"]["clean"] if k == "cleaned" else img
    if k == "gaussian": from scipy.ndimage import gaussian_filter; I = gaussian_filter(img, 1.0)
    I = np.clip(I, *np.percentile(I, [.5, 99.5])); a.imshow(I ** 1.0, cmap="gray"); a.scatter(*ref.T, s=70, fc="none", ec="#f2a600", lw=1.2); a.scatter(*M[k]["xy"].T, s=9, color="#ec4647"); a.set_title(f"{n}\nimage {i}: F1 {F[i, j]:.2f}", fontsize=9.5); a.axis("off")
fig.text(.5, .07, "Yellow rings: reference columns. Red dots: columns found. Shown: the image where cleaning did worst.", ha="center", fontsize=10); fig.savefig("figure.png", bbox_inches="tight")
