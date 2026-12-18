"""One found and two missed scans as images.   python figure_scans.py RUN_DIR [NAME]   (RUN_DIR as for table.py) -> c310_scans.png

Chosen by rule, not by looks: the first double tip of the validation set; the missed damage that changes the image most in all 200 practice scans
(max_abs_D_nm in the kit's label file); the first missed scan of the validation set. "First": in the order of the file."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gen import KIT
from evaluation import row_container
from evaluation.baseline import level_image

run, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ours"
TAU = float(open("tau.txt").read()); GREEN, RED, BLUE = "#1fa34a", "#d62728", "#0072b2"
KIND = ("clean", "blunting", "fracture", "double tip", "debris")


def labels(split):
    out = json.load(open(f"{KIT}/data/release/{split}/manifest_{split}.json"))
    for l in out:
        l["p"] = np.load(f"{run}/{name}_{split}/{l['scan_id']}.npz")["p_deg"]; h = np.flatnonzero(l["p"] >= TAU); l["alarm"] = int(h[0]) if h.size else -1
    return out


def image(l):
    """The scan as the detector gets it, then levelled for the eye only."""
    folder = f"{KIT}/data/gated/{l['split']}"; e = next(e for e in json.load(open(f"{folder}/manifest.json")) if e["scan_id"] == l["scan_id"]); z = np.empty((2, 1024, 1024), np.float32)
    with row_container.open_rows(f"{folder}/{e['file']}", e) as r:
        for _ in range(1024):
            y, z[0, y], z[1, y] = r.next_line(); r.submit(y, (0.0, [1, 0, 0, 0, 0]))
    return level_image(z[0], z[1])


tr, va = labels("train"), labels("val"); missed = [l for l in tr + va if l["degradation_class"] and l["alarm"] < 0]
good = next(l for l in va if l["degradation_class"] == 3); big = max(missed, key=lambda l: l["max_abs_D_nm"]); first = next(l for l in va if l in missed)
ROWS = [(good, "FOUND", (560, 450)), (big, "MISSED", (20, 330)), (first, "MISSED", (650, 290))]                    # last: top left corner of the enlarged square, 300 lines wide
plt.rcParams.update({"font.size": 12.5}); f, ax = plt.subplots(3, 3, figsize=(12.6, 13.4), gridspec_kw=dict(width_ratios=(1, 1, .75)), layout="constrained")
for (a, b, c), (l, word, (y0, x0)) in zip(ax, ROWS):
    z = image(l); on, t = l["onset_line"], l["alarm"]; v = dict(cmap="gray", vmin=np.percentile(z, 2), vmax=np.percentile(z, 99.6), interpolation="antialiased")
    for q in (a, b): q.imshow(z, **v)
    for q, w in ((a, 1023), (b, x0 + 299)): q.axhline(on, color=GREEN, lw=2); q.set_xticks([])
    b.set_xlim(x0, x0 + 299); b.set_ylim(y0 + 299, y0); a.add_patch(plt.Rectangle((x0, y0), 299, 299, fill=False, ec="#ffb000", lw=1.6)); a.set_ylabel("scan line")
    [s.set(color="#ffb000", lw=1.6) for s in b.spines.values()]
    a.set_title(f"{l['scan_id'][5:].replace('val', 'validation').replace('_', ' ')}: {KIND[l['degradation_class']]} from line {on}"); b.set_title("the yellow square, enlarged")
    c.plot(l["p"], np.arange(1024), color=BLUE, lw=1.4); c.axvline(TAU, color=RED, ls="--", lw=1.6); c.text(TAU - .03, 30, "alarm level", color=RED, rotation=90, ha="right", va="top", fontsize=10.5); c.axhline(on, color=GREEN, lw=2); c.set_xlim(-.02, 1.06); c.set_ylim(1023, 0); c.set_yticks([])
    c.set_title(f"{word}, at line {t}" if t >= 0 else f"{word}, no alarm", color=RED if t < 0 else GREEN, fontweight="bold"); c.set_xlabel("damage probability")
    print(l["scan_id"], KIND[l["degradation_class"]], l["sample_category"], l["pixel_size_nm"], "nm/px, onset", on, "alarm", t, "largest probability %.3f" % l["p"].max(), "largest change %.1f nm" % l["max_abs_D_nm"])
f.savefig("c310_scans.png", dpi=80)
