"""Figure: what parse_gui sees, the focus loops, and the kit's scored test per task.
    python figure.py SCREENS_DIR runs/L1_seed4242 runs/L2_seed4242
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import agent
import detector

INK, GREY, BLUE, ORANGE = "#222222", "#8a8a8a", "#2166ac", "#c8641e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
runs = [Path(a) for a in sys.argv[2:]]
fig = plt.figure(figsize=(15, 8.6))

# a) the parse of a held-out screen
held = detector.split(sys.argv[1])[1]
f = next((h for h in held if h.stem.startswith("sem") and not h.stem.endswith("_max")), held[0])
img = np.asarray(Image.open(f.with_suffix(".png")).convert("RGB"))
pred = agent.parse_image(img, device="cpu")
colors = {t: plt.cm.tab10(i % 10) for i, t in enumerate(detector.TYPES)}
ax = fig.add_axes([0.01, 0.38, 0.56, 0.57])
ax.imshow(img); ax.axis("off")
for p in pred:
    x0, y0, x1, y1 = p["bbox"]
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.4, color=colors[p["type"]]))
seen = sorted({p["type"] for p in pred})
ax.legend([plt.Line2D([0], [0], color=colors[t], lw=3) for t in seen], seen, loc="lower left", fontsize=8, ncol=3)
ax.set_title("a) The controls found on a held-out random layout, from the screenshot alone", fontsize=10, loc="left")


# b), c) the focus series of the scored test, read from the logs
def series(log):
    out = []
    for m in re.finditer(r"series \([un]m: detail\): (.*?) -> (-?[\d.]+)", log.read_text()):
        out.append((np.array([[float(v) for v in q.split(": ")] for q in m.group(1).split(", ")]), float(m.group(2))))
    return out


for k, (g, unit, title, col) in enumerate((("sem", "µm", "b) SEM focus loop: most fine detail", BLUE),
                                           ("tem300", "nm", "c) TEM focus loop: weakest film grain", ORANGE))):
    ax = fig.add_axes([0.05 + 0.28 * k, 0.07, 0.22, 0.22])
    s = series(runs[0].parent / ("%s_%s.log" % (runs[0].name, g)))
    if s:
        d, best = s[0]
        ax.plot(d[:, 0], d[:, 1], "o-", color=col, lw=1.2, ms=4)
        ax.axvline(best, color=INK, lw=1, ls="--")
        ax.text(best, ax.get_ylim()[1], " chosen", va="top", fontsize=8)
    ax.set_xlabel("change of working distance (µm)" if unit == "µm" else "defocus shown by the GUI (nm)")
    ax.set_ylabel("fine detail (a.u.)")
    ax.set_title(title, fontsize=10, loc="left")

# d) the scored test
guis, tasks, table = ["sem", "tem300", "tem200"], [], {}
for r in runs:
    for g in guis:
        for row in json.loads((r / g / "result.json").read_text())["runs"]:
            if row["task"] not in tasks:
                tasks.append(row["task"])
            if row["ok"] is not None:
                table.setdefault((r.name, g, row["task"]), []).append(float(row["ok"]))
order = ["parse_gui", "open_gun_valve", "acquire_image", "find_feature", "change_magnification", "change_beam_diameter",
         "maximize_focus", "store_image", "run_api_sequence"]
tasks = [t for t in order if t in tasks]
cols = [(r.name, g) for r in runs for g in guis]
M = np.array([[np.mean(table[(r, g, t)]) if (r, g, t) in table else np.nan for r, g in cols] for t in tasks])
ax = fig.add_axes([0.70, 0.12, 0.29, 0.78])
ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4d9c6", "#ffffff", "#b7d3ea"]), vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, "n/a" if np.isnan(M[i, j]) else "%.2f" % M[i, j], ha="center", va="center", fontsize=9)
ax.axvline(2.5, color=INK, lw=1)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(["level %s\n%s" % (r.split("_")[0][1:], {"sem": "SEM", "tem300": "300 kV", "tem200": "200 kV"}[g]) for r, g in cols], fontsize=8)
ax.set_yticks(range(len(tasks))); ax.set_yticklabels(tasks, fontsize=9)
ax.tick_params(length=0)
ax.set_title("d) The kit's test on an unseen seed: passed fraction\nof 2 placements (parse_gui: its score)", fontsize=10, loc="left")
plt.savefig("result.png", dpi=110)
print(np.round(M, 2))
