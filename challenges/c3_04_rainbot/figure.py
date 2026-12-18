"""python figure.py -> result.png, from results/*.json. Also prints the search table."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE

load = lambda n: json.load(open(os.path.join(HERE, "results", n)))
F, M, S = load("filter.json")["table (mean, sd over seeds)"], load("mixing.json")["left_out_campaign"], load("search.json") + load("search_other_law.json")
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.05, 1.3]})

for k, (name, label, colour) in enumerate((("camera", "camera as it is", GREY), ("starter", "organisers' starter", ORANGE), ("colour left out", "ours, colour never seen", BLUE))):
    v = [F[f"new light | {name}"][m] for m in ("match", "stable")]
    x = np.arange(2) + (k - 1) * 0.27
    ax[0].bar(x, [a for a, _ in v], 0.24, color=colour, label=label, yerr=[s for _, s in v], ecolor=INK, error_kw={"lw": 1})
    for a, (b, s) in zip(x, v):
        ax[0].text(a, b + s + 0.15, f"{b:.1f}", ha="center")
ax[0].set_xticks([0, 1], ["Match: same recipe,\nmade again", "Stable: same liquid,\nlater (95th pct)"])
ax[0].set_ylabel("colour error, ΔE00 (low is good)")
ax[0].set_title("1. Reading colours, light changed")
ax[0].set_ylim(0, 16)
ax[0].legend(frameon=False, loc="upper left")

names = {"mean of the pure colours (linear in RGB)": "linear mix of RGB", "Beer-Lambert, one band per colour channel": "Beer-Lambert per channel", "same, with an offset": "... with an offset",
         "Gaussian process, no physics": "smooth interpolation", "Kubelka-Munk (dyes that also scatter)": "Kubelka-Munk\n(dyes that scatter)", "Beer-Lambert, then the camera's colour matrix": "Beer-Lambert +\ncamera matrix"}
v = [M[n]["median"] for n in names]
ax[1].barh(range(6), v, 0.6, color=[GREY] * 4 + [AQUA, BLUE])
for i, a in enumerate(v):
    ax[1].text(a + 0.2, i, f"{a:.1f}", va="center")
ax[1].set_yticks(range(6), names.values())
ax[1].invert_yaxis()
ax[1].set_xlabel("median error on a run never seen, ΔE00")
ax[1].set_title("2. Predicting colours (real readings)")

style = {"random": ("random", GREY, "-"), "GP on the distance (organisers' scheme)": ("published scheme, rebuilt", ORANGE, "-"), "GP on the colour": ("GP on the colour", AQUA, "-"),
         "GP on the colour, with past data": ("GP on the colour, past data", AQUA, "--"), "ours": ("ours", BLUE, "-"), "ours, with past data": ("ours, past data", BLUE, "--")}
own = [r for r in S if r["kind"] == "made" and r["campaign"] != "no law" and r["law"] == "ours"]
for n, (label, colour, line) in style.items():
    e = np.array([np.array(r["true"]) - r["floor"] for r in own if r["planner"] == n])
    ax[2].plot(range(1, 25), np.median(e, axis=0), line, color=colour, lw=2, label=label)
ax[2].set_xlabel("trials")
ax[2].set_ylabel("median error above the best recipe, ΔE00")
ax[2].set_title("3. Reaching a target (simulation, our law)")
ax[2].set_xticks([1, 4, 8, 12, 16, 20, 24])
ax[2].set_ylim(0)
ax[2].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "result.png"), dpi=130)

out = {}
for title, pick in (("made, dyes of one campaign", lambda r: r["kind"] == "made" and r["campaign"] != "no law" and r["law"] == "ours"), ("made, no mixing law", lambda r: r["kind"] == "made" and r["campaign"] == "no law"),
                    ("any colour, dyes of one campaign", lambda r: r["kind"] == "free" and r["campaign"] != "no law"), ("made, Kubelka-Munk", lambda r: r["law"] != "ours" and not r["drift"]),
                    ("made, Kubelka-Munk and drifting light", lambda r: r["law"] != "ours" and r["drift"])):
    print(title)
    for n in dict.fromkeys(r["planner"] for r in S):
        R = [r for r in S if pick(r) and r["planner"] == n]
        e = np.array([np.array(r["true"]) - r["floor"] for r in R])
        hit = np.array([next((i + 1 for i, v in enumerate(x) if v <= 2), 99) for x in e])
        out[f"{title} | {n}"] = row = dict(searches=len(R), extra_error_at_1_4_8_24=np.median(e[:, [0, 3, 7, 23]], axis=0).round(1).tolist(), trials_to_within_2=float(np.median(hit)), within_2_after_24=round(float((hit < 99).mean()), 2))
        print("  ", n, row)
R = [r for r in S if r["planner"] == "ours, with past data" and r["campaign"] != "no law" and r["law"] == "ours"]
called, true = np.array([r["reach"] > 5 for r in R]), np.array([r["floor"] > 5 for r in R])
out["targets that cannot be reached (best recipe more than 5 away)"] = dict(targets=len(R), true=int(true.sum()), announced=int(called.sum()), right=int((called & true).sum()))
print(out["targets that cannot be reached (best recipe more than 5 away)"])
json.dump(out, open(os.path.join(HERE, "results", "search_table.json"), "w"), indent=1)
