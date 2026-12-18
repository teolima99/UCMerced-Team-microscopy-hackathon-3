"""next_frame.png: the rule at work on one unseen frame, its error against even lines, and when it helps. Needs the output of next_frame.py test."""
import csv, json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import next_frame as N

R = [dict(r, mse=float(r["mse"]) * 1e3, budget=float(r["budget"])) for r in csv.DictReader(open(f"{N.HERE}/results/next_frame_rows.csv"))]
P = json.load(open(f"{N.HERE}/results/next_frame_params.json")); T = np.array(P["table"])
s = [s for s in N.sequences(3) if s[0] == "C"][0]; k = 30
r = N.run((s[0], s[1][:k + 1], s[2][:k + 1]), .25, "planned", P["planned"]["beta"], P["planned"]["par"], T)[-1]
rows = np.array(list(map(int, r["rows"].split()))); x = s[2][k]; ev = N.even(len(x), len(rows))
BLUE, GREY, ORANGE = "#1f5fa8", "#7a7a7a", "#d9822b"
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6), gridspec_kw=dict(hspace=.36, wspace=.2, width_ratios=[1.12, 1]))
a = ax[0, 0]; a.imshow(x, cmap="gray", aspect="auto")
for q in rows: a.axhline(q, color=BLUE, lw=.8)
a.set_title(f"A  One frame of recording C: the {len(rows)} lines chosen before it began", fontsize=10, loc="left"); a.set_ylabel("scan line"); a.set_xlabel("pixel along the line")
a = ax[0, 1]; H = np.arange(len(x))
for q, c, n in ((ev, GREY, "even lines"), (rows, BLUE, "planned lines")):
    e = ((N.linear(x, q) - x) ** 2).mean(1) * 1e3; a.plot(H, e, color=c, lw=1.4, label=f"{n}: mean {e.sum() / (len(x) - len(q)):.3f}")
a.set_title("B  Same frame: error of straight interpolation, line by line", fontsize=10, loc="left"); a.set_xlabel("scan line"); a.set_ylabel("squared error x 0.001"); a.legend(frameon=False, fontsize=9)
a = ax[1, 0]
for pol, c, n in (("even", GREY, "even lines"), ("planned", BLUE, "planned from previous frames"), ("hindsight", ORANGE, "limit: planned on the frame itself")):
    y = [np.mean([r["mse"] for r in R if r["recording"] == "C" and r["policy"] == pol and r["budget"] == f]) for f in N.BUDGETS]
    a.plot([100 * f for f in N.BUDGETS], y, "o-", color=c, lw=2, label=n)
a.set_ylim(0); a.set_xlabel("lines measured (%)"); a.set_ylabel("error on skipped lines x 0.001"); a.legend(frameon=False, fontsize=9)
a.set_title("C  Recording C, one cell, 55 frames (copy of last frame: 0.88)", fontsize=10, loc="left")
whole = {n for q in N.sequences(3, drop_patched=True) for n in q[1]}; TWO = {q[0] for q in N.sequences(3) if not set(q[1]) <= whole}      # days with images made of two scans
a = ax[1, 1]; g = collections.defaultdict(list)
for r in R:
    if r["budget"] == .25: g[r["recording"], r["policy"]].append(r["mse"])
for d in sorted({k[0] for k in g}):
    cx, y, n = np.mean(g[d, "copy"]), np.mean(g[d, "planned"]) / np.mean(g[d, "even"]), len(g[d, "even"])
    two = d in TWO; a.scatter(cx, y, s=25 + 6 * n, facecolor="none" if two else BLUE, edgecolor=BLUE, alpha=.8, lw=1.5); lab = "recording C" if d == "C" else d[2:]
    up = {"recording C": (14, -3), "2022-01-25": (-34, 10), "2022-04-19": (0, 8), "2022-04-25": (-66, -14), "2022-04-22": (4, -16)}.get(lab, (9, -3))
    if lab in ("2022-02-18", "2022-03-11", "2022-04-14"): continue                  # three dots on top of each other, named together below
    a.annotate(f"{lab} ({n})", (cx, y), xytext=up, textcoords="offset points", fontsize=8, ha="left")
a.annotate("also 2022-02-18 (1),\n03-11 (1), 04-14 (5)", (85, 1), xytext=(-30, -28), textcoords="offset points", fontsize=8)
a.axhline(1, color="k", lw=.8, ls=":"); a.set_xscale("log"); a.set_xlim(.6, 260); a.set_ylim(0, 1.6); a.set_xlabel("change from one frame to the next (x 0.001)"); a.set_ylabel("planned / even error, 25 % measured")
a.set_title("D  By recording (frames). Open: some images show two scans", fontsize=10, loc="left")
for a in ax.ravel()[1:]: a.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{N.HERE}/next_frame.png", dpi=110, bbox_inches="tight")
