"""python figure.py DATA_DIR: draws result.png from the saved results and four of the raw scans."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from analyse import load, OUT

BLUE, ORANGE, GREY = "#2a6fbb", "#d9822b", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
rows = lambda n: list(csv.DictReader(open(OUT / n)))
col = lambda r, k: np.array([float(x[k]) for x in r])
info = json.loads((OUT / "summary.json").read_text())

fig = plt.figure(figsize=(14, 11))
g = fig.add_gridspec(3, 12, height_ratios=[1.05, 1, 1], hspace=.48, wspace=2.6)

s, V, px, zero, _ = load(sys.argv[1], 1)
t = rows("track_set1.csv")
off = [np.array(q["offset_nm"]) for q in info[0]["defects"]]
for j, v in enumerate((1.0, -0.4, -1.2, -2.0)):
    ax = fig.add_subplot(g[0, 3 * j:3 * j + 3])
    i = int(np.nonzero(V == v)[0][0])
    im = np.mean([s[k][n] for k in ("i_t", "i_r") for n in (i, i + 1)], 0) - zero
    im = gaussian_filter(im, 0.6 / px) * 1e3
    lo, hi = np.percentile(im, [.3, 99.7])
    h = ax.imshow(im, cmap="gray", extent=(0, 86, 86, 0), vmin=lo, vmax=hi)
    c = fig.colorbar(h, ax=ax, fraction=.046, pad=.03)
    c.ax.tick_params(labelsize=8)
    sd = float(t[i]["sd_nm"])
    for k, o in enumerate(off):
        y, x = float(t[i]["y_nm"]) + o[0], float(t[i]["x_nm"]) + o[1]
        ax.add_patch(plt.Circle((x, y), 6 if sd < 1 else 3 * sd + 4, fill=False, color=(BLUE, ORANGE)[k], lw=1.8, ls="-" if sd < 1 else ":"))
        ax.text(x + 7.5, y - 4, str(k + 1), color=(BLUE, ORANGE)[k], weight="bold")
    ax.set_title(f"{v:+.1f} V" + ("  position only inferred" if sd >= 1 else ""), fontsize=10)
    ax.set_xticks([0, 40, 80]); ax.set_yticks([0, 40, 80])
    ax.set_xlabel("x (nm)")
    if j == 0:
        ax.set_ylabel("y (nm)")
fig.text(.125, .9, "Current maps of series 1 (pA, zero-bias reading subtracted, mean of 4 maps)", fontsize=11, weight="bold")

for k in (1, 2):                                  # the curves the task asks for; the same for series 2 to 4 in results/iv_set*.csv
    ax = fig.add_subplot(g[1, 4 * k - 4:4 * k])
    r = [q for q in rows("iv_set1.csv") if int(q["defect"]) == k]
    v, bg, df, seen = col(r, "bias_V"), col(r, "background_nA"), col(r, "defect_nA"), col(r, "seen") > 0
    hid = v[~seen & (v < -.2)]
    ax.axvspan(hid.min() - .05, hid.max() + .05, color=GREY, alpha=.2, lw=0)
    ax.text(hid.mean(), 5e-4, "flagged:\nsame as\nsurface", ha="center", fontsize=9, color="#444")
    for j, part in enumerate((v > .05, v < -.05)):     # at 0 V only the amplifier is left
        ax.semilogy(v[part], abs(bg[part]), "--", color="k", lw=1.3, label=None if j else "surface beside it")
        ax.semilogy(v[part], abs(df[part]), "-o", color=(BLUE, ORANGE)[k - 1], ms=3.5, lw=1.4, label=None if j else f"on defect {k}")
    ax.set_ylim(2e-4, 60); ax.set_xlabel("sample bias (V)"); ax.set_ylabel("size of the current (nA)")
    ax.set_title(f"I-V curve of defect {k}, series 1", fontsize=11, weight="bold", loc="left")
    ax.legend(fontsize=8.5, loc="upper left")

ax = fig.add_subplot(g[1, 8:])
for d, mark in ((1, "o"), (2, "s")):
    for k in (1, 2):
        r = [q for q in rows(f"iv_set{d}.csv") if int(q["defect"]) == k]
        v, ra = col(r, "bias_V"), (col(r, "ratio_scan1") + col(r, "ratio_scan2")) / 2
        ok = np.abs(v) > .15
        for part in (v > .15, v < -.15):
            ax.plot(v[part], ra[part], "-" + mark, color=(BLUE, ORANGE)[k - 1], ms=4, lw=1, mfc=(BLUE, ORANGE)[k - 1] if d == 1 else "white", label=f"defect {k}, series {d}" if part[0] else None)
lost = [set(q["not_seen_V"]) for n in (0, 1) for q in info[n]["defects"]]
both = sorted(v for v in set.intersection(*lost) if v < -.2)
ax.axvspan(min(both) - .05, max(both) + .05, color=GREY, alpha=.2, lw=0)
ax.text(np.mean(both), .12, "flagged in\nboth series", ha="center", fontsize=8, color="#444")
ax.axhline(1, color="k", lw=.6)
ax.set_xlabel("sample bias (V)"); ax.set_ylabel("current on defect / beside it")
ax.set_title("Ratio of the two, series 1 and 2", fontsize=11, weight="bold", loc="left")
ax.legend(fontsize=8, loc="upper right")

ax = fig.add_subplot(g[2, :4])
for d, mark in ((1, "o"), (2, "s")):
    for k in (1, 2):
        r = [q for q in rows(f"iv_set{d}.csv") if int(q["defect"]) == k and float(q["bias_V"]) >= .5]
        ax.semilogx(col(r, "background_nA"), (col(r, "ratio_scan1") + col(r, "ratio_scan2")) / 2, mark, color=(BLUE, ORANGE)[k - 1], ms=5, mfc=(BLUE, ORANGE)[k - 1] if d == 1 else "white")
ax.set_xlabel("current beside the defect (nA)"); ax.set_ylabel("current on defect / beside it")
ax.set_title("Ratio at equal current, +0.5 to +2 V", fontsize=11, weight="bold", loc="left")

ax = fig.add_subplot(g[2, 4:8])
r = rows("shift_check.csv")
tm, vb = col(r, "time_s"), col(r, "bias_V")
ax.axvspan(tm[vb < -1.65].min() - 15, tm[vb < -1.65].max() + 15, color=GREY, alpha=.2, lw=0)
for k, c in ((1, BLUE), (2, ORANGE)):
    ok = col(r, f"strength{k}") > 7
    for a, mfc in (("x", c), ("y", "white")):
        p = col(r, f"{a}{k}_nm"); ref = p[ok & (vb > -.75) & (vb < -.25) & (tm < 1000)].mean()
        ax.plot(tm[ok], p[ok] - ref, "o", ms=3.5, color=c, mfc=mfc, mew=.9, label=f"defect {k}, {a}" + (" (fast)" if a == "x" else ""))
ax.text(1550, -5.2, "-2.0 to -1.7 V", ha="center", fontsize=9, color="#444")
ax.axvline(1550, color="k", lw=.6, ls=":"); ax.text(1400, 4.3, "series 1", ha="right", fontsize=9); ax.text(1760, 4.3, "series 2", fontsize=9)
ax.set_ylim(-8, 5.3); ax.set_xlabel("time (s)"); ax.set_ylabel("displacement (nm)")
ax.set_title("At -2.0 to -1.7 V 3-4 nm aside in x", fontsize=11, weight="bold", loc="left")
ax.legend(fontsize=8, loc="lower left", ncol=2)

ax = fig.add_subplot(g[2, 8:])
track = [q for q in rows("injection_set2.csv") if q["method"] == "tracker" and float(q["strength"]) > .15]
same, other = rows("series_baseline_same.csv"), rows("series_baseline_other.csv")
pick = lambda r, name: [q for q in r if q["method"] == name]
for r, c, lab, ls in ((track, BLUE, "our tracker", "-"), (pick(same, "series, same-line filter"), GREY, "simpler tracker, also ours", "-"),
                      (pick(same, "threshold per scan"), ORANGE, "threshold per scan", "-"), (pick(other, "tracker"), BLUE, None, ":"),
                      (pick(other, "series, same-line filter"), GREY, "dotted: other shape", ":"), (pick(other, "threshold per scan"), ORANGE, None, ":")):
    st = sorted({float(q["strength"]) for q in r})
    ax.plot(st, [np.mean([float(q["share_all"]) for q in r if float(q["strength"]) == u]) for u in st], "o" + ls, color=c, label=lab, mfc=c if ls == "-" else "white")
ax.set_xscale("log"); ax.set_xticks(st, [f"{u:g}" for u in st]); ax.minorticks_off(); ax.set_ylim(0, 1.38); ax.set_yticks(np.arange(0, 1.1, .2))
ax.set_xlabel("strength (1 = as real defect 1)"); ax.set_ylabel("share of all scans within 2 nm")
ax.set_title("Artificial defects in real scans", fontsize=11, weight="bold", loc="left")
ax.legend(fontsize=7.5, loc="upper left", ncol=2, columnspacing=1)
fig.savefig(Path(__file__).parent / "result.png", dpi=110, bbox_inches="tight")
