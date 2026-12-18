"""stem.png: one image filled at two shares of lines, and what is lost at which distance between lines.
python figure.py   (needs the images and results/*.jsonl)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import fill, images, masks, measure as me, run
from summary import HERE, get, lattice, mean

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True})
SH = run.SHARES
fig = plt.figure(figsize=(15, 11))
top = fig.add_gridspec(2, 5, left=.01, right=.99, top=.925, bottom=.42, wspace=.03, hspace=.14)
low = fig.add_gridspec(1, 4, left=.05, right=.99, top=.335, bottom=.06, wspace=.34)

# the image: the lattice image whose F1 with our fill at 12.5 % is closest to the middle of all
v = lattice(get(arm="lines", scan="jittered", share=.125, method="gp"))
v = [r for r in v if r["what"] == "lattice"]
pick = sorted(v, key=lambda r: r["f1"])[len(v) // 2]
x = [x for x in images.listing("test") if x["id"] == pick["id"]][0]
s = run.scene(x)
px, a = s["px"], s["a"]
w = int(3000 / px)
o = (a.shape[0] - w) // 2
cut = np.s_[o:o + w, o:o + w]
for r, f in enumerate((.25, .125)):
    reg, jit = masks.mask("regular", f), masks.mask("jittered", f, seed=x["id"])
    lin, gp = fill.linear(np.where(reg, a, 0), reg), fill.lattice_gp(np.where(jit, a, 0), jit, px, **run.GP)
    show = [("Full scan", a), (f"{100 * f:g} % of the lines, unevenly spaced", np.where(jit, a, np.nan)), ("Even lines, interpolated", lin), ("Uneven lines, Gaussian process", gp["image"]), ("Its uncertainty (bright = unsure)", gp["sd"])]
    for c, (t, b) in enumerate(show):
        ax = fig.add_subplot(top[r, c]); ax.grid(False)
        if c == 4:
            ax.imshow(b[cut], cmap="magma", vmin=0, vmax=np.percentile(gp["sd"], 99.5))
        else:
            cm = plt.get_cmap("gray").copy(); cm.set_bad("#1d3557")
            ax.imshow(b[cut], cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        if c in (2, 3):
            got = me.columns(b, px, s["kind"], s["level"])[0]
            i, j, d = me.match(s["ref"], got, px)
            bad = np.ones(len(got), bool); bad[j] = False
            lost = np.ones(len(s["ref"]), bool); lost[i] = False
            ax.plot(got[bad][:, 1] - o, got[bad][:, 0] - o, "x", c=ORANGE, ms=7, mew=2)
            ax.plot(s["ref"][lost][:, 1] - o, s["ref"][lost][:, 0] - o, "o", mfc="none", c="#f2a600", ms=8, mew=1.6)
        if c in (0, 2, 3):
            y = s["is_planted"]
            seen = me.dimness(b, px, s["sites"], s["vec"])[y] > .25
            for q, k in zip(s["sites"][y] - o, seen):
                ax.plot(q[1], q[0], "s", mfc="none", c=AQUA if k else "#ec4647", ms=14, mew=2)
        ax.set_xlim(-.5, w - .5); ax.set_ylim(w - .5, -.5); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t, fontsize=10)
        if c == 0:
            ax.plot([w * .06, w * .06 + 1000 / px], [w * .94] * 2, c=INK, lw=4); ax.text(w * .06, w * .905, "1 nm", color=INK, weight="bold", bbox=dict(fc="w", ec="none", alpha=.7, pad=1))
fig.text(.01, .982, f"A  The middle image of the first test for our fill (scan of {x['session'][:10]}, {px:.0f} pm per pixel)", fontsize=11, weight="bold")
fig.text(.01, .962, "Squares: atom columns that we dimmed by half (green = seen as weak, red = hidden). Orange cross: invented column. Yellow ring: lost column. Lines were removed afterwards from a full scan.", fontsize=10)


def axis(ax, title, y):
    ax.set_xscale("log"); ax.set_xticks([6.25, 10, 12.5, 25, 50]); ax.set_xticklabels(["6", "10", "12.5", "25", "50"]); ax.minorticks_off()
    ax.set(xlabel="Share of the electrons of the full scan (%)", ylabel=y); ax.set_title(title, loc="left", weight="bold", fontsize=11)


LINES = [("dose", "full", "raw", INK, "every line, faster, no fill"), ("lines", "linehop", "gp", AQUA, "hopping beam, Gaussian process"),
         ("lines", "jittered", "gp", ORANGE, "uneven lines, Gaussian process"), ("lines", "regular", "linear", BLUE, "even lines, interpolated")]


def curve(ax, key, pick, arm, scan, n, c, l, **k):
    f = [f for f in SH if get(arm=arm, scan=scan, share=f, method=n)]
    t = np.array([mean(pick(get(arm=arm, scan=scan, share=q, method=n)), key, 2000) for q in f])
    ax.fill_between(100 * np.array(f), t[:, 1], t[:, 2], color=c, alpha=.10, lw=0)
    ax.plot(100 * np.array(f), t[:, 0], "-o", c=c, lw=2, ms=5, label=l, **k)


ax = fig.add_subplot(low[0])
for p in LINES:
    curve(ax, "f1", lattice, *p)
ax.set_ylim(.35, 1.0); axis(ax, "B  First test: lattice kept?", "Atom columns, F1 (1 = perfect)")
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax = fig.add_subplot(low[1])
for p in LINES:
    curve(ax, "vac_found", lattice, *p)
ax.set_ylim(0, 1); axis(ax, "C  First test: weak columns seen?", "Dimmed columns recognised (share)")
ax = fig.add_subplot(low[2])
for p in LINES:
    curve(ax, "vac_false", lattice, *p)
ax.set_ylim(0, .5); axis(ax, "D  First test: weak ones invented?", "Intact columns called weak (share)")
ax = fig.add_subplot(low[3])                                  # the same comparison on sessions never used before
for k, (arm, scan, n, c, l) in enumerate(LINES[::-1]):
    t = np.array([mean(lattice(get(p, arm=arm, scan=scan, share=.125, method=n)), "f1", 2000) for p in ("test", "fresh")])
    x0 = np.arange(2) + .07 * (k - 1.5)
    ax.errorbar(x0, t[:, 0], [t[:, 0] - t[:, 1], t[:, 2] - t[:, 0]], fmt="-o", c=c, lw=2, ms=6, elinewidth=1.2, capsize=3)
ax.set(xlim=(-.35, 1.35), ylim=(.6, 1), xticks=[0, 1], ylabel="Atom columns, F1, at 12.5 %")
ax.set_xticklabels(["first test", "new sessions"])
ax.set_title("E  And on new sessions?", loc="left", weight="bold", fontsize=11)
fig.savefig(f"{HERE}/../stem.png", dpi=110)
print("image", pick["id"], pick["session"], pick["f1"])
