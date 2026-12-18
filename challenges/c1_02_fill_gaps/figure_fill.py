"""fill.png (filled cells, typical and worst) and gain.png (planned against even lines, every recording). Run next_frame.py test, next_frame_undated.py and holes.py first.
python figure_fill.py > results/figure_fill.txt"""
import os, csv, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import next_frame as N, next_frame_undated as U

OUT = os.environ.get("OUT", os.path.join(N.HERE, "../../outputs/1.2_fill")); BLUE, GREY, F = "#2a78d6", "#8a8a86", .25
P = json.load(open(f"{N.HERE}/results/next_frame_params.json")); T = np.array(P["table"]); BETA = P["planned"]["beta"]
read = lambda f: [dict(r, mse=float(r["mse"]), budget=float(r["budget"])) for r in csv.DictReader(open(f"{N.HERE}/results/{f}"))]
NEW, OLD = read("next_frame_undated_rows.csv"), read("next_frame_rows.csv")


# ------------------------------------------------------------------ fill.png
def example(rec, choose):
    """The closed loop up to the chosen frame: full scan, lines measured, our fill, fill from even lines, number of the frame, ratio of the errors"""
    n, _, _, a, b = N.ratio([r for r in NEW if r["recording"] == rec], F); r = b / a; i = choose(r); s = U.sequences(rec)[0]; X = s[2]
    R = N.run((rec, s[1][:i + 2], X[:i + 2]), F, "planned", BETA, P["planned"]["par"], T); y = N.fill(X[0], N.even(len(X[0]), int(round(F * len(X[0])))))
    for x, q in zip(X[1:], R): rows = np.array(list(map(int, q["rows"].split()))); y = N.fill(x, rows, y, BETA)
    ev = N.even(len(x), len(rows)); miss = np.ones(x.shape, bool); miss[rows] = False; e = ((y - x)[miss] ** 2).mean(); assert abs(e - b[i]) < 1e-6
    print(f"{rec}: {s[1][i + 1]}, planned {b[i] * 1e3:.3f}, even {a[i] * 1e3:.3f}, ratio {r[i]:.2f} (median of the recording {np.median(r):.2f})")
    return x, miss, y, N.linear(x, ev), s[1][i + 1].split(".")[0], r[i]


H = np.load(f"{OUT}/holes.npz"); e = lambda q: np.array([((a - b)[m] ** 2).mean() * 1e3 for a, b, m in zip(H[q], H["full"], H["miss"])]); es, en = e("smooth"), e("net")
typical = int(np.argsort(en / es)[len(es) // 2 - 1]); worst = int(en.argmax())
for t, k in (("typical", typical), ("worst", worst)): print(f"holes, {t}: {H['name'][k]}, smooth {es[k]:.2f}, network {en[k]:.2f}, ratio {en[k] / es[k]:.2f}")
a1 = example("001-093", lambda r: int(np.argsort(r)[len(r) // 2])); a2 = example("02-33", lambda r: int(r.argmax()))
rows = [(a1[:4], "Skipped lines, typical:\na quarter of the lines,\nchosen beforehand", ("our fill", "fill from even lines"), f"file {a1[4]}: \nerror {a1[5]:.2f} x even lines"),
        (a2[:4], "Skipped lines, worst:\nthe image had jumped", ("our fill", "fill from even lines"), f"file {a2[4]}: \nerror {a2[5]:.1f} x even lines"),
        ([H[q][typical] for q in ("full", "miss", "smooth", "net")], "Holes, typical:\nsmoothest surface\n(our answer)", ("our fill", "our network"), f"network error {en[typical] / es[typical]:.1f} x ours"),
        ([H[q][worst] for q in ("full", "miss", "smooth", "net")], "Holes, worst:\nthe cell body is hidden,\nboth fail", ("our fill", "our network"), f"network error {en[worst] / es[worst]:.1f} x ours")]
fig, ax = plt.subplots(4, 6, figsize=(15.5, 10.6), gridspec_kw=dict(wspace=.04, hspace=.14, height_ratios=[.8, 1, 1, 1]))
for r, ((x, miss, y, z), side, (ny, nz), note) in enumerate(rows):
    top = max(np.percentile(abs(y - x)[miss], 99), np.percentile(abs(z - x)[miss], 99))
    for c, (im, t) in enumerate(((x, "full scan (truth)"), (x, f"given (blue: missing, {miss.mean():.0%})"), (y, ny), (z, nz), (abs(y - x), "error of our fill"), (abs(z - x), f"error, {nz.replace('fill from ', '').replace('our ', '')}"))):
        a = ax[r, c]; a.imshow(im, cmap="gray" if c < 4 else "magma", vmin=0, vmax=1 if c < 4 else top, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=11)
        if c == 1: a.imshow(np.dstack([np.full(miss.shape, v) for v in (.16, .47, .84)] + [miss * 1.]), interpolation="nearest")
    ax[r, 0].set_ylabel(side + "\n\n" + note, fontsize=11, rotation=0, ha="right", va="center", labelpad=8)
fig.savefig(f"{N.HERE}/fill.png", dpi=100, bbox_inches="tight")

# ------------------------------------------------------------------ gain.png
clean = {n for q in N.sequences(3, drop_patched=True) for n in q[1][1:]}; Y = [r for r in OLD if r["recording"][0] == "D" and r["name"] in clean]
bars = []; rng = np.random.default_rng(0)
for lab, X in [("one cell,\nJune 16-17, 2020", [r for r in OLD if r["recording"] == "C"])] + [(f"{t}\nfiles {k}", [r for r in NEW if r["recording"] == k]) for k, t in (("001-093", "one cell,"), ("02-33", "one cell, two jumps,"), ("002-052 (2)", "many cells, fast,"))]:
    v = []
    for f in (.25, .4): n, m, w, a, b = N.ratio(X, f); v.append((m, *U.spread(a, b), np.median(b / a), w))
    bars.append((lab + f"\n{n} frames", v))
v = []
for f in (.25, .4):                                                     # 2022: whole days drawn again, not frames
    n, m, w, a, b = N.ratio(Y, f); day = np.array([r["recording"] for r in Y if r["policy"] == "even" and r["budget"] == f]); g = [np.array([a[day == d].sum(), b[day == d].sum()]) for d in sorted(set(day))]
    q = np.array([np.sum([g[i] for i in rng.integers(len(g), size=len(g))], 0) for _ in range(10000)]); v.append((m, *np.percentile(q[:, 1] / q[:, 0], [2.5, 97.5]), np.median(b / a), w))
bars.append((f"{len(g)} days of 2022,\nfaulty images left out\n{n} frames", v))
fig, ax = plt.subplots(figsize=(12, 4.6))
for i, (lab, v) in enumerate(bars):
    for j, (m, lo, hi, med, w) in enumerate(v):
        x = i + (-.2, .2)[j]; c = (BLUE, "#9cc3f0")[j]; ax.bar(x, m, .36, color=c, label=("25 % of the lines measured", "40 %")[j] if not i else None); ax.plot([x, x], [lo, hi], color="#222", lw=1.6)
        ax.plot(x, med, "D", color="white", mec="#222", ms=6, label="median of the frames" if i + j == 0 else None); ax.text(x, .04, f"{m:.2f}", ha="center", color="white" if not j else "#111", fontsize=11)
    print(lab.replace("\n", " ") + ": " + "; ".join(f"{f} ratio {m:.2f} ({lo:.2f}-{hi:.2f}), median {med:.2f}, better in {w:.0%}" for f, (m, lo, hi, med, w) in zip(("25 %", "40 %"), v)))
ax.axhline(1, color="#222", lw=1, ls="--"); ax.text(-.62, 1.02, "even lines = 1", fontsize=10, va="bottom"); ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=10); ax.set_ylim(0, 1.6); ax.set_xlim(-.65, len(bars) - .5); ax.set_ylabel("error of planned lines / even lines", fontsize=11)
ax.set_title("Next frame, rule frozen. Below 1: planning helps. Black lines: 95 % range", loc="left", fontsize=12); ax.legend(frameon=False, ncol=3, fontsize=10, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{N.HERE}/gain.png", dpi=110, bbox_inches="tight")
