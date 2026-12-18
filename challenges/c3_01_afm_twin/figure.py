"""Tables and paired tests from the first scans (results/eval_K.json, all points); result.png from the second scans of the same settings, with the organisers' score (results/scores.json). Needs no twin account.   python figure.py"""
import json
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from control import OUT

E = {int(f.stem[5:]): json.load(open(f)) for f in OUT.glob("eval_*.json")}; E = {k: E[k] for k in sorted(E) if all(t in E[k] for t in ("default", "published", "task1", "fixed"))}; ks = list(E)
has = lambda task: [k for k in ks if E[k].get(task)]
def value(r, key): return max(r["force"], 0) if key == "force" else -r["fmin"] if key == "pull" else max(r["force"], -r["fmin"]) if key == "either" else r[key]      # force: largest pushing force (a tiny negative one means that the tip never pushed); pull: largest pulling force; either: the larger of the two
get = lambda task, key, sel=None: np.array([value(E[k][task], key) for k in (has(task) if sel is None else sel)], float)
med = lambda a: f"{np.median(a):.3g} [{a.min():.3g}, {a.max():.3g}]"

print(f"samples {ks}; median [smallest, largest]"); [print(f"under 5 nN, {name}:", {t: f"{int((get(t, key, ks) < 5).sum())}/{len(ks)}" for t in ("default", "published", "task1", "fixed")}) for key, name in (("force", "pushing"), ("pull", "pulling"), ("either", "both"))]; print("free amplitude chosen by the search of task 1:", {k: E[k]["task1"]["A0"] for k in ks})
for task, name in (("default", "default settings"), ("published", "published method, 0.1-2 V"), ("published_1v", "published method, 0.1-1 V"), ("task1", "task 1, our search"), ("fixed", "one fixed setting"), ("task2_plain", "task 2, scan-only"), ("task2", "task 2, ours"), ("task3", "task 3, ours")):
    s = has(task); print(f"{name:26s} n {len(s):2d} | pushing {med(get(task, 'force')):22s} nN, pulling {med(get(task, 'pull')):18s}, the larger {med(get(task, 'either')):18s} | image error {med(get(task, 'true_err')):19s} nm | trace-retrace {med(get(task, 'trace_retrace')):20s} nm | rate {med(get(task, 'rate')):12s} Hz"
                       + (f" | force in the search {med(get(task, 'search_force'))} nN | lines {np.median(get(task, 'lines_used')):.0f}" if "search_force" in E[s[0]][task] else ""))


def paired(a, b, key, sel):
    x, y = get(a, key, sel), get(b, key, sel); d = x - y; r = np.random.default_rng(0); m = np.median(d[r.integers(len(d), size=(20000, len(d)))], 1)
    print(f"  {a} - {b}, {key}: median difference {np.median(d):+.2f} [95 % bootstrap {np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}], lower in {int((d < 0).sum())}, equal in {int((d == 0).sum())}, of {len(d)}, Wilcoxon p {wilcoxon(x, y).pvalue:.4f}")


dev = json.load(open(OUT / "dev_choice.json")); grid = {k: {(r["A0"], r["ratio"]): r for r in q} for k, q in dev.items()}       # the fixed setting comes from the two development samples only
print("\nchoice of the fixed setting on development samples 0 and 1: mean score (trace-retrace + 0.2 amplitude error) and largest force of the settings that stay under 4.85 nN on both")
for s in sorted(set(grid["0"]) & set(grid["1"])):
    q = [grid[k][s] for k in "01"]
    if max(r["force"] for r in q) < 4.85: print(f"  {s[0]:.2f} V, {100 * s[1]:.0f} %: score {np.mean([r['trace_retrace'] + .2 * r['amp_rel'] for r in q]):.3f}, force {max(r['force'] for r in q):.1f} nN")
print("\npaired on the same samples:")
for b in ("published", "default"):
    for key in ("force", "true_err"): paired("task1", b, key, ks); paired("fixed", b, key, ks)
for key in ("force", "pull", "true_err"): paired("fixed", "task1", key, ks)
probe = {(r["sample"], r["task"]): r for r in json.load(open(OUT / "new_probe.json")) if r["probe"] == "AC240"}; clean = [{t: E[k][t] for t in ("default", "fixed")} for k in ks if 8 <= k <= 11] + [{t: probe[k, t] for t in ("default", "fixed")} for k in sorted({k for k, _ in probe})]
print(f"\nthe {len(clean)} samples never seen before the setting was fixed (8-11 here, 12-14 and 26-28 of new_probe.json):")
for t in ("default", "fixed"): q = {c: np.array([value(r[t], c) for r in clean]) for c in ("force", "pull", "either", "true_err")}; print(f"  {t:8s} pushing {med(q['force'])}, pulling {med(q['pull'])}, the larger {med(q['either'])} nN, under 5 nN both ways {int((q['either'] < 5).sum())}/{len(clean)}; height error {med(q['true_err'])} nm")
print("  height error, fixed / default:", sorted(round(r["fixed"]["true_err"] / r["default"]["true_err"], 2) for r in clean)); kA = 3.43 * 54.4 * .25; print(f"  pulling force of the fixed setting / (stiffness x free amplitude), all samples: {min(get('fixed', 'pull').min(), min(-r['fixed']['fmin'] for r in clean)) / kA:.3f} to {max(get('fixed', 'pull').max(), max(-r['fixed']['fmin'] for r in clean)) / kA:.3f}")
paired("task2", "task2_plain", "force", has("task2_plain")); print("    ratio per sample", np.round(get("task2", "force", has("task2_plain")) / get("task2_plain", "force"), 2).tolist())
print("\npublished method, amplitude range 0.1-2 V and 0.1-1 V, and ours (nN):")
for k in has("published_1v"): print(f"  sample {k}: chosen setting " + ", ".join(f"{E[k][t]['force']:.2f}" for t in ("published", "published_1v", "task1")) + " | during the search " + ", ".join(f"{E[k][t]['search_force']:.0f}" for t in ("published", "published_1v", "task1")))
starts = [t for t in ("published", "published_1v", "published_1v_s1", "published_1v_s2") if has(t)]; print("\npublished method, runs with another range or random start, force (nN) and force in the search, per sample:")
for k in ks: print(f"  sample {k}: " + ", ".join(f"{t} {E[k][t]['force']:.2f} ({E[k][t]['search_force']:.0f})" for t in starts if E[k].get(t)))
print("\ntask 2: share of pixels that are repulsive by the phase, and by the sign of the mean force:", {k: (round(1 - E[k]["task2"]["attractive"], 3), round(E[k]["task2"]["pushing"], 2)) for k in has("task2")})
r = {k: (E[k].get("task3") or {}).get("rate", 0) for k in ks}; print("task 3, rate per sample (0: none found):", r, "| median of those found:", np.median([v for v in r.values() if v]), "| with the failures as 0:", np.median(list(r.values())), "| at 1 Hz:", sum(v == 1 for v in r.values()), "| over 5 nN:", [k for k in has("task3") if E[k]["task3"]["force"] > 5])
for rate in (1., 4.):
    q = [c for k in has("task4") for c in E[k]["task4"] if c["rate"] == rate]; f = lambda g: np.median([c["fixed"][g]["amp_rel"] for c in q]); t = np.array([c["tuned"]["amp_rel"] for c in q]); d = np.array([c["fixed"]["30.0"]["amp_rel"] for c in q])
    print(f"task 4 at {rate:.0f} Hz, amplitude error in % of the setpoint, {len(q)} samples: tuned {np.median(t):.2f}, default gain 30 {f('30.0'):.2f}, gain 2 {f('2.0'):.1f}, gain 90 {f('90.0'):.1f}; tuned better than the default in {int((t < d).sum())}/{len(q)}")

S = json.load(open(OUT / "scores.json")); second = lambda task, key, sel: np.array([S[f"AC240_{k}_{task}"][dict(force="push", pull="pull", true_err="error")[key]] for k in sel]); FLOOR = .05; order = sorted(ks, key=lambda k: -S[f"AC240_{k}_default"]["push"]); x = np.arange(len(order)); fig, (ax, px, bx) = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1.2, 1)))
STYLE = (("default", -.0, dict(marker="s", s=50, color="0.45", label="twin's default settings")), ("published", -.24, dict(marker="D", s=38, facecolor="white", edgecolor="#d35400", lw=1.5, label="published method (our simplified version)")),
         ("task1", 0., dict(marker="o", s=55, color="#1f5fa8", label="our search, sample by sample")), ("fixed", .24, dict(marker="^", s=55, color="#1e8449", label="one fixed setting, no search")))
for a, top in ((ax, 200), (px, 12)): a.axhspan(5, top, color="#c0392b", alpha=.08, lw=0); a.axhline(5, color="#c0392b", lw=1.2)
ax.text(len(order) - .55, 5.6, "above our 5 nN limit", color="#c0392b", fontsize=10, ha="right"); px.set_ylim(0, 12)
for task, dx, style in STYLE:
    ax.scatter(x + dx, np.maximum(second(task, "force", order), FLOOR), zorder=3, **style); px.scatter(x + dx, second(task, "pull", order), zorder=3, **style)
    if task != "default": bx.scatter(x + dx, second(task, "true_err", order) / second("default", "true_err", order), zorder=3, **style)
bx.axhline(1, color="0.45", lw=1.2); bx.text(len(order) - .55, 1.04, "default settings", color="0.35", fontsize=9, ha="right"); bx.set_ylim(0, 1.25)
ax.set_yscale("log"); ax.set_ylim(.035, 150); ax.set_yticks([FLOOR, .1, 1, 10, 100]); ax.set_yticklabels(["no push", "0.1", "1", "10", "100"]); ax.minorticks_off()
for a in (ax, px, bx): a.set_xlim(-.6, len(order) - .4); a.set_xticks(x); [a.axvline(v + .5, color="0.92", lw=1, zorder=0) for v in x[:-1]]; [a.spines[s].set_visible(False) for s in ("top", "right")]
bx.set_xticklabels([str(k) for k in order]); bx.set_xlabel("simulated sample (2-11: stiff lines on soft grooves; 20-25: other surfaces)"); ax.set_ylabel("largest pushing force (nN)"); px.set_ylabel("largest pulling\nforce (nN)"); bx.set_ylabel("height error,\nshare of default's")
ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.23), ncol=2, fontsize=9, frameon=False); fig.tight_layout(); fig.savefig("result.png", dpi=130)
