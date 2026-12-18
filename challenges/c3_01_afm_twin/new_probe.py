"""Task 1 with probes that the methods were not developed on: is there a gentle setting, and does a search find it better than a simple rule?
python new_probe.py run [TASK ...] (needs the twin, resumable) | python new_probe.py (tables, paired tests, new_probe.png, from results/new_probe.json)
Samples 12-15 and 26-29 of bench.py were never used before. Tasks: default | fixed | scaled (the fixed setting with its free amplitude divided by the stiffness) | scaled55 (the same,
setpoint 55 %) | task1 (old search) | task1_up (new search). AC160 and AC55 served to develop the new search (samples 0, 1); NCH did not: it is not in the twin's list, we typed in
the nominal values of NANOSENSORS PPP-NCHR (42 N/m, 330 kHz, 125 um, tip radius about 7 nm); its quality factor (400) and tip height (12.5 um) are our assumption."""
import json, sys
import numpy as np
from control import OUT
F = OUT / "new_probe.json"; LIMIT = 5.
NCH = dict(probe="AC160", k=42., f0=330e3, Q=400., tip_radius=7e-9, lever_length=125e-6, tip_height=12.5e-6)
PROBES = dict(AC160=dict(probe="AC160"), NCH=NCH, AC240=dict(probe="AC240"), AC55=dict(probe="AC55"))
SAMPLES = dict(AC160=(12, 13, 14, 15, 26, 27, 28, 29), NCH=(12, 13, 14, 26, 27, 28), AC240=(12, 13, 14, 26, 27, 28), AC55=(12, 13, 14, 26, 27, 28))


def measure(tasks):
    from bench import run, sample
    from twin import again, connect
    t = connect(); R = json.load(open(F)) if F.exists() else []
    for task_group in ([q for q in tasks if q != "task1"], [q for q in tasks if q == "task1"]):          # the old search last and on NCH only: it costs the most lines
        for probe, P in PROBES.items():
            for k in SAMPLES[probe]:
                for task in task_group:
                    if task == "task1" and probe != "NCH": continue
                    if any((r["probe"], r["sample"], r["task"]) == (probe, k, task) for r in R): continue
                    t.free(); r = again(lambda: run(task, t, dict(P, **sample(k)), {}), t); q = t.settings()["params"]
                    R.append(dict(r, probe=probe, sample=k, task=task, k=q["k"], f0=q["f0"], Q=q["Q"])); json.dump(R, open(F, "w"), default=float)
                    print(">>", probe, k, task, {c: round(float(R[-1][c]), 3) for c in ("k", "Q", "A0", "ratio", "force", "true_err", "trace_retrace", "amp_rel", "lines_used", "search_force", "nm_per_volt") if R[-1].get(c) is not None}, flush=True)



NAME = dict(default="default", task1="old search", fixed="fixed setting", scaled="scaled rule, 75 %", scaled55="scaled rule, 55 %", task1_up="new search")


def report():
    from scipy.stats import wilcoxon
    R = {(r["probe"], r["sample"], r["task"]): r for r in json.load(open(F))}; val = lambda P, t, c: np.array([max(R[p, k, t]["force"], 0) if c == "force" else -R[p, k, t]["fmin"] if c == "pull" else R[p, k, t][c] for p, k in P], float)
    print("median [smallest, largest], pushing and pulling force in nN (largest of any pixel in 10 lines), height error in nm")
    for probe in PROBES:
        for t in NAME:
            P = [(probe, k) for k in SAMPLES[probe] if (probe, k, t) in R]
            if not P: continue
            f, w, e, g = val(P, t, "force"), val(P, t, "pull"), val(P, t, "true_err"), val(P, t, "trace_retrace"); v = val(P, t, "A0"); used = [R[p, k, t].get("lines_used") or 0 for p, k in P]; search = [R[p, k, t]["search_force"] for p, k in P if "search_force" in R[p, k, t]]
            print(f"{probe:6s}{NAME[t]:18s} n {len(P)} | pushing {np.median(f):6.2f} [{f.min():.2f}, {f.max():.2f}], under 5 nN {int((f < LIMIT).sum())}/{len(P)} | pulling {np.median(w):6.2f} [{w.min():.2f}, {w.max():.2f}], under 5 nN {int((w < LIMIT).sum())}/{len(P)} | height error {np.median(e):5.2f} [{e.min():.2f}, {e.max():.2f}] | trace-retrace {np.median(g):.2f} | {v.min():.3f}-{v.max():.3f} V | lines {np.median(used):.0f}" + (f" | largest force in the search {max(search):.1f}" if search else ""))
    for title, probes in (("stiff probes together", ("AC160", "NCH", "AC55")), ("AC160", ("AC160",)), ("NCH, never used before", ("NCH",)), ("AC55", ("AC55",)), ("standard probe", ("AC240",))):
        print(f"\nnew search against the others, same samples, {title}")
        for t in NAME:
            P = [(p, k) for p in probes for k in SAMPLES[p] if (p, k, t) in R and (p, k, "task1_up") in R]
            if t == "task1_up" or len(P) < 3: continue
            for c in ("force", "true_err", "trace_retrace"):
                x, y = val(P, "task1_up", c), val(P, t, c); d = x - y; print(f"  {NAME[t]:18s} {c:13s} n {len(P):2d}: median difference {np.median(d):+6.2f} ({100 * np.median(x / np.maximum(y, 1e-9) - 1):+4.0f} %), lower on {int((d < 0).sum())}, p {wilcoxon(x, y).pvalue if np.any(d) else 1:.4f}")
    stiff = ("AC160", "NCH", "AC55"); P = [(p, k) for p in stiff for k in SAMPLES[p]]; print("\nstiff probes, 20 scans: what the scaled rule changes besides the largest force (median)")
    for t in ("default", "fixed", "scaled55", "task1_up"): print(f"  {NAME[t]:18s} force of the middle pixel {np.median(val(P, t, 'f50')):5.2f} nN [{val(P, t, 'f50').min():.2f}, {val(P, t, 'f50').max():.2f}], AC160 alone {np.median(val(P[:8], t, 'f50')):5.2f} | pixels attractive by the phase {100 * np.median(val(P, t, 'attractive')):3.0f} % | trace-retrace {np.median(val(P, t, 'trace_retrace')):.2f} nm")
    for t in ("scaled", "scaled55"): x = val(P, t, "true_err") / val(P, "fixed", "true_err"); print(f"  {NAME[t]}, height error against the fixed setting, 20 scans: median {100 * np.median(x - 1):+.0f} %, lower on {int((x < 1).sum())}")
    print("the 8 samples as the unit (the same sample on two or three probes is averaged, as ratios)")
    for a, b in (("scaled55", "fixed"), ("scaled", "fixed"), ("scaled55", "default"), ("task1_up", "scaled55")):
        for c in ("true_err", "trace_retrace"):
            m = np.array([np.mean([np.log(R[p, k, a][c] / R[p, k, b][c]) for p in stiff if k in SAMPLES[p]]) for k in SAMPLES["AC160"]]); print(f"  {NAME[a]} against {NAME[b]}, {c}: median {100 * np.expm1(np.median(m)):+.0f} %, lower on {int((m < 0).sum())} of 8, p {wilcoxon(m).pvalue:.3f}")
    draw(R)


def draw(R):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = (("default", "s", "0.55"), ("fixed", "^", "#1e8449"), ("scaled55", "D", "#d35400"), ("task1_up", "o", "#1f5fa8")); label = dict(default="twin's default", fixed="one fixed setting", scaled55="fixed setting scaled by stiffness, setpoint 55 %", task1_up="new search")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4)); order = ("AC240", "AC160", "NCH", "AC55"); tick = ("AC240\n3.4 N/m\n(standard)", "AC160\n26 N/m", "NCH type\n42 N/m\n(never used before)", "AC55\n85 N/m")
    for ax, c in zip(axes, ("force", "pull", "true_err")):
        for j, (t, m, col) in enumerate(show):
            for i, p in enumerate(order):
                K = [k for k in SAMPLES[p] if all((p, k, q) in R for q in ("fixed", t))]; y = np.array([max(R[p, k, t][c], .05) if c == "force" else -R[p, k, t]["fmin"] if c == "pull" else R[p, k, t][c] / R[p, k, "fixed"][c] for k in K]); x = i + (j - 1.5) * .19 + np.linspace(-.05, .05, len(K))
                ax.scatter(x, y, marker=m, s=24, color=col, alpha=.75, lw=0, label=label[t] if i == 0 else None)
                if len(K): ax.plot([x.min() - .03, x.max() + .03], [np.median(y)] * 2, color=col, lw=2)
        ax.set_xticks(range(4)); ax.set_xticklabels(tick, fontsize=9); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    [(a.set_yscale("log"), a.axhline(LIMIT, color="#c0392b", lw=1.2), a.text(-.45, 5.4, "our limit, 5 nN", color="#c0392b", fontsize=9)) for a in axes[:2]]; axes[0].set_ylabel("largest pushing force (nN)"); axes[1].set_ylabel("largest pulling force (nN)"); axes[1].set_ylim(2, 110); axes[1].set_yticks([2, 5, 10, 100]); axes[1].set_yticklabels(["2", "5", "10", "100"]); axes[1].minorticks_off(); axes[0].set_yticks([.05, .1, 1, 10, 100]); axes[0].set_yticklabels(["no push", "0.1", "1", "10", "100"]); axes[0].minorticks_off()
    axes[2].axhline(1, color="#1e8449", lw=1); axes[2].set_ylabel("height error, share of the fixed setting's"); axes[2].set_ylim(.5, None); h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, frameon=False); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig("new_probe.png", dpi=130)


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]: measure(sys.argv[2:] or ["default", "fixed", "scaled", "scaled55", "task1_up", "task1"])
    else: report()
