"""Why the amplitude swings with the stiffer probe AC160: is it the gain?   python gain_check.py (table and stability.png from the saved results) | python gain_check.py run (needs the twin, about 20 minutes)
Practice samples only: 0 and 1 of bench.py, and a flat surface without roughness, where a steady loop has nothing to follow. Settings of tasks 1 and 2 as auto.py chooses them; only the gain (and
on the flat surface the rate and the amplitude) is changed. Then one slow force curve per free amplitude on the flat surface.
spread: standard deviation of the amplitude in % of its mean, trace and retrace. The amplitude of a pixel is averaged over the time of the pixel: a slower scan can hide a fast swing."""
import json, sys
import numpy as np
from control import OUT
F, C = OUT / "gain_check.json", OUT / "stability.npz"; FLAT = dict(profile="flat", roughness_rms=0.); GAINS = (100., 70., 40., 20., 10.)
CURVES = (("AC240", 13.7, 54.4), ("AC160", 1.4, 40.), ("AC160", 1.79, 40.), ("AC160", 3., 40.), ("AC160", 6., 40.), ("AC160", 10., 40.))      # probe, free amplitude (nm), nm per volt


def plan():
    """sample, task, lines, [(gain, rate, share of the free amplitude, setpoint or None)]"""
    yield 0, 2, 8, [(g, .5, 1., None) for g in (*GAINS, 100.)]; yield 1, 2, 8, [(g, .5, 1., None) for g in GAINS]
    yield 0, 1, 8, [(g, 1., 1., None) for g in GAINS]; yield 1, 1, 8, [(g, 1., 1., None) for g in GAINS]
    yield "flat", 2, 4, [(g, .5, 1., None) for g in GAINS] + [(100., .25, 1., None), (40., .25, 1., None), (100., .5, 1.8, .75), (60., .5, 2.86, .75), (40., .5, 4.3, .75), (30., .5, 7., .75)]


def numbers(d):
    """d: channel -> lines x (trace, retrace) x points, in SI units."""
    cut = lambda a: np.concatenate([a[:, 0, 1:].ravel(), a[:, 1, :-1].ravel()]); e = (d["Height"] - d["Truth"]) * 1e9; a = d["Amplitude"] / d["Amplitude"].mean()
    return dict(spread=100 * float(a.std()), push=float(cut(d["MaxForce"]).max() * 1e9), error=float((e - e.mean(-1, keepdims=True)).std()), repulsive=float(np.mean(d["Phase"] < 90)), phase_low=float(d["Phase"].min()), phase_high=float(d["Phase"].max()))


def run():
    from auto import START, decide
    from bench import sample
    from control import Probe
    from twin import again, connect, way_in
    t = connect(); R = []; K = dict(np.load(C)) if C.exists() else {}
    for k, task, n, todo in plan():
        def go():
            t.free(); t.reset_parameters(); t.set(params=dict(sample(23), **FLAT, probe="AC160") if k == "flat" else dict(sample(k), probe="AC160")); p = Probe(t, points=256, budget=500, start=START); rows = []
            try:
                s = decide(task, p, t.settings()["params"]["k"], 5.)
                for g, rate, f, ratio in todo:
                    p.now.update(dict(s, gain=g, rate=rate, A0=s["A0"] * f, ratio=ratio or s["ratio"])); L = []
                    for _ in range(n + 1): p.run.next(scan=p.scan()); L.append(next(p.it))
                    d = {c: np.array([[list(l.data[c].values())[q] for q in (0, -1)] for l in L[1:]]) for c in ("Height", "Truth", "MaxForce", "Amplitude", "Phase")}      # the first line after a change holds the transient
                    rows.append(dict(sample=k, task=task, gain=g, rate=rate, free_nm=p.now["A0"] * p.nm_per_volt, ratio=p.now["ratio"], lines=n, **numbers(d))); print({c: round(v, 3) if isinstance(v, float) else v for c, v in rows[-1].items()}, flush=True)
            finally: p.close()
            return rows
        R += again(go, t); json.dump(R, open(F, "w"), indent=0)
    for probe, nm, volt in CURVES:
        t.reset_parameters(); t.set(params=dict(sample(23), **FLAT, probe=probe)); t.set(tune=dict(t_target=1., t_percent=0., t_width=5000.)); t.tune(auto=True); t.set(scan=dict(drive_amp=t.settings()["scan"]["drive_amp"] * nm / volt))
        r = t.force_curve(force_dist=4e-8, velocity=2e-8, trig_ratio=.15, sample_rate=2000., lpf=500.); r.wait(poll=.5); e, c = way_in(r); K[f"curve_{probe}_{nm}"] = np.array([c["Amplitude"] * 1e9, c["Phase"], c["ZSensor"] * 1e9, e], np.float32)
    np.savez_compressed(C, **K)


def report():
    R = json.load(open(F)); K = np.load(C)
    for r in R: print(f"sample {r['sample']!s:4s} task {r['task']} | free {r['free_nm']:5.2f} nm, setpoint {100 * r['ratio']:.0f} %, {r['rate']:.2f} Hz, gain {r['gain']:3.0f} | spread {r['spread']:5.2f} % | push {r['push']:5.2f} nN | height error {r['error']:5.2f} nm | repulsive {100 * r['repulsive']:5.1f} %, phase {r['phase_low']:.0f}-{r['phase_high']:.0f}")
    print("\nforce curves on the flat surface, way in: lowest amplitude reached without a jump, in % of the free one (a jump: more than 8 % of the free amplitude between two points 0.01 nm apart)")
    for n in K.files:
        if not n.startswith("curve"): continue
        a, p, z, e = K[n]; a = a[e > 0] / np.median(a[:60]); j = np.where(np.diff(a) < -.08)[0]; j = j[0] if len(j) else len(a) - 1; out = K[n][0][e == 0] / np.median(K[n][0][:60]); print(f"  {n[6:]:12s} nm: {100 * a[max(0, j - 10):j + 1].mean():3.0f} %, then {100 * a[-1]:.0f} %; amplitude stays under 10 % for {.01 * np.sum(out < .1):.1f} nm on the way out")
    draw(R, K)


def draw(R, K):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12}); fig, ax = plt.subplots(2, 3, figsize=(17, 9)); x = np.linspace(0, 1, 256); G, O = "#1f5fa8", "#c0392b"
    for a, n, title in ((ax[0, 0], "standard", "Task 1, standard probe: steady"), (ax[0, 1], "stiff", "Task 2, stiffer probe (AC160): fine stripes")):
        h = K[f"height_{n}"]; h = h - np.median(h, 1, keepdims=True); i = a.imshow(h[:, :128], extent=(0, .5, 32, 0), aspect="auto", cmap="gray", interpolation="nearest", vmin=-6, vmax=2.5); a.set_title(title); a.set_xlabel("um"); a.set_ylabel("scan line"); fig.colorbar(i, ax=a, label="height, nm")
    for n, c, l in (("stiff", O, "task 2, AC160"), ("standard", G, "task 1, standard probe")): v = K[f"amplitude_{n}"][16]; ax[0, 2].plot(x[:128], 100 * (v / v.mean() - 1)[:128], color=c, lw=1.2, label=l)
    ax[0, 2].set(title="Amplitude along line 16 of the two images", xlabel="um", ylabel="amplitude, % from its mean", ylim=(-30, 30)); ax[0, 2].legend(loc="lower right")
    for k, m, l in ((0, "o", "practice sample 0"), (1, "s", "practice sample 1"), ("flat", "^", "flat, no roughness")):
        q = sorted((r["gain"], r["spread"]) for r in R if r["sample"] == k and r["task"] == 2 and r["rate"] == .5 and r["ratio"] < .5); ax[1, 0].plot(*zip(*q), m + "-", ms=8, label=l)
    ax[1, 0].axhline(100 * K["amplitude_standard"].std() / K["amplitude_standard"].mean(), color=G, ls="--"); ax[1, 0].text(100, .6, "top left image", color=G, ha="right", va="bottom", fontsize=11); ax[1, 0].set(title="Task 2, AC160: no gain makes it steady", xlabel="integral gain", ylabel="spread of the amplitude, %", ylim=(0, None)); ax[1, 0].legend()
    for a, n, l, s in ((ax[1, 1], "curve_AC240_13.7", "standard probe, 13.7 nm:\nthe amplitude falls smoothly", 75), (ax[1, 2], "curve_AC160_1.4", "AC160, 1.4 nm: the tip sticks,\nnothing steady between 100 and 2 %", 45)):
        A, p, z, e = K[n]; e = e > 0; z = z - z[np.argmin(A)]; z = z if z[0] > 0 else -z; f = np.median(A[:60]); m = z < (16 if "240" in n else 4)
        a.plot(z[e & m], 100 * A[e & m] / f, color="0.2", lw=2, label="towards the surface"); a.plot(z[~e & m], 100 * A[~e & m] / f, color="#d35400", lw=1.5, ls="--", label="away from it"); a.axhline(s, color=O if s < 50 else G, lw=1.5); a.text(a.get_xlim()[1] * .98, s + 2, "setpoint", ha="right", color=O if s < 50 else G); a.set(title=l, xlabel="distance from the lowest point, nm", ylabel="amplitude, % of the free one"); a.legend(loc="center right" if s > 50 else "center left", bbox_to_anchor=(1, .3) if s > 50 else (.08, .72))
    fig.tight_layout(); fig.savefig("stability.png", dpi=80)


if __name__ == "__main__": run() if sys.argv[1:2] == ["run"] else report()
