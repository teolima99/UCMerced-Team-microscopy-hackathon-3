"""The five tasks run live by auto.py on samples never used before, next to the twin's standard settings.
python live_test.py (tables from results/live_test.json, no account needed) | python live_test.py run DIR (needs the twin, about 2.5 hours, resumable: a finished run is not repeated) | python live_test.py collect DIR
Samples R0-R5 (tasks 1-4): the twin's surfaces, random step, pitch, moduli and roughness, scan ranges 0.5 to 3 um, 32 lines of 256 points. T0-T9 (task 5): random tip radius.
The samples and the pass criteria were written down before the first run. One scan each, all reported. Standard settings: the twin's auto tune (1 V at -5 %), setpoint 0.8 V, gain 30, 1 Hz."""
import json, pathlib, subprocess, sys
import numpy as np
from control import OUT

F = OUT / "live_test.json"; SIZE = (1., 2., .5, 3., 1., 1.); SURFACES = ("stiff/soft", "lamellar", "sinusoidal", "blazed", "stiff/soft", "TipCheck")
ARMS = (("AC240", "default"), ("AC240", "default_res"), ("AC240", 1), ("AC240", 2), ("AC240", 3), ("AC240", 4), ("AC160", "default"), ("AC160", 2))
NAME = {"default": "standard settings", "default_res": "the same at resonance", "1": "task 1", "2": "task 2", "3": "task 3", "4": "task 4"}


def sample(i, seed):
    """seed 5000: R0-R5; seed 5100: T0-T9, with a random tip radius, the last two with a low quality factor."""
    r = np.random.default_rng(seed + i); log = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); s = dict(profile=SURFACES[i % 6] if seed == 5000 else SURFACES[i % 4], depth=float(r.uniform(4e-9, 25e-9)), pitch=float(r.uniform(150e-9, 400e-9)), roughness_rms=float(r.uniform(.2e-9, 1e-9))); low = log(1e8, 1e9)
    if s["profile"] == "stiff/soft": s.update(E_low=low, E_high=low * log(3, 30))
    else: s["E_sample"] = log(1e8, 3e10)
    if s["profile"] == "TipCheck": del s["depth"], s["pitch"]
    if seed == 5100: s["tip_radius"] = log(6e-9, 50e-9); s.update({8: dict(Q=60.), 9: dict(Q=85.)}.get(i, {}))
    return s


def standard(t, at_resonance, f):
    """One image with the standard settings, and its score."""
    from score import plane_rms
    t.set(tune=dict(t_target=1., t_percent=-5., t_width=5000.)); q = t.tune(auto=True); d = t.settings()["scan"]; drive, freq = d["drive_amp"], d["drive_freq"]
    if at_resonance: drive /= (1 + (2 * q["q"] * (freq / q["f0"] - 1)) ** 2) ** .5; freq = q["f0"]
    L = sorted(t.image(hold=False, drive_freq=freq, drive_amp=drive, phase_offset=0., setpoint_ac=.8, gain=30., scan_rate=1.).lines(), key=lambda l: -l.line); g = lambda c, d: np.array([list(l.data[c].values())[d] for l in L])
    cut = lambda c: np.concatenate([g(c, 0)[:, 1:], g(c, -1)[:, :-1]]) * 1e9; ph = np.concatenate([g("Phase", 0), g("Phase", -1)]); A = g("Amplitude", 0)
    json.dump(dict(score=dict(largest_push_nN=cut("MaxForce").max(), largest_pull_nN=-cut("MinForce").min(), height_error_nm=plane_rms(g("Height", 0) - g("Truth", 0)) * 1e9), share_above_90=float(np.mean(ph > 90)), amp_spread=100 * float(A.std() / A.mean())), open(f, "w"), default=float)


def run(folder):
    from twin import again, connect
    t = connect(); jobs = [("R", i, p, a) for i in range(6) for p, a in ARMS] + [("T", i, "AC240", 5) for i in range(10)]
    for kind, i, probe, arm in jobs:
        d = folder / f"{kind}{i}_{probe}_{arm}"; f = d / "settings.json"; s = sample(i, 5000 if kind == "R" else 5100)
        if f.exists(): continue
        def ready(): t.free(); t.reset_parameters(); t.set(params=dict(probe=probe)); t.set(params=s); t.set(scan=dict(scan_size=(SIZE[i] if kind == "R" else 1.) * 1e-6, points=256, lines=32, aspect="1:1", scan_angle=0.))
        d.mkdir(exist_ok=True, parents=True); (d / "sample.json").write_text(json.dumps(s)); again(ready, t)
        if isinstance(arm, str): again(lambda: (ready(), standard(t, arm == "default_res", f)), t)
        else: subprocess.run([sys.executable, "auto.py", "--task", str(arm), "--out", str(d)], check=True)
        print(d.name, "done", flush=True)


def collect(folder):
    R = dict(images=[], tips=[])
    for d in sorted(folder.iterdir()):
        if not (d / "settings.json").exists(): print("no result:", d.name); continue
        n, p, a = d.name.split("_", 2); s = json.load(open(d / "sample.json")); r = json.load(open(d / "settings.json")); nm = lambda v: v and v * 1e9
        if n[0] == "T": R["tips"].append(dict(sample=n, surface=s["profile"], true=s["tip_radius"] * 1e9, Q=r["Q"], curves=nm(r["radius_m"]), low=nm(r["low_m"]), high=nm(r["high_m"]), image=nm(r["from_image_m"]), note=r["note"], sample_parameters=s)); continue
        row = dict(sample=n, surface=s["profile"], size_um=SIZE[int(n[1:])], arm=NAME[a] + (" (AC160)" if p == "AC160" else ""), push=max(r["score"]["largest_push_nN"], 0), pull=r["score"]["largest_pull_nN"], error=r["score"]["height_error_nm"], sample_parameters=s)
        if a.startswith("default"): row.update(attractive=r["share_above_90"] if a == "default_res" else None, spread=r["amp_spread"], rate=1., search=0)
        else: A = np.load(d / "image.npz")["Amplitude"]; row.update(attractive=r["share_attractive_by_phase"], spread=100 * float(A.std() / A.mean()), rate=r["settings"]["scan_rate"], search=r["search_lines"], gain=r["settings"]["gain"], free_amplitude_nm=r["free_amplitude_m"] * 1e9, reductions=len(r["reductions"]))
        R["images"].append(row)
    json.dump(R, open(F, "w"), indent=0)


def report():
    R = json.load(open(F)); A, T = R["images"], R["tips"]; med = lambda v: f"{np.median(v):.3g} [{min(v):.3g}, {max(v):.3g}]"
    share = lambda v: "-" if None in v else f"{100 * min(v):.1f} %" if len(v) == 1 else f"{100 * min(v):.1f}-{100 * max(v):.1f} %"      # standard settings: driven off resonance, where 90 degrees is not the border
    for arm in dict.fromkeys(r["arm"] for r in A):
        c = lambda k: [r[k] for r in A if r["arm"] == arm]
        print(f"{arm:25s} n {len(c('push'))} | push {med(c('push')):20s} nN, under 5 on {sum(x < 5 for x in c('push'))} | pull {med(c('pull')):18s} | height error {med(c('error')):18s} nm | attractive {share(c('attractive')):13s} | amplitude spread {med(c('spread')):20s} % | rate {med(c('rate'))} Hz | search lines {np.median(c('search')):.0f}")
    print()
    for r in A: print(f"  {r['sample']} {r['surface']:11s}{r['size_um']:4.1f} um {r['arm']:25s} push {r['push']:7.2f} nN | error {r['error']:6.2f} nm | attractive {share([r['attractive']]):>7s} | spread {r['spread']:5.2f} % | {r['rate']:.1f} Hz")
    print()
    for r in T: print(f"  {r['sample']} {r['surface']:11s} Q {r['Q']:3.0f} | tip {r['true']:4.1f} nm, answer {r['curves']:5.1f} ({100 * (r['curves'] / r['true'] - 1):+.0f} %) | from the image " + (f"{r['image']:.1f}" if r["image"] else "no answer") + (" | " + r["note"].strip() if r["note"] else ""))
    q = [r for r in T if abs(r["Q"] - 120) < 12]; e = lambda v: 100 * np.abs(np.array(v) / np.array([r["true"] for r in q]) - 1)
    for name, v in (("force curves", [r["curves"] for r in q]), ("one image", [r["image"] for r in q]), ("always 25 nm", [25.] * len(q))): print(f"task 5, Q 120, {name}: median error {np.median(e(v)):.1f} %, worst {e(v).max():.0f} %")


if __name__ == "__main__": dict(run=run, collect=collect)[sys.argv[1]](pathlib.Path(sys.argv[2])) if sys.argv[1:] else report()
