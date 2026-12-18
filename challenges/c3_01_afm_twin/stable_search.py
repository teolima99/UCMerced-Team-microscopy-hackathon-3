"""Task 2: is there a repulsive state that is stable AND gentler than the standard settings?   python stable_search.py (tables from results/stable_search.json) | python stable_search.py run DIR (the test on six new samples; needs the twin, about 40 minutes)
Criteria, written before the search, from the allowed channels: spread of the amplitude at most 1.5 % (the steady task 1 images of the live test reach 1.43 %, without TipCheck), phase on the repulsive side on at
least 95 % of the pixels, no jump of the amplitude at the setpoint in the approach curve. Among the settings that pass on both practice samples: the lowest
largest push, taken as the geometric mean of the two; this detail and two more practice grids came after the first grid. The setting, the samples and the pass rule (5 of 6) were fixed before the test of step 3.
1. curves     approach curves on a flat surface without roughness, three probes
2. practice   images of 8 lines on samples 0 and 1 of bench.py
3. test       samples N0-N5 (generator 5200+i, surfaces and scan ranges of live_test.py), 20 lines over the whole range: standard settings, the program's task 2, the setting chosen in step 2"""
import json, pathlib, sys
import numpy as np
from control import OUT
F = OUT / "stable_search.json"; CHOSEN = dict(nm=70., ratio=.30, gain=10., rate=.5); LINES = 20
NAMES = dict(standard="standard settings", program="task 2 of the program", fixed="70 nm, 30 %, gain 10, 0.5 Hz")


def sample(i):
    from live_test import SURFACES
    r = np.random.default_rng(5200 + i); log = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); s = dict(profile=SURFACES[i], depth=float(r.uniform(4e-9, 25e-9)), pitch=float(r.uniform(150e-9, 400e-9)), roughness_rms=float(r.uniform(.2e-9, 1e-9))); low = log(1e8, 1e9)
    if s["profile"] == "stiff/soft": s.update(E_low=low, E_high=low * log(3, 30))
    else: s["E_sample"] = log(1e8, 3e10)
    if s["profile"] == "TipCheck": del s["depth"], s["pitch"]
    return s


def numbers(lines):
    from score import plane_rms
    g = lambda c, d: np.array([list(l.data[c].values())[d] for l in sorted(lines, key=lambda l: -l.line)]); push = np.concatenate([g("MaxForce", 0)[:, 1:], g("MaxForce", -1)[:, :-1]]) * 1e9; A = np.concatenate([g("Amplitude", 0), g("Amplitude", -1)])
    return dict(push=float(max(push.max(), 0)), push99=float(np.percentile(push, 99)), error=plane_rms(g("Height", 0) - g("Truth", 0)) * 1e9, spread=100 * float(A.std() / A.mean()), repulsive=100 * float(np.mean(np.concatenate([g("Phase", 0), g("Phase", -1)]) < 90)))


def run(folder):
    import auto
    from control import Probe, zero
    from live_test import SIZE
    from twin import again, connect
    t = connect(); folder.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        s, size = sample(i), SIZE[i] * 1e-6

        def ready(): t.free(); t.reset_parameters(); t.set(params=dict(s, probe="AC240")); t.set(scan=dict(scan_size=size, points=256, lines=LINES, aspect="1:1", scan_angle=0.))

        def image(b, free=90.):
            p = Probe(t, points=256, size=size, budget=LINES, start=(b["A0"], b["ratio"], b["gain"]), rate=b["rate"], free=free)
            try:
                L = [p.last]
                for _ in range(LINES - 1): p.run.next(scan=p.scan()); L.append(next(p.it))
                return dict(numbers(L), nm=b["A0"] * p.nm_per_volt, ratio=b["ratio"])
            finally: p.close()

        def standard():      # driven 5 % off resonance, where 90 degrees is not the border between the two states
            ready(); t.set(tune=dict(t_target=1., t_percent=-5., t_width=5000.)); t.tune(auto=True); return dict(numbers(list(t.image(hold=False, phase_offset=0., setpoint_ac=.8, gain=30., scan_rate=1.).lines())), repulsive=None)

        def fixed(): ready(); p = Probe(t, points=256, size=size, budget=LINES, start=(1., .3, 20.)); volt = p.nm_per_volt; p.close(); return image(dict(CHOSEN, A0=CHOSEN["nm"] / volt))

        def program():
            ready(); z = zero(t, {}, amps=(1., 1.25, 1.5, 2.), trig=.3); p = Probe(t, points=128, size=size, budget=260, start=auto.START, free=z["free_phase"], blind=True)
            try: b, n = auto.decide(2, p, t.settings()["params"]["k"], 5., z), p.n
            finally: p.close()
            return dict(image(b, z["free_phase"]), search=n) if b else dict(push=None)
        for arm, f in (("standard", standard), ("fixed", fixed), ("program", program)):
            q = folder / f"N{i}_{arm}.json"
            if not q.exists(): json.dump(dict(again(f, t), sample=f"N{i}", surface=s["profile"], arm=arm, sample_parameters=s, size_um=SIZE[i]), open(q, "w")); print(q.read_text(), flush=True)


def report():
    R = json.load(open(F)); print("1. approach curves, flat surface: how far the amplitude falls before the tip sticks, and where the phase is repulsive at a steady height")
    for c in R["curves"]: print(f"  {c['probe']} {c['surface']:4s} {c['free_nm']:3d} nm | steady down to {c['steady_down_to']:3d} % (curves end at 10 %) | " + (f"repulsive under {c['repulsive_steady_below']} %" if c["repulsive_steady_below"] else "attractive or stuck"))
    print("\n2. practice images"); P = {}
    for q in R["practice"]: ok = q["spread"] <= 1.5 and q["repulsive"] >= 95; P.setdefault((q["probe"], q["free_nm"], q["setpoint"], q["gain"], q["rate"]), {})[q["sample"]] = (ok, q["push"]); print(f"  sample {q['sample']} {q['probe']} {q['free_nm']:3.0f} nm {q['setpoint']:2d} % gain {q['gain']:2d} {q['rate']:.1f} Hz | spread {q['spread']:5.2f} % | repulsive {q['repulsive']:5.1f} % | push {q['push']:5.1f} nN | " + ("passes" if ok else "fails"))
    print("\n   pass on both samples, geometric mean of the push:"); [print(f"   {k[0]} {k[1]:.0f} nm {k[2]} % gain {k[3]} {k[4]} Hz: {(v[0][1] * v[1][1]) ** .5:.0f} nN") for k, v in sorted(P.items(), key=lambda a: np.prod([x[1] for x in a[1].values()])) if len(v) == 2 and v[0][0] and v[1][0]]
    print("\n3. test on six new samples"); med = lambda v: f"{np.median(v):.3g} [{min(v):.3g}, {max(v):.3g}]"
    for r in R["test"]: print(f"  {r['sample']} {r['surface']:11s}{r['size_um']:4.1f} um {NAMES[r['arm']]:32s} push {r['push']:6.1f} nN | spread {r['spread']:5.2f} % | repulsive " + ("    -" if r["repulsive"] is None else f"{r['repulsive']:5.1f}") + f" % | height error {r['error']:5.2f} nm" + (f" | {r['nm']:.0f} nm, {100 * r['ratio']:.0f} %" if "nm" in r else ""))
    for arm in NAMES:
        q = [r for r in R["test"] if r["arm"] == arm]; v = lambda c: [r[c] for r in q]; print(f"  {NAMES[arm]:32s} push {med(v('push'))} nN | spread {med(v('spread'))} % | error {med(v('error'))} nm" + ("" if arm == "standard" else f" | repulsive {med(v('repulsive'))} % | stable and repulsive on {sum(r['spread'] <= 1.5 and r['repulsive'] >= 95 for r in q)} of {len(q)}"))


if __name__ == "__main__": run(pathlib.Path(sys.argv[2])) if sys.argv[1:2] == ["run"] else report()
