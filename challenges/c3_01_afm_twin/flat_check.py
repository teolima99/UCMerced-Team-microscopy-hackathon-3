"""What sets the largest force at small amplitude? Flat samples, one property changed at a time; then the scaled rule itself, next to the theory of a tapping contact.
Last table: the pull of the standard probe at the fixed setting, with the prediction for a conservative van der Waals attraction written before the run.
python flat_check.py (tables from results/flat_*.json) | python flat_check.py run [rule | pull | push] (needs the twin)"""
import json, sys
import numpy as np
from control import OUT, STIFF_FORCE
NM = dict(AC160=39.6, AC55=13.1, AC240=54.8)      # nm of free amplitude for 1 V
NCH = dict(k=42., f0=330e3, Q=400., tip_radius=7e-9, lever_length=125e-6, tip_height=12.5e-6)
CASES = [("base", {}, .05, .75), ("sample 1 GPa", dict(E_sample=1e9), .05, .75), ("sample 0.1 GPa", dict(E_sample=1e8), .05, .75), ("Q 100", dict(Q=100.), .05, .75), ("Q 1500", dict(Q=1500.), .05, .75), ("tip 2 nm", dict(tip_radius=2e-9), .05, .75),
         ("tip 25 nm", dict(tip_radius=25e-9), .05, .75), ("no tilt", dict(tilt=0.), .05, .75), ("no noise", dict(noise=0.), .05, .75), ("stiffness 6.5 N/m", dict(k=6.5), .05, .75), ("smaller amplitude", {}, .02, .75), ("setpoint 40 %", {}, .05, .4), ("tip out of reach", {}, .05, 1.2),
         ("hard tapping, 70 GPa", dict(probe="AC240"), 1.8, .3), ("hard tapping, 0.1 GPa", dict(probe="AC240", E_sample=1e8), 1.8, .3)]
VARY = (("70 GPa", {}), ("0.1 GPa", dict(E_sample=1e8)), ("70 GPa, Q 100", dict(Q=100.)), ("70 GPa, Q 1500", dict(Q=1500.)))
volt = lambda probe, k, share=1.: share * STIFF_FORCE / k / NM[probe]
RULE = [(f"{name}, {v}", dict(add, **more), volt(add.get("probe", "AC160"), k), .55) for name, k, add in (("AC160", 26., {}), ("NCH type", 42., NCH), ("AC55", 85., dict(probe="AC55"))) for v, more in VARY]
RULE += [("AC160, twice the rule", {}, volt("AC160", 26., 2), .55), ("AC55, twice the rule", dict(probe="AC55"), volt("AC55", 85., 2), .55), ("AC55, 4 times the rule", dict(probe="AC55"), volt("AC55", 85., 4), .55), ("AC160, fixed setting", {}, .25, .75), ("AC160, fixed setting, 0.1 GPa", dict(E_sample=1e8), .25, .75)]

STD = dict(probe="AC240")
PULL = [("standard, Q 120", STD, .25, .75), ("standard, Q 60", dict(STD, Q=60.), .25, .75), ("standard, Q 300", dict(STD, Q=300.), .25, .75), ("standard, half amplitude", STD, .125, .75), ("standard, half stiffness", dict(STD, k=1.715), .25, .75), ("standard, tip 8 nm", dict(STD, tip_radius=8e-9), .25, .75),
        ("standard, setpoint 90 %", STD, .25, .9), ("standard, 0.1 GPa", dict(STD, E_sample=1e8), .25, .75)]

PUSH = [(f"hard tapping, Q {Q:.0f}", dict(STD, Q=Q), 1.8, .3) for Q in (120., 60., 300.)] + [("hard tapping, 5 GPa", dict(STD, E_sample=5e9), 1.8, .3), ("hard tapping, 0.1 GPa", dict(STD, E_sample=1e8), 1.8, .3), ("hard tapping, tip 8 nm", dict(STD, tip_radius=8e-9), 1.8, .3), ("hard tapping, half stiffness", dict(STD, k=1.715), 1.8, .3)]


def measure(cases, f):
    from control import Probe, loop
    from twin import again, both, connect
    t = connect(); out = []
    for name, add, A0, ratio in cases:
        def go():
            t.free(); t.reset_parameters(); p = Probe(t, params=dict(dict(probe="AC160", profile="flat", E_sample=7e10, roughness_rms=0.), **add), points=64); p(2, A0=A0, ratio=ratio, gain=loop(A0)); s = t.settings()["params"]; p.close()
            m, hi, lo = (float(np.median(both(p.last, c)) * 1e9) for c in ("NormMean", "MaxForce", "MinForce")); return dict(name=name, A0=A0, ratio=ratio, fmax=hi, fmin=lo, mean=m, **{c: s[c] for c in ("probe", "k", "Q", "tip_radius", "E_sample")})
        out.append(again(go, t)); print(out[-1], flush=True); json.dump(out, open(f, "w"))


def hertz(r, d):  # force in nN of an elastic contact pressed in by d nm; rigid tip, Poisson 0.3, no adhesion
    return 4 / 3 * r["E_sample"] / .91 * r["tip_radius"] ** .5 * (d * 1e-9) ** 1.5 * 1e9


def hu_raman(r, A):  # peak repulsive force in nN on resonance, Hu and Raman, Appl. Phys. Lett. 91, 123106 (2007); rigid tip, no adhesion, no water
    return 1.995 * (r["E_sample"] / .91 * r["tip_radius"] ** .5) ** .25 * (r["k"] / r["Q"]) ** .75 * (A * 1e-9) ** 1.125 * (r["ratio"] - r["ratio"] ** 3) ** .375 * 1e9


def table(f):
    for r in json.load(open(f)):
        A = r["A0"] * NM[r["probe"]]; kA = r["k"] * A; print(f"{r['name']:30s}{r['k']:5.1f} N/m, Q {r['Q']:5.0f}, {A:5.2f} nm, setpoint {100 * r['ratio']:3.0f} %: force {r['fmin']:6.2f} to {r['fmax']:6.2f} nN, mean {r['mean']:6.3f} | half swing / (k A0) {(r['fmax'] - r['fmin']) / 2 / kA:.3f}"
              + (f" | theory of the peak {hu_raman(r, A):6.2f} nN | elastic contact as deep as the whole stroke {hertz(r, 2 * A * r['ratio']):8.2f} nN" if r["ratio"] < 1 else ""))


def pull_table():
    """Virial balance on resonance: A F_vdW(d) averaged over the cycle = k A A0 sqrt(1 - ratio^2) / 2Q with F = H R / 6 d^2 and d much smaller than A, so peak pull ~ (k/Q)^(4/3) A0^2 (H R)^(-1/3) (ratio (1 - ratio^2))^(2/3)."""
    R = json.load(open(OUT / "flat_pull.json")); g = lambda r: (r["k"] / r["Q"]) ** (4 / 3) * r["A0"] ** 2 * r["tip_radius"] ** (-1 / 3) * (r["ratio"] * (1 - r["ratio"] ** 2)) ** (2 / 3)
    for r in R: print(f"{r['name']:24s} pull {-r['fmin']:.2f} nN, relative to the first {r['fmin'] / R[0]['fmin']:.2f}, expected {g(r) / g(R[0]):.2f} | mean force {-1e3 * r['mean']:4.0f} pN, relative {r['mean'] / R[0]['mean']:.2f}, expected from the balance about {(r['k'] / r['Q'] * r['A0'] * (1 - r['ratio'] ** 2) ** .5) / (R[0]['k'] / R[0]['Q'] * R[0]['A0'] * (1 - R[0]['ratio'] ** 2) ** .5):.2f} | push {max(r['fmax'], 0):.2f} nN")
    if (OUT / "flat_push.json").exists():
        R = json.load(open(OUT / "flat_push.json")); print("\nthe push of the standard probe in hard tapping (99 nm, setpoint 30 %), against Hu and Raman")
        for r in R: print(f"{r['name']:30s} push {r['fmax']:6.1f} nN, relative to the first {r['fmax'] / R[0]['fmax']:.2f}, expected {hu_raman(r, 1) / hu_raman(R[0], 1):.2f} | formula {hu_raman(r, r['A0'] * NM['AC240']):6.1f} nN | pull {-r['fmin']:.1f} nN")
    print("\npull, same scan with: " + "; ".join(f"{r['name']} {-r['MinForce']:.2f} nN" for r in json.load(open(OUT / "flat_pull_more.json"))))


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]: measure(CASES, OUT / "flat_check.json")
    elif sys.argv[1:] == ["run", "rule"]: measure(RULE, OUT / "flat_rule.json")
    elif sys.argv[1:] == ["run", "pull"]: measure(PULL, OUT / "flat_pull.json")
    elif sys.argv[1:] == ["run", "push"]: measure(PUSH, OUT / "flat_push.json")
    else: print("one property at a time"); table(OUT / "flat_check.json"); print("\nthe scaled rule on flat samples"); table(OUT / "flat_rule.json"); print("\nthe pull of the standard probe, flat sample"); pull_table()
