"""Task 5, two checks asked by the theory (on resonance and at a fixed amplitude ratio the phase depends only on the energy lost per cycle: Cleveland 1998):
1. what is the phase we calibrated made of? The same curves at other approach speeds and with the other air-damping model of the twin;
2. a second estimator built on conservative forces: the critical free amplitude Ac at which a force curve first switches from the attractive to the repulsive state
   (idea of Santos et al., arXiv 1506.03584, who use a power law R ~ Ac^1.12 for an AC160 lever on mica. The factor printed there, 4.75, does not give their own
   numbers: 35 nm at Ac = 6 nm where the text says 3 nm. We do not use their law, only our own calibration on the twin). Calibrated on flat samples of two moduli, tested on other radii, samples and levers.
python tip_ac.py run (resumable) | python tip_ac.py report"""
import json, sys
import numpy as np
from twin import again, connect
from control import curve
from tip import OUT, odd

F = OUT / "tip_ac.json"


def setup(t, **params):
    t.reset_parameters(); t.set(params=params); t.set(tune=dict(t_target=1., t_percent=0., t_width=5000.)); q = t.tune(auto=True); return t.settings()["scan"]["drive_amp"], float(q["q"])


def critical(t, per, x=0., lo=.3, hi=2.5, steps=7):
    """Smallest free amplitude (V, and nm) whose approach curve turns repulsive before the amplitude has fallen to 0.35 of the free one; bisection in log."""
    c = curve(t, per * hi, x=x); nm = c["free_m"] / hi * 1e9
    if c["r_in"] == 0: return dict(Ac=np.nan, nm=np.nan, note="never repulsive up to %.1f V" % hi)
    if curve(t, per * lo, x=x)["r_in"] > 0: return dict(Ac=lo, nm=lo * nm, note="already repulsive at %.1f V" % lo)
    for _ in range(steps):
        m = (lo * hi) ** .5
        if curve(t, per * m, x=x)["r_in"] > 0: hi = m
        else: lo = m
    return dict(Ac=(lo * hi) ** .5, nm=(lo * hi) ** .5 * nm, note="")


def phases(t, per, **force):
    """Phase minus free phase at amplitude ratio 0.6 for 0.2, 0.4, 0.6 V, as in tip.py, with other force-curve settings."""
    out = []
    for A0 in (.2, .4, .6):
        t.set(scan=dict(drive_amp=per * A0)); r = t.force_curve(**dict(dict(force_dist=1e-7, velocity=4e-7, trig_ratio=.55, sample_rate=5000., lpf=2000.), **force)); r.wait(poll=.5); c = r.force_curve()
        e = c["Segment"] < .5; a, p = c["Amplitude"][e], c["Phase"][e]; a = a / np.median(a[:60]); k = abs(a - .6) < .03; out.append(float(np.median(p[k]) - np.median(p[:60])) if k.any() else np.nan)
    return out


def cases():
    yield "phase_check", None
    for R in (5, 7, 10, 14, 20, 28, 40, 60):
        for E in (1e9, 2e10): yield f"cal_{R}_{E:.0e}", dict(kind="cal", R=float(R), set=dict(profile="flat", E_sample=E, roughness_rms=1e-10))
    for k in range(12): kind, R, s = odd(k); yield f"test_{k}", dict(kind=kind, R=R, set=s)                      # the first 12 cases of tip.py: flat, rough, grating, cone
    for k in (24, 25, 28, 29, 30, 31, 32): kind, R, s = odd(k); yield f"lever_{k}", dict(kind=kind, R=R, set=s)    # cases of tip.py with another k, Q or tilt


def fit(D):
    c = [v for v in D.values() if isinstance(v, dict) and v.get("kind") == "cal" and v["Ac"]["nm"] == v["Ac"]["nm"]]; return np.polyfit(np.log([v["Ac"]["nm"] for v in c]), np.log([v["R"] for v in c]), 1), c


if __name__ == "__main__":
    D = json.load(open(F)) if F.exists() else {}
    if sys.argv[1] == "run":
        t = connect(); t.free()
        for name, c in cases():
            if name in D: continue
            if name == "phase_check":
                def one():
                    out = {}; per, _ = setup(t, profile="flat", E_sample=1e9, tip_radius=2.5e-8, roughness_rms=1e-10)
                    for tag, f in (("400 nm/s", {}), ("100 nm/s", dict(velocity=1e-7)), ("1600 nm/s", dict(velocity=1.6e-6)), ("400 nm/s again", {})): out[tag] = phases(t, per, **f)
                    per, _ = setup(t, profile="flat", E_sample=1e9, tip_radius=2.5e-8, roughness_rms=1e-10, damping_model="Sader (frequency-dependent)"); out["Sader air damping"] = phases(t, per); return out
                D[name] = again(one, t)
            else:
                def one():
                    per, q = setup(t, tip_radius=c["R"] * 1e-9, **c["set"]); return dict(c, Q=q, k_lever=t.settings()["params"]["k"], Ac=critical(t, per), **(dict(Ac2=critical(t, per, x=2e-7)) if c["kind"] in ("grating", "rough") else {}))
                D[name] = again(one, t)
            json.dump(D, open(F, "w"), default=float); print(name, json.dumps(D[name], default=float)[:260], flush=True)
    print("1. phase minus free phase (degrees) at ratio 0.6 for 0.2, 0.4, 0.6 V; conservative forces alone would give 53.1 at every amplitude:")
    for tag, v in D.get("phase_check", {}).items(): print(f"   {tag:20s}", np.round(v, 1).tolist())
    (b, a), cal = fit(D); res = [np.log(v["R"]) - (a + b * np.log(v["Ac"]["nm"])) for v in cal]
    print(f"2. critical amplitude, calibration on {len(cal)} flat samples: R = {np.exp(a):.3g} * Ac^{b:.2f} (R, Ac in nm), scatter {100 * np.std(res):.0f} %; exponent of Santos 2015 for a real AC160 on mica: 1.12")
    for v in sorted((v for v in D.values() if isinstance(v, dict) and v.get("kind") == "cal"), key=lambda v: (v["R"], v["set"]["E_sample"])): print(f"   R {v['R']:4.0f} nm, E {v['set']['E_sample'] / 1e9:5.1f} GPa: Ac {v['Ac']['nm']:6.1f} nm {v['Ac']['note']}")
    for name, v in D.items():
        if name[:4] in ("test", "leve"):
            g = float(np.exp(a + b * np.log(v["Ac"]["nm"]))); v["guess"] = g; print(f"   {name:9s} {v['kind']:8s} true {v['R']:5.1f} nm, Ac {v['Ac']['nm']:6.1f} nm -> {g:5.1f} nm, error {100 * (g / v['R'] - 1):+4.0f} %  k {v['k_lever']:.2f} Q {v['Q']:.0f}" + (f"  second place Ac {v['Ac2']['nm']:.1f} nm" if "Ac2" in v else "") + "  " + v["Ac"]["note"])
    for pre, nm in (("test", "calibration lever, new radii and samples"), ("leve", "other spring constant, Q or tilt")):
        e = np.array([abs(v["guess"] / v["R"] - 1) * 100 for n, v in D.items() if n[:4] == pre])
        if len(e): print(f"   {nm}: answers {int((e == e).sum())}/{len(e)}, median |error| {np.nanmedian(e):.0f} %, worst {np.nanmax(e):.0f} %")
