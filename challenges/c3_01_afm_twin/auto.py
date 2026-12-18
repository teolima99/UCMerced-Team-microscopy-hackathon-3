"""One command per task, on the sample, the probe and the scan range now set on the twin; none is changed.
The account's key comes only from the variable AFM_TWIN_KEY; another user changes only this.
python auto.py [--task 1] [--limit 5] [--lines N] [--points N] [--size 1e-6] [--random K] [--probe AC160] [--out auto_out]
  --task 1  best image under the force limit (the scaled rule, no search)     2  repulsive state at the lowest force        3  fastest attractive scan
         4  integral gain tuned by itself, at the amplitude of task 1         5  tip radius from our own force curves, checked with a short image
What decides: the channels Height, Amplitude and Phase of scan lines and force curves, the tune, and the stiffness of the probe. Only the channels allowed by the organisers (these, Deflection and
Z sensor) pass to the program; if the twin sends the true surface and the forces, they are used once, after the last line, to print the score (test_blind.py enforces this for all tasks).
  --limit F  largest push in nN (default 5). The force is not measured, so F cannot stop the scan: it sets the free amplitude beforehand, from the largest push of our training
             scans (3.0 nN at 13.7 nm with the standard probe, 3.7 nN at the rule's amplitude with stiffer ones), in proportion below that. Tested at 5 nN only. Tasks 2 and 3
             have no limit in the challenge and ignore it: a fast attractive scan with a stiffer probe can push harder (9.7 nN in our trial with AC160).
During an attractive image (standard probe, tasks 1, 3, 4) a line with pixels on the repulsive side of the phase is the only warning of a hard push: the free amplitude is then
lowered by 10 %, at most 3 times; after that the scan goes on and the summary says so.
The search, if any, uses lines of its own; then a new image is scanned over the whole range, with the lines, points and size of the twin's settings unless given here.
Only --random K (sample K of bench.py) and --probe change the sample or the probe.
Writes OUT/settings.json (SI units), OUT/image.npz and OUT/image.png, and prints a summary."""
import argparse, json, pathlib
import numpy as np
from control import STIFF_FORCE, Probe, attractive, loop, repulsive_phase, tune_gain, zero
from score import plane_rms
from twin import MODEL_ONLY, again, connect, look

START = (.05, .55, 100.)                          # first line: free amplitude (V), setpoint, gain; gentle with every probe tried; it gives the nm per volt
SMALL = .0101                                     # V, just above the twin's smallest setpoint
SEEN = dict(standard=3., stiff=3.75)              # nN, largest push of the rule in the training scans
standard = lambda k: STIFF_FORCE / k > 10         # free amplitude of the rule above 10 nm


def choose(k, nm_per_volt, limit=5.):
    """The scaled rule. k: calibrated stiffness in N/m. Setpoint 75 % for the standard probe, 55 % for the stiffer ones (free amplitude under 10 nm: between the cases we tested)."""
    s = standard(k); r = .75 if s else .55; A0 = max(STIFF_FORCE / k / nm_per_volt * min(1., limit / SEEN["standard" if s else "stiff"]), SMALL / r); return dict(A0=A0, ratio=r, gain=loop(A0), rate=1.)


def decide(task, p, k, limit, z=None, log=print):
    """Settings for one task, or None with the reason printed."""
    rule = choose(k, p.nm_per_volt, limit)
    if task == 1: return rule
    if task == 2 and z is None: from small_state import NM, RATE, RATIO; return dict(A0=max(NM * 26. / k / p.nm_per_volt, SMALL / RATIO), ratio=RATIO, gain=loop(NM * 26. / k / p.nm_per_volt), rate=RATE)
    if task == 2: d = repulsive_phase(p, z); return log("no repulsive state was found") if d is None else {q: d[q] for q in rule}
    if task == 3:
        d = attractive(p)
        if d is None: log("no faster attractive setting was found: the image is taken with the settings of task 1, at 1 Hz"); return rule
        return {q: d[q] for q in rule}
    g = tune_gain(p, **{q: rule[q] for q in ("A0", "ratio", "rate")}); log(f"gain tuned to {g:.0f} (default 30; smallest amplitude error seen {min(r['amp_rel'] for r in p.rows):.2f} % of the setpoint)"); return dict(rule, gain=g)


def scan(p, lines, watch):
    """The whole image, line by line, on a fresh run that has already scanned its first line. Returns its lines and the reductions of the amplitude."""
    kept, cuts, fresh = [p.last], [], False
    while True:
        d = look(kept[-1], p.free)
        if watch and not fresh and d["attractive"] < 1 and len(cuts) < 3: p.now.update(A0=.9 * p.now["A0"], gain=min(100., p.now["gain"] / .9)); cuts.append(dict(line=len(kept), repulsive_share=1 - d["attractive"], A0=p.now["A0"])); fresh = True
        else: fresh = False                              # the first line after a change still holds the transient: it is kept, but decides nothing
        if len(kept) >= lines: return kept, cuts
        p.run.next(scan=p.scan()); kept.append(next(p.it)); p.n += 1


def tip_radius(t, out):
    """Main answer: 15 force curves at 5 places. With the standard probe also a short image (tip_image.py): a cross check, and the answer when the curves give none."""
    import tip
    from tip_image import radius
    M = tip.Radius(json.load(open(tip.CAL / "tip_calibration.json"))); C = np.array(json.load(open(tip.CAL / "tip_lever.json"))); spots = np.random.default_rng(7).uniform(-4e-7, 4e-7, (5, 2)); c = tip.Curves(t); k = t.settings()["params"]["k"]
    P = c.signature([(float(x), float(y)) for x, y in spots]); g, lo, hi, why = tip.estimate(M, C, P, k, c.q, c.f0); note, image = "", None
    if why and 50 <= c.q < 100: g, lo, hi, again = tip.estimate(M, C, P, k, 100., c.f0); g, lo, hi, why = (*M(P - np.array([np.log(k / tip.K0), np.log(c.q / tip.Q0)]) @ C)[:1], np.nan, np.nan, None) if not again else (g, lo, hi, again); note = " ROUGH: below a quality factor of 100 our test errors reached 53 %."
    if abs(k / tip.K0 - 1) < .1 and abs(c.q / tip.Q0 - 1) < .1:
        p = Probe(t, points=256, budget=12, start=(.25, .75, 30.), blind=True)
        try: image = radius(p(6)["ph_med"])
        finally: p.close()
        if why: g, lo, hi, why, note = image, np.nan, np.nan, None, " From the image only: the curves gave no answer. Test errors up to 23 %."
        elif abs(image / g - 1) > .35: note = " WARNING: curves and image disagree."
    m = lambda v: None if why or np.isnan(v) else v * 1e-9; json.dump(dict(radius_m=m(g), low_m=m(lo), high_m=m(hi), from_image_m=image and image * 1e-9, refused=why, note=note, stiffness=k, Q=c.q, f0=c.f0, curves=c.n), open(out / "settings.json", "w"), indent=1, default=float)
    print(f"no answer: {why}" if why else f"tip radius {g:.1f} nm" + (f", 95 % interval {lo:.1f} to {hi:.1f} nm, from {c.n} force curves (the interval is too narrow for a tilted lever or another cone angle)" if lo == lo else "") + (f"; from one image {image:.1f} nm" if image else "") + "." + note + " Calibrated on this twin only.")


def main(argv=None, t=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("--task", type=int, default=1, choices=range(1, 6)); a.add_argument("--limit", type=float, default=5.); a.add_argument("--lines", type=int); a.add_argument("--points", type=int)
    a.add_argument("--size", type=float); a.add_argument("--random", type=int); a.add_argument("--probe"); a.add_argument("--out", default="auto_out"); a = a.parse_args(argv); out = pathlib.Path(a.out); out.mkdir(exist_ok=True, parents=True); t = t or connect(); t.free(); new = {}
    if a.random is not None: from bench import sample; t.reset_parameters(); new = sample(a.random)
    if a.probe: new["probe"] = a.probe
    if new: t.set(params=new)
    now = t.settings(); k, asked = now["params"]["k"], now["scan"]; a.size, a.points, a.lines = a.size or asked["scan_size"], int(a.points or asked["points"]), int(a.lines or asked["lines"]); a.height = a.size / float(asked.get("aspect", "1:1").split(":")[0])

    def search():
        z = zero(t, {}, amps=(1., 1.25, 1.5, 2.), trig=.3) if a.task == 2 and standard(k) else None      # standard probe: force curves first, then a search; stiffer probes: the small-amplitude state
        p = Probe(t, points=min(128, a.points), size=a.size, budget=260, start=START, free=z["free_phase"] if z else 90., blind=True)
        try: best = decide(a.task, p, k, a.limit, z); return best, p.n, p.free
        finally: p.close()

    def image():
        p = Probe(t, points=a.points, size=a.size, budget=a.lines, start=(best["A0"], best["ratio"], best["gain"]), rate=best["rate"], free=free, blind=True)
        try: return p, *scan(p, a.lines, a.task != 2 and standard(k))
        finally: p.close()
    try:
        if a.task == 5: return again(lambda: tip_radius(t, out), t)
        best, searched, free = again(search, t)
        if best: p, kept, cuts = again(image, t)
    finally: t.set(scan={c: asked[c] for c in ("scan_size", "points", "lines")})
    if best: return report(a, p, kept, cuts, k, searched, out)


def report(a, p, kept, cuts, k, searched, out):
    full = sorted(p.full[:len(kept)], key=lambda l: -l.line); pick = lambda c, d=0: np.array([list(l.data[c].values())[d] for l in full]); q = [look(l) for l in kept]; m = lambda c: float(np.mean([r[c] for r in q])); s = p.now; ch = {c: pick(c) for c in ("Height", "Amplitude", "Phase")}
    done = dict(task=a.task, free_amplitude_m=s["A0"] * p.nm_per_volt * 1e-9, settings={c: float(v) for c, v in p.scan().items()}, stiffness=k, size_m=a.size, height_m=a.height, points=a.points, lines=len(kept), reductions=cuts, search_lines=searched, share_attractive_by_phase=m("attractive"), trace_retrace_nm=m("trace_retrace"))
    print(f"probe {k:.3g} N/m -> free amplitude {s['A0'] * p.nm_per_volt:.2f} nm ({s['A0']:.3f} V), setpoint {100 * s['ratio']:.0f} %, gain {s['gain']:.0f}, {s['rate']:.1f} Hz; {searched} lines of search\n{len(kept)} lines, {len(cuts)} reductions; attractive by the phase {100 * m('attractive'):.1f} % of the pixels; trace against retrace {m('trace_retrace'):.2f} nm -> {out}/")
    if len(cuts) == 3: print("WARNING: the amplitude was lowered 3 times, the most allowed; some pixels may still be repulsive")
    if all(c in full[0].data for c in MODEL_ONLY):      # the score, after everything is decided; the first point of each line is left out, as the organisers do
        F = np.concatenate([pick("MaxForce")[:, 1:], pick("MaxForce", -1)[:, :-1]]) * 1e9; G = np.concatenate([pick("MinForce")[:, 1:], pick("MinForce", -1)[:, :-1]]) * 1e9; ch["MaxForce"] = pick("MaxForce")
        done["score"] = dict(largest_push_nN=F.max(), largest_pull_nN=-G.min(), height_error_nm=plane_rms(pick("Height") - pick("Truth")) * 1e9); print("score, known only in a simulation: " + ", ".join(f"{n.replace('_', ' ').replace(' nN', '').replace(' nm', '')} {v:.2f} {n[-2:]}" for n, v in done["score"].items()))
    json.dump(done, open(out / "settings.json", "w"), indent=1, default=float); np.savez_compressed(out / "image.npz", size=a.size, height=a.height, **ch)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = ch["Height"] * 1e9; x = np.linspace(0, 1, h.shape[1]); h = h - np.array([np.polyval(np.polyfit(x, r, 1), x) for r in h]); show = [(h, "height, levelled (nm)"), (ch["Phase"], "phase (degrees)")] + ([(ch["MaxForce"] * 1e9, "largest push (nN), score only")] if "MaxForce" in ch else [])      # line by line levelling, for the picture only
    fig, ax = plt.subplots(1, len(show), figsize=(4.7 * len(show), 4.2))
    for b, (im, name) in zip(ax, show): i = b.imshow(im, extent=(0, a.size * 1e6, 0, a.height * 1e6), cmap="viridis"); fig.colorbar(i, ax=b, label=name); b.set_xlabel("um"); b.set_ylabel("um")
    fig.tight_layout(); fig.savefig(out / "image.png", dpi=110); plt.close(fig); return done


if __name__ == "__main__": main()
