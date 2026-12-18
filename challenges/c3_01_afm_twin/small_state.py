"""Task 2 by a small free amplitude and a small setpoint (after the repulsive state of Santos 2013; on the twin it is not steady, see gain_check.py), against the search of control.py.
python small_state.py run [ARM] (needs the twin, resumable) | python small_state.py (tables from results/small_state.json)
Samples 16-19 and 30-33 of bench.py were never used before. Arms: search AC240 (our first answer, standard probe; it steers on the measured force, which
the organisers' test does not give), phase AC240 (the same search by the phase alone), search AC160 (the same search with the stiffer
probe), small AC160 and small NCH (the frozen setting, no search). The setting was chosen on samples 0 and 1 with AC160."""
import json, sys
import numpy as np
from control import OUT, STIFF_FORCE, loop
F = OUT / "small_state.json"; SAMPLES = (16, 17, 18, 19, 30, 31, 32, 33); ARMS = (("small", "AC160"), ("small", "NCH"), ("search", "AC240"), ("phase", "AC240"), ("search", "AC160"))
NM, RATIO, RATE = 1.4, .45, .5                    # free amplitude with AC160 (nm), setpoint, lines per second


def small(p, k, lines=10, nm=NM, ratio=RATIO, rate=RATE): A0 = nm * 26. / k / p.nm_per_volt; return p(lines, A0=A0, ratio=ratio, gain=loop(A0), rate=rate)      # other probes: the same stiffness x amplitude


def measure(only=()):
    from bench import run, sample
    from control import LOW, Probe, repulsive_phase, zero
    from new_probe import PROBES
    from twin import again, connect, look
    t = connect(); R = json.load(open(F)) if F.exists() else []
    for arm, probe in ARMS:
        for k in SAMPLES:
            if only and arm not in only: continue
            if any((r["arm"], r["probe"], r["sample"]) == (arm, probe, k) for r in R): continue
            P = dict(PROBES[probe], **sample(k))
            def go():
                t.reset_parameters()
                if arm == "search": return run("task2", t, P, {})
                if arm == "phase":
                    z = zero(t, P, amps=(1., 1.25, 1.5, 2.), trig=.3); p = Probe(t, params=P, budget=500, log=sys.stdout, free=z["free_phase"], blind=True)
                    try:
                        d = repulsive_phase(p, z); n = p.n
                        if d is None: return None
                        p(10, **{q: d[q] for q in ("A0", "ratio", "gain", "rate")}); L = p.full[-10:]; q = [look(l, p.free) for l in L]; return dict(p.now, lines_used=n, force=max(r["force"] for r in q), fmin=min(r["fmin"] for r in q), **{c: float(np.mean([r[c] for r in q])) for c in ("f50", "attractive", "pushing", "trace_retrace", "true_err")})
                    finally: p.close()
                p = Probe(t, params=P, budget=60, log=sys.stdout, start=LOW)
                try: return dict(small(p, t.settings()["params"]["k"]), nm_per_volt=p.nm_per_volt)
                finally: p.close()
            t.free(); r = again(go, t); R.append(dict(r or {}, arm=arm, probe=probe, sample=k, found=r is not None)); json.dump(R, open(F, "w"), default=float)
            print(">>", arm, probe, k, {c: round(float(R[-1][c]), 3) for c in ("A0", "ratio", "force", "fmin", "f50", "attractive", "pushing", "trace_retrace", "true_err", "lines_used") if c in R[-1]}, flush=True)


def report():
    from scipy.stats import wilcoxon
    R = {(r["arm"], r["probe"], r["sample"]): r for r in json.load(open(F))}; med = lambda a: f"{np.median(a):.3g} [{min(a):.3g}, {max(a):.3g}]"; print("median [smallest, largest]; forces in nN, largest of any pixel in 10 lines")
    for arm, probe in ARMS:
        q = [R[arm, probe, k] for k in SAMPLES if R.get((arm, probe, k), {}).get("found")]
        if q: print(f"{arm:7s}{probe:6s} n {len(q)} | push {med([max(r['force'], 0) for r in q]):20s} | pull {med([-r['fmin'] for r in q]):20s} | middle pixel {med([r['f50'] for r in q]):20s} | repulsive by the phase {med([100 * (1 - r['attractive']) for r in q])} %, by the mean force {med([100 * r['pushing'] for r in q])} % | trace-retrace {med([r['trace_retrace'] for r in q])} nm | height error {med([r['true_err'] for r in q])} nm")
    for b in (("search", "AC240"), ("phase", "AC240")):
        K = [k for k in SAMPLES if R.get((*b, k), {}).get("found") and ("small", "AC160", k) in R]
        if len(K) < 3: continue
        for c in ("either", "true_err", "trace_retrace"):
            v = lambda r: max(r["force"], -r["fmin"]) if c == "either" else r[c]; x, y = (np.array([v(R[(*a, k)]) for k in K]) for a in (("small", "AC160"), b)); print(f"small AC160 against {' '.join(b)}, {'larger of push and pull' if c == 'either' else c}: median ratio {np.median(x / y):.2f}, lower on {int((x < y).sum())} of {len(K)}, p {wilcoxon(x, y).pvalue:.3f}")


if __name__ == "__main__": measure(sys.argv[2:]) if sys.argv[1:2] == ["run"] else report()
