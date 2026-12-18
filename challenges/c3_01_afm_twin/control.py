"""Controllers that set the twin line by line. In the organisers' test a controller does not get the model-only channels (true surface, tip-sample forces).
Steered by height, amplitude and phase alone, so usable there: scaled, attractive, tune_gain, repulsive_phase.
Steered by the measured force as well, so NOT usable there, kept because saved results come from them: gentle, gentle_up, repulsive, repulsive_plain.

tune_gain   task 4: integral gain at the minimum of the amplitude error: below it the loop lags, above it it rings
gentle      task 1: lowest image error among the settings whose largest force stays under a limit
repulsive   task 2: smallest oscillation and highest setpoint at which the phase stays below the free-air phase everywhere (repulsive_phase: the same without the force)
attractive  task 3: fastest scan with the phase above the free-air phase everywhere and the error still near that of a slow scan"""
import os, pathlib, time
import numpy as np
from twin import both, hide, look, way_in

SAFE = .97                                       # force limit used in the search, as a share of the required one
OUT = pathlib.Path(os.environ.get("AFM_TWIN_OUT") or pathlib.Path(__file__).resolve().parent / "results")      # AFM_TWIN_OUT: another folder for new runs


def curve(t, drive, trig=.35, x=0., y=0., margin=2.):
    """One force curve (about 2 s, no scanning): the free-air phase, and where the tip is in the repulsive state (phase more than `margin` degrees under the free
    phase): below amplitude ratio r_in on the way in, and up to r_out on the way out. r_out > r_in is the bistable range; 0 = never repulsive."""
    t.set(scan=dict(drive_amp=min(2., drive))); r = t.force_curve(force_dist=2e-7, velocity=4e-7, trig_ratio=trig, sample_rate=5000., lpf=2000., x=x, y=y); r.wait(poll=.5); e, c = way_in(r)
    a0, p0 = np.median(c["Amplitude"][e][:60]), np.median(c["Phase"][e][:60]); a, ph = c["Amplitude"] / a0, c["Phase"] - p0; low = ph < -margin
    top = lambda m: float(a[m].max()) if m.any() else 0.
    return dict(free_phase=float(p0), free_m=float(a0), r_in=top(low & e), r_out=top(low & ~e), deep=float(np.median(ph[e][-20:])), ratio=a, phase=ph, inward=e)


def zero(t, params, amps=(.4, .6, 1.), places=(0., 6e-8, 1.3e-7, 2.1e-7), trig=.35):
    """Step zero, before any scan line: force curves at a few free amplitudes (V) and places (m, spread over more than half a pitch so that lines and grooves are both
    met). Gives the free-air phase and, for each amplitude, the ratios r_in and r_out of `curve` at every place."""
    t.set(params=params); t.set(tune=dict(t_target=1., t_percent=0., t_width=5000.)); t.tune(auto=True); per = t.settings()["scan"]["drive_amp"]; t0 = time.time(); free, table = [], {}
    for A0 in amps:
        c = [curve(t, per * A0, trig=trig, x=x) for x in places]; free += [q["free_phase"] for q in c]; table[A0] = dict(r_in=[q["r_in"] for q in c], r_out=[q["r_out"] for q in c])
    return dict(free_phase=float(np.median(free)), table=table, curves=len(free), seconds=time.time() - t0)


class Probe:
    """One held image on the present sample; each call scans lines with new settings and returns what the instrument sees."""
    def __init__(self, t, params=None, points=128, size=1e-6, rate=1., budget=400, log=None, free=90., start=(.3, .7, 20.), blind=False):
        self.t, self.rows, self.log, self.t0, self.free = t, [], log, time.time(), free
        if params: t.set(params=params)
        t.set(tune=dict(t_target=1., t_percent=-5., t_width=5000.)); q = t.tune(auto=True); s = t.settings()["scan"]; self.q, self.f0 = float(q["q"]), float(q["f0"]); self.per_volt = s["drive_amp"] / self.lorentz((s["drive_freq"] / self.f0 - 1) * 2 * self.q)   # drive for 1 V of free amplitude at resonance
        self.now = dict(A0=start[0], ratio=start[1], gain=start[2], rate=rate, detune=0.); self.run = t.image(hold=True, points=points, lines=budget, scan_size=size, **self.scan()); self.full = []; self.it = self.blind() if blind else self.run.lines(); self.n = 0; self.budget = budget; first = next(self.it)
        self.nm_per_volt = float(np.nanmedian(both(first, "Amplitude")) * 1e9 / start[0] / start[1]); self.first_force = self.see(first).get("force")      # amplitude in nm for 1 V, from the first line, which holds the setpoint

    def blind(self):
        """Lines with the allowed channels only. The complete ones are set aside in `full`, for the score afterwards; no controller reads them."""
        for l in self.run.lines(): self.full.append(l); yield hide(l)

    @staticmethod
    def lorentz(d): return (1 + d * d) ** .5        # more drive is needed for the same free amplitude at d half-widths from resonance

    def scan(self): s = self.now; d = s["detune"]; return dict(drive_freq=self.f0 * (1 + d / 2 / self.q), phase_offset=0., drive_amp=self.per_volt * self.lorentz(d) * s["A0"], setpoint_ac=s["A0"] * s["ratio"], gain=s["gain"], scan_rate=s["rate"])

    def __call__(self, lines=2, **new):
        """The first line after a change holds the transient and is dropped."""
        changed = any(abs(self.now[k] - v) > 1e-9 for k, v in new.items()); self.now.update(new); out = []
        for k in range(lines + changed):
            self.run.next(scan=self.scan()); line = next(self.it); self.n += 1
            if k or not changed: out.append(self.see(line))
        d = {k: (max if k in ("force", "ph_max") else min if k in ("ph_min", "fmin") else np.mean)([o[k] for o in out]) for k in out[0]}; d = dict(self.now, **d); self.rows.append(d)
        if self.log: print("   ", " ".join(f"{k} {d[k]:.3g}" for k in ("A0", "ratio", "detune", "gain", "rate", "force", "pushing", "attractive", "amp_rel", "trace_retrace", "true_err") if k in d), f"[{self.n} lines, {time.time() - self.t0:.0f} s]", file=self.log, flush=True)
        return d

    def see(self, line): self.last = line; d = look(line, self.free); a = both(line, "Amplitude"); d["amp_rel"] = float(np.nanstd(a) / np.nanmean(a) * 100); return d

    def close(self):
        try: self.run.stop()
        except Exception: pass


def tune_gain(p, lo=1., hi=100., start=None, steps=7, **at):
    """Golden-section search of log(gain) on the amplitude error; stops by itself."""
    a, b = np.log(lo), np.log(hi); g = (5 ** .5 - 1) / 2; seen = {}
    def f(x):
        x = round(x, 3)
        if x not in seen: d = p(1, gain=float(np.exp(x)), **at); seen[x] = d["amp_rel"] + .5 * d["trace_retrace"]
        return seen[x]
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(steps):
        if f(c) < f(d): b, d = d, c; c = b - g * (b - a)
        else: a, c = c, d; d = a + g * (b - a)
        if b - a < .35: break
    x = min(seen, key=seen.get); return float(np.exp(x)) * .9


def gentle(p, limit, z=None, rate=1.):
    """Best image with every pixel under `limit` nN. With step zero `z`, a free amplitude and setpoint at which a force curve turned repulsive somewhere is not
    scanned at all: the repulsive state means tens of nN, and the search itself must not damage the tip."""
    best = None
    for A0 in (.15, .25, .4, .6, 1.):
        for ratio in (.75, .55):
            if z and A0 in z["table"] and max(z["table"][A0]["r_in"]) > ratio - .1: continue
            d = p(2, A0=A0, ratio=ratio, rate=rate, gain=min(60., 8. / A0))
            if d["force"] > limit * SAFE: continue
            c = d["trace_retrace"] + .2 * d["amp_rel"]
            if best is None or c < best[0]: best = (c, A0, ratio)
        if d["force"] > 3 * limit: break
    if best is None: return p(2, A0=.15, ratio=.85, gain=20., rate=rate)
    g = tune_gain(p, A0=best[1], ratio=best[2], rate=rate); r = p(3, gain=g)
    while r["force"] > limit * SAFE and r["ratio"] < .9: r = p(3, ratio=r["ratio"] + .07, gain=g)
    return r


CAP, LOW, STIFF_FORCE = .25, (.05, .55, 100.), 3.43 * 54.4 * .25      # V, the fixed setting; start of the new search; spring constant x free amplitude of the fixed setting with the standard probe, nN
loop = lambda A0: min(100., 7.5 / A0)             # integral gain that keeps the loop of the fixed setting (gain 30 at 0.25 V); 100 is the twin's limit


def scaled(p, k, ratio=.75, lines=10):
    """Simple rival of the searches: no search, the fixed setting with its free amplitude divided by the stiffness (same spring constant x amplitude)."""
    A0 = STIFF_FORCE / k / p.nm_per_volt; return p(lines, A0=A0, ratio=ratio, gain=loop(A0), rate=1.)


def gentle_up(p, limit, rate=1.):
    """Task 1 for a probe never seen: start at a very small amplitude, then change it in proportion to limit / measured force, never above the fixed setting's 0.25 V; there
    keep the setpoint (75 or 55 %) with the better tracking. No force curves, no gain search."""
    go = lambda A0, ratio, n=2: p(n, A0=A0, ratio=ratio, gain=loop(A0), rate=rate); A0 = LOW[0]; d = go(A0, LOW[1]); goal = .75 * limit
    for _ in range(4):
        new = min(CAP, A0 * np.clip(goal / max(d["force"], 1e-3), .3, 5.))
        if abs(new / A0 - 1) < .1: break
        A0 = new; d = go(A0, LOW[1])
        if d["force"] <= limit * SAFE and (A0 == CAP or d["force"] > .7 * limit): break
    other = go(A0, .75); score = lambda q: q["trace_retrace"] + .2 * q["amp_rel"]; fine = [q for q in (other, d) if q["force"] <= limit * SAFE] or [min(other, d, key=lambda q: q["force"])]
    best = min(fine, key=score); r = go(A0, best["ratio"], 3)
    while r["force"] > limit * SAFE and r["A0"] > .01: r = go(r["A0"] * .8, r["ratio"], 3)
    return r


def repulsive(p, z, rate=1., low=.3):
    """Stable repulsive regime at the lowest largest force. Found on the development samples: at a fixed free amplitude the force falls as the setpoint rises, until
    attractive patches come back; and the smaller the free amplitude, the lower the force. So: the smallest free amplitude that is repulsive everywhere at a deep
    setpoint (ratio `low`), then the highest setpoint that keeps it so. Step zero gives the starting amplitude: scanning tips into the repulsive state earlier than a
    force curve does, so the search starts at 0.7 of the smallest amplitude whose curves are repulsive at every place."""
    static = [A for A, q in sorted(z["table"].items()) if min(q["r_in"]) > 0]; A0 = .7 * (static[0] if static else 2.); best = None
    go = lambda **new: p(2, gain=min(25., 20. / p.now["A0"] if "A0" not in new else 20. / new["A0"]), rate=rate, **new)
    while A0 <= 2.6:
        d = go(A0=A0, ratio=low)
        if d["attractive"] < .005: break
        A0 *= 1.1
    else: return None
    while True:                                      # raise the setpoint while it stays repulsive and the force falls; then check on more lines, with more amplitude if it fails
        if best is None or d["force"] < best["force"]: best = d
        if d["ratio"] > .85: break
        d = go(ratio=d["ratio"] + .08)
        if d["attractive"] >= .005 or d["force"] > 1.1 * best["force"]: break
    for _ in range(4):
        d = p(4, **{k: best[k] for k in ("A0", "ratio", "gain")})
        if d["attractive"] < .002: return d
        best = dict(best, A0=best["A0"] * 1.06, gain=min(25., 20. / best["A0"] / 1.06))
    return d


def repulsive_phase(p, z, rate=1., low=.3):
    """`repulsive` without the force: the smallest free amplitude that is repulsive everywhere by the phase at a deep setpoint, then the highest setpoint that stays so (on the
    training samples the force falls as the setpoint rises)."""
    static = [A for A, q in sorted(z["table"].items()) if min(q["r_in"]) > 0]; A0 = .7 * (static[0] if static else 2.); go = lambda n=2, **new: p(n, gain=min(25., 20. / new.get("A0", p.now["A0"])), rate=rate, **new)
    while A0 <= 2.6:
        best = go(A0=A0, ratio=low)
        if best["attractive"] < .005: break
        A0 *= 1.1
    else: return None
    while best["ratio"] < .85:
        d = go(ratio=best["ratio"] + .08)
        if d["attractive"] >= .005: break
        best = d
    A0, ratio = best["A0"], best["ratio"]
    for _ in range(6):                               # check on more lines; if it fails, first a deeper setpoint, then more amplitude
        d = go(4, A0=A0, ratio=ratio)
        if d["attractive"] < .002: return d
        if ratio > low + .01: ratio = max(low, ratio - .08)
        else: A0 *= 1.06
    return d


def repulsive_plain(p, rate=1.):
    """Baseline of task 2, scans only. Lowest largest force with every pixel in the repulsive regime. A large free amplitude keeps the tip out of the attractive branch, so a light setpoint is enough."""
    ok = None
    for A0 in (1.5, 1.8, 2.2, 2.7):
        g = tune_gain(p, lo=1., hi=40., steps=4, A0=A0, ratio=.85, rate=rate); worse = ok is not None
        for ratio in (.94, .9, .85, .78, .7):
            d = p(2, A0=A0, ratio=ratio, gain=g)
            if d["attractive"] < .005:
                if ok is None or d["force"] < ok["force"]: ok, worse = d, False
                break
        if ok and worse: break                       # more amplitude no longer lowers the force
    return ok


def attractive(p, z=None, tolerance=.5):
    """Fastest scan with the tip in the attractive regime everywhere and trace and retrace within `tolerance` nm of each other."""
    best = None
    for A0 in (.35, .5):
        g = 20.
        for rate in (1., 2., 3.5, 5., 7., 10.):
            g = tune_gain(p, lo=max(5., g / 2), hi=min(60., g * 2), steps=3, A0=A0, ratio=.65, rate=rate); d = p(2, gain=g)
            if d["attractive"] < .995 or d["trace_retrace"] > tolerance: break
            if best is None or d["rate"] > best["rate"]: best = d
    return best
