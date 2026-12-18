"""Task 2, standard probe: a stable repulsive state driven BELOW resonance, with the setpoint (and, on wide scans, the gain) found in about ten lines. Reads amplitude and phase only.
Why: the push needed for a net repulsion is fixed by the sample (the tip must go deep enough to balance the pull), so the best that a setting can do is to push just enough, everywhere.
Four half-widths below resonance the amplitude falls almost only when the tip is pushed, so there is no second, attractive state to fall into and the setpoint alone sets the push.
    excess X = A0 sqrt(1 + d^2) cos(phase) + d A      (nm; A0 free amplitude, A amplitude, d detuning in half-widths f0 / 2Q; times k / Q it is the mean repulsive force of the first harmonic)
X > 0: net repulsion in the first harmonic; at resonance (d = 0) the same as "phase under 90 degrees". The twin's own mean force becomes positive a little later, at X = 5 to 7 nm on practice samples
(0.15 to 0.2 nN), because the pull also acts far from the turning point. The search takes the highest setpoint at which 95 % of the pixels have X over GOAL.
method(t, size, points, lines) returns the setting; regime(amplitude, phase, setting) tells which pixels are repulsive."""
import numpy as np
from control import Probe
from twin import both

PROBE = "AC240"
NM, DETUNE, GAIN, RATE, GOAL = 55., -4., 5., .5, 7.5      # nm, half-widths, -, Hz, nm
FIRST, LOW, HIGH = .93, .6, .97                           # setpoint: first try and limits
CALM, TOP = 1., 12.                                       # %, spread of the amplitude above which the gain goes up; highest gain


def excess(amplitude, phase, nm=NM, detune=DETUNE):
    """X in nm; amplitude in m, phase in degrees."""
    return nm * (1 + detune ** 2) ** .5 * np.cos(np.radians(phase)) + detune * np.asarray(amplitude) * 1e9


def regime(amplitude, phase, setting): return excess(amplitude, phase, setting["nm"], setting["detune"]) > 0


def method(t, size, points, lines, log=None):
    p = Probe(t, points=points, size=size, budget=60, start=(1., .3, 20.), blind=True); ratio, gain, seen = FIRST, GAIN, []
    try:
        for k in range(5):
            p.now.update(A0=NM / p.nm_per_volt, ratio=ratio, detune=DETUNE, gain=gain, rate=RATE); X, A = [], []
            for j in range(3 if k else 4):                # the first line after a change holds the transient
                p.run.next(scan=p.scan()); l = next(p.it); p.n += 1
                if j >= (1 if k else 2): X.append(excess(both(l, "Amplitude"), both(l, "Phase"))); A.append(both(l, "Amplitude"))
            x, spread = float(np.percentile(X, 5)), 100 * float(np.std(A) / np.mean(A)); seen.append((ratio, x, spread, gain))
            if log: log(f"   setpoint {100 * ratio:.1f} %, gain {gain:.1f}: X {x:.1f} nm on 95 % of the pixels, spread {spread:.2f} %")
            new = min(TOP, gain * spread / (.8 * CALM)) if spread > CALM else gain
            if abs(x - GOAL) < 1. and new < 1.1 * gain: break
            ratio = float(np.clip(ratio + (x - GOAL) / (-DETUNE * NM), LOW, HIGH)); gain = new      # X falls by about |d| A0 when the setpoint goes from 0 to 1
            if (ratio, gain) == (seen[-1][0], seen[-1][3]): break
        last = [s for s in seen if s[3] == seen[-1][3]]; good = [s for s in last if s[1] >= GOAL - 1.]; ratio, _, _, gain = max(good) if good else min(last)
    finally: p.close()
    if log: log(f"   {p.n} lines of search")
    return dict(nm=NM, ratio=ratio, detune=DETUNE, gain=gain, rate=RATE)
