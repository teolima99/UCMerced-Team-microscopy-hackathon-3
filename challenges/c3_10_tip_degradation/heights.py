"""Are the heights of a scan in nm, the right way up and not mirrored? Used by predict_blind.py after each scan; it never changes a prediction.

Three tests. The limits were set on the 200 labelled scans of the kit (range found there in brackets):
  unit       height range of the trace between 1 and 1000 nm (4.8 to 108). Metres, micrometres and picometres fall outside; angstrom does not
  retrace    the retrace, stored left to right, is like the trace: correlation above 0.5 (0.77 to 1.00), and higher than with the mirrored retrace
  way up     a tip follows a climb at once but comes down with a tail, so the trace climbs in larger jumps than it falls, and the retrace the other way round.
             tails() is above 0 when this holds and about 0 when no step is steep enough to tell (-0.003 to 0.77). Below -0.02: inverted, both channels
             mirrored, or trace and retrace swapped. A scan without steep steps passes, also when it is inverted."""
import numpy as np


def like(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); n = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / n) if n > 0 else 0.0


def tails(trace, retrace):
    s = []
    for z in (trace, retrace):
        d = np.diff(z, axis=1); n = (np.abs(d) ** 3).sum(); s.append(float((d ** 3).sum() / n) if n > 0 else 0.0)
    return (s[0] - s[1]) / 2


def problems(trace, retrace):
    """List of sentences, empty if nothing looks wrong."""
    t, r = np.asarray(trace, np.float64), np.asarray(retrace, np.float64); size = float(np.ptp(t)); w = []
    if not 1 <= size <= 1000: w.append(f"height range {size:.3g}, expected 5 to 110 nm: are the heights in nm?")
    if size == 0: return w
    t, r = t / size, r / size; same, mirrored = like(t, r), like(t, r[:, ::-1])
    if mirrored > same: w.append(f"the retrace looks mirrored (correlation with the trace {same:.2f}, after mirroring {mirrored:.2f})")
    elif same < .5: w.append(f"trace and retrace do not look alike (correlation {same:.2f})")
    elif (q := tails(t, r)) < -.02: w.append(f"tails on the wrong side of the steps ({q:.2f}): heights inverted, scan mirrored, or trace and retrace swapped?")
    return w
