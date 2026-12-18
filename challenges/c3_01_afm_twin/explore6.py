"""Task 2, development sample 0 only: does driving below resonance give the repulsive state at a smaller force (Stark et al. 2003)? The drive is rescaled so that the
free amplitude stays the same. detune is in half-widths of the resonance (f0 / 2Q); negative = below. The regime is read from the twin's mean force ("pushing" = share
of pixels with a positive mean force), because the free-air phase changes with the detune.   python explore6.py"""
import json, sys
from twin import connect
from bench import sample
from control import OUT, Probe
t = connect(); t.free(); t.reset_parameters(); p = Probe(t, params=sample(0), budget=200, log=sys.stdout); out = []
try:
    for A0 in (1., 1.25):
        for d in (0., -.5, -1., -2., .5): out.append(p(2, A0=A0, ratio=.4, detune=d, gain=20. / A0, rate=1.))
finally: p.close(); json.dump(out, open(OUT / "explore6.json", "w"), default=float)
