"""Task 2, development samples only: where is the repulsive state, and does it survive when the setpoint is raised after entering contact at a low one?
1. force curves (in and out) at four places for several free amplitudes: the amplitude ratio where the phase falls below the free phase on the way in, and up to
   which ratio it stays below on the way out;  2. scans that enter at ratio 0.4 and then raise the setpoint.   python explore5.py SEED"""
import json, sys
import numpy as np
from twin import again, connect
from bench import sample
from control import Probe, curve, OUT

k = int(sys.argv[1]); t = connect(); t.free(); t.reset_parameters(); s = sample(k); out = dict(sample=s, curves=[], scans=[]); print(s, flush=True)
t.set(params=s); t.set(tune=dict(t_target=1., t_percent=0., t_width=5000.)); q = t.tune(auto=True); per = t.settings()["scan"]["drive_amp"]
for A0 in (.6, .8, 1., 1.25, 1.5, 2.):
    for x in (0., 6e-8, 1.3e-7, 2.1e-7):
        c = again(lambda: curve(t, per * A0, x=x), t); out["curves"].append(dict(A0=A0, x=x, r_in=c["r_in"], r_out=c["r_out"], deep=c["deep"])); print(f"A0 {A0} x {x * 1e9:.0f} nm: repulsive below ratio {c['r_in']:.2f} going in, up to {c['r_out']:.2f} coming out, phase at the bottom {c['deep']:+.0f}", flush=True)
p = Probe(t, params=s, budget=300, log=sys.stdout)
try:
    for A0, rate in ((.8, 1.), (1., 1.), (1.25, 1.), (1.5, 1.), (1., .5)):
        g = min(25., 20. / A0); p(1, A0=A0, ratio=.4, gain=g, rate=rate)
        for r in (.5, .6, .7, .8, .86, .92): out["scans"].append(p(2, ratio=r))
finally: p.close(); json.dump(out, open(OUT / f"explore5_{k}.json", "w"), default=float)
