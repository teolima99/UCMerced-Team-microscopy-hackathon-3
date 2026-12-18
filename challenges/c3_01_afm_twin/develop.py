"""One controller on the twin's default sample, with every scan line printed. python develop.py task1|task2|task3"""
import sys
from twin import connect
from control import Probe, attractive, gentle, repulsive, zero
t = connect(); t.free(); t.reset_parameters(); task = sys.argv[1]; s = dict(profile="stiff/soft")
z = zero(t, s, **(dict(amps=(1., 1.25, 1.5, 2.), trig=.3) if task == "task2" else {})); print("step zero:", {k: v for k, v in z.items() if k != "table"}, {A: [round(x, 2) for x in q["r_in"]] for A, q in z["table"].items()}); p = Probe(t, params=s, log=sys.stdout, free=z["free_phase"])
try: r = dict(task1=lambda: gentle(p, 5., z), task2=lambda: repulsive(p, z), task3=lambda: attractive(p, z))[task](); print(">>", r and {k: round(float(v), 3) for k, v in r.items()})
finally: p.close()
