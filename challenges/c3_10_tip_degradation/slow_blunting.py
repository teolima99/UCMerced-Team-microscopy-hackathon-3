"""How late is the alarm when the tip blunts more slowly than in the kit?   python slow_blunting.py [SCANS_PER_RATE]

Our own simulated scans (gen.py, surfaces of the twin and our drawn ones), tip radius growing from 2 nm at a fixed rate from
a random line between 103 and 400, up to 35 nm. The practice scans have 0.05 to 0.77 nm per line (median 0.17); measured wear is slower (see README).
Prints, per rate: share of scans with an alarm, delay in lines, and the radius the tip had gained when the alarm came."""
import sys
import numpy as np
import torch
import gen
from gen import tips, N
from net import Net

dev = "cuda" if torch.cuda.is_available() else "cpu"
n, tau = int(sys.argv[1]) if len(sys.argv) > 1 else 40, float(open("tau.txt").read())
net = Net().to(dev).eval(); net.load_state_dict(torch.load("net_run4.pt", map_location=dev, weights_only=True))
gen.WEIGHT[-1] = 0                                     # no real-image bank needed
g = torch.Generator(dev).manual_seed(0)
for rate in (0.003, 0.01, 0.03, 0.1, 0.3):
    delay, gain, hit, early = [], [], 0, 0
    for k in range(n):
        rng = np.random.default_rng([310, k])          # same surfaces, onsets and noise seeds for every rate
        pitch = 1.0 if k % 2 else 5.0
        z, _ = gen.surface(rng, pitch)
        onset = int(rng.integers(103, 401))
        sched = tips.tip_schedule("gradual_blunting", onset, n_lines=N, max_radius_nm=35.0, rate_nm_per_line=rate)
        states, index, seen = [], np.zeros(N, np.int64), {}
        for y, s in enumerate(sched):
            if s not in seen:
                seen[s] = len(states); states.append(s)
            index[y] = seen[s]
        relief = float(np.ptp(z)); h = min(tips.half_width_px(states, pitch, max(relief, 1e-3)), 140)
        r = dict(z=z, pitch=pitch, states=states, index=index, h=h, relief=relief, kern=None)
        with torch.no_grad():
            x = gen.measure(gen.dilate(r, dev)[None], torch.tensor([pitch], device=dev), g)
            p = torch.sigmoid(net(x, torch.tensor([pitch], device=dev))[0, :, 0]).cpu().numpy()
        t = np.flatnonzero(p >= tau)
        if t.size and t[0] >= onset:
            hit += 1; delay.append(t[0] - onset); gain.append(min(rate * (t[0] - onset), 33.0))
        elif t.size:
            early += 1
    d, q = np.array(delay), np.array(gain)
    print(f"{rate:5.3f} nm per line: alarm in {hit} of {n} scans ({early} too early)"
          + (f"; delay median {np.median(d):.0f} lines (quartiles {np.percentile(d, 25):.0f} to {np.percentile(d, 75):.0f}); "
             f"radius gained at the alarm, median {np.median(q):.1f} nm (quartiles {np.percentile(q, 25):.1f} to {np.percentile(q, 75):.1f})" if hit else ""), flush=True)
