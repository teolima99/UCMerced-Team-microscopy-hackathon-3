"""A stronger uniform baseline, as a dose series in the lab: the best single dose for every layout, chosen on the result."""
from evaluate import *

sets = {'official': [(f, s) for f in FAMILIES for s in range(100, 104)], 'official bowties': [('bowtie', s) for s in range(200, 208)],
        'fresh': [(f, s) for f in FAMILIES for s in range(3000, 3020)], 'fresh bowties': [('bowtie', s) for s in range(3000, 3020)]}
for name, cases in sets.items():
    best, shifted = [], []
    for f, s in cases:
        m = geometry(f, s)
        doses = [uniform(m, level) for level in np.arange(1, 4.01, 0.1)]
        best.append(max(score(d, NOMINAL, m)['IoU'] for d in doses))
        shifted.append(max(score(d, SHIFTED, m)['IoU'] for d in doses))
    print(f'{name:18} best uniform dose per layout: planned {np.mean(best):.3f}, shifted process {np.mean(shifted):.3f}')

# How much of the shifted process must be known? The network re-plans with part of the true conditions.
for label, p in (('nothing', NOMINAL), ('drift', replace(NOMINAL, dx=4, dy=0)),
                 ('gain and core', replace(NOMINAL, gain=0.87, core=1.35)), ('all', SHIFTED)):
    v = [np.mean([score(net(geometry(f, s), 0, vector(p)[None])[0].numpy(), SHIFTED, geometry(f, s))['IoU']
                  for f, s in sets[k]]) for k in sets]
    print(f'shifted process, planner knows {label:14}', *(f'{k} {x:.3f} ' for k, x in zip(sets, v)))
