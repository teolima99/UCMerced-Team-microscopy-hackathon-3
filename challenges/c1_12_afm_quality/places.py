"""Which scans show the same place? Correlation between scans of one session, against the file-name letters and the stored position."""
import json
import numpy as np
from data import load
from core import level, find_shift, overlap, corr

d = load()
mean = [level((level(f) + level(b)) / 2) for f, b in zip(d['zf'], d['zb'])]
n = len(mean)
session = np.array([p + ('1' if i < 19 else '2') for p, i in zip(d['probe'], d['index'])])
out = []
for i in range(n):
    for j in range(i + 1, n):
        if d['probe'][i] != d['probe'][j]:
            continue
        dy, dx = find_shift(mean[i], mean[j], 200)
        a, b = overlap(mean[i], mean[j], dy, dx)
        out.append(dict(i=i, j=j, a=str(d['name'][i]), b=str(d['name'][j]), dy=round(dy, 2), dx=round(dx, 2), r=round(corr(a, b), 3),
                        same_letter=bool(d['file_group'][i] == d['file_group'][j]), same_place=bool(d['place'][i] == d['place'][j]),
                        same_session=bool(session[i] == session[j])))
json.dump(out, open('outputs/1.12/pairs.json', 'w'), indent=0)
for s in (True, False):
    for key in ('same_letter', 'same_place'):
        r = np.array([o['r'] for o in out if o[key] == s and o['same_session']])
        print(key, s, 'pairs', len(r), 'median r %.3f  range %.3f to %.3f' % (np.median(r), r.min(), r.max()))
for o in out:
    if o['r'] > 0.1 or o['same_place']:
        print(o['a'], o['b'], 'shift', o['dy'], o['dx'], 'r', o['r'], 'letter', o['same_letter'], 'place', o['same_place'], 'session', o['same_session'])
