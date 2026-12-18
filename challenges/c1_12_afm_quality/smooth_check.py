"""Which scans does smoothing favour? Grade of each real scan as recorded and after a Gaussian of 2 nm along the line, run by run. Run from the repository root after data.py; one process, under 300 MB."""
import os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from core import PX, level
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'first_version'))
from afm_quality import quality

d = np.load('outputs/1.12/scans.npz'); f, b = (d[k].astype(np.float32) for k in ('zf', 'zb')); run = np.array([str(n).split('_')[0] for n in d['name']]); g = []
for x, y in zip(f, b):
    x, y = level(x.astype(float)), level(y.astype(float)); s = lambda z: gaussian_filter1d(z, 2 / PX, axis=1)
    g.append((quality(x, y)['score'], quality(s(x), s(y))['score']))
g = np.array(g); print('run      scans  grade as recorded  smoothed  scans whose grade rises')
for r in dict.fromkeys(run): k = run == r; print('%-8s %5d  %17.1f  %8.1f  %d' % (r, k.sum(), *g[k].mean(0), (g[k, 1] > g[k, 0]).sum()))
