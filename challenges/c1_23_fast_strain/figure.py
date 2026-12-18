"""real_pair.png and time_error.png from results.json and the saved fields. python figure.py"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from data import load, REAL
from evaluate import CACHE

R, z = json.load(open('results.json')), np.load(f'{CACHE}/fields_2500x.npz')
ext = [z['xs'][0], z['xs'][-1], z['ys'][-1], z['ys'][0]]

fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
ax[0, 0].imshow(load(REAL['2500x'][1]), cmap='gray'); ax[0, 0].set_title('Loaded image, 2500x')
lim = np.nanpercentile(z['net'][..., 1], [1, 99])
for a, k, t in ((ax[0, 1], 'dic', 'Vertical displacement, DIC'), (ax[0, 2], 'net', 'Vertical displacement, network')):
    m = a.imshow(z[k][..., 1], extent=ext, vmin=lim[0], vmax=lim[1]); a.set_title(t)
fig.colorbar(m, ax=ax[0, 1:], label='px', shrink=.8)
s = np.exp(z['net'][..., 2])
m = ax[1, 0].imshow(s, extent=ext, cmap='magma', vmin=0, vmax=np.percentile(s, 98)); ax[1, 0].set_title('Expected error given by the network')
fig.colorbar(m, ax=ax[1, 0], label='px', shrink=.8)
for a, k, t in ((ax[1, 1], 'strain_dic', 'Vertical strain, DIC'), (ax[1, 2], 'strain_net', 'Vertical strain, network')):
    m = a.imshow(z[k][..., 1] * 100, extent=ext, cmap='RdBu_r', vmin=-4, vmax=4); a.set_title(t)
fig.colorbar(m, ax=ax[1, 1:], label='%', shrink=.8)
for a in ax.flat:
    a.set_xticks([]), a.set_yticks([])
fig.savefig('real_pair.png', dpi=90)

col = {'Pyvale 61': '#e08e0b', 'DIC 61': '#1f5fa8', 'DIC 61 GPU': '#7aa6d8', 'DIS flow': '#999999', 'network': '#d1495b'}
key = {'Pyvale 61': 'Pyvale 61, CPU 4 threads', 'DIC 61': 'DIC 61, CPU 4 threads', 'DIC 61 GPU': 'DIC 61, GPU', 'DIS flow': 'DIS flow, CPU 4 threads', 'network': 'network, GPU'}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
for a, tex in zip(ax, ('SEM 2500x', 'disk speckle')):
    for n in col:
        v = [r['median'] for r in R['table'] if r['method'] == n and r['texture'] == tex]
        t = R['timing'][key[n]]['wall'] / 1e3
        a.plot([t, t], [min(v), max(v)], color=col[n], lw=2)
        a.plot([t] * len(v), v, 'o', color=col[n], ms=7, label=n)
    a.set_xscale('log'); a.set_yscale('log'); a.grid(alpha=.3, which='both'); a.set_xlabel('time per 2048 x 1536 image, s')
    a.set_title({'SEM 2500x': 'SEM texture not used in training', 'disk speckle': 'Speckle of a kind not used in training'}[tex])
ax[0].set_ylabel('median displacement error, px'); ax[1].legend()
fig.savefig('time_error.png', dpi=90)
