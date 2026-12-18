"""Pyvale (free conventional DIC, compiled) on one pair. Runs in its own environment: python pyvale_run.py IN.npz OUT.npz"""
import glob, os, sys, tempfile, time
import numpy as np
from pyvale import dic

z = np.load(sys.argv[1])
a, b, M, rep = z['a'], z['b'], int(z['margin']), int(z['repeat'])
size, step = int(z['subset']), int(z['step'])
mask = np.zeros(a.shape, bool)
e = M - size // 2                                                        # subsets must lie inside the mask
mask[e:-e, e:-e] = True
out, times, cpu = tempfile.mkdtemp(), [], []
for _ in range(rep):
    t, c = time.perf_counter(), time.process_time()
    dic.calculate_2d(a, b, mask, [a.shape[1] // 2, a.shape[0] // 2], subset_size=size, subset_step=step, num_threads=int(z['threads']),
                     threshold=float(z['threshold']), max_displacement=64, output_basepath=out, print_level=0)
    times.append(time.perf_counter() - t)
    cpu.append(time.process_time() - c)
f = sorted(glob.glob(out + '/*.csv'))[0]
names = [n.strip() for n in open(f).readline().strip().strip(',').split(',')]
data = np.array([r.strip().strip(',').split(',')[:5] for r in open(f).readlines()[1:]], float)
np.savez(sys.argv[2], times=times, cpu=cpu, names=names, data=data)
