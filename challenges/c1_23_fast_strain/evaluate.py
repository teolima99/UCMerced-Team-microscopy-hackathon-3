"""Test on unseen textures with known truth, on the real pairs, and timing.
    python evaluate.py cpu              makes the test pairs and runs everything that needs no GPU
    python evaluate.py gpu weights.pt   network and GPU DIC on the same pairs, tables, results.json
"""
import json, os, subprocess, sys, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from data import load, REAL, real_textures, speckle_disks, render
from dic import points, dic_cpu, dic_gpu
from net import Net, up

CACHE = os.environ.get('C123_OUT', 'out') + '/cache'
PYVALE = os.environ.get('C123_PYVALE', 'pyvale_env/bin/python')
STEP, MARGIN, WIN = 8, 48, 9                                              # grid, border, strain window in grid points (65 px)


def net_run(net, a, b, dev='cuda'):
    """Full-image displacement and expected error. Images are padded to multiples of 16."""
    A, B = [torch.from_numpy(i)[None, None].to(dev) for i in (a, b)]
    h, w = a.shape
    pad = (0, -w % 16, 0, -h % 16)
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
        f, s = net(F.pad(A, pad, mode='replicate'), F.pad(B, pad, mode='replicate'))
    return up(torch.cat([f, s], 1), 4)[0, :, :h, :w]


def strain(u):
    """Least-squares plane in a WIN x WIN window. u: (ny, nx, 2) in px, nan = missing. Returns exx, eyy, exy."""
    ok = np.isfinite(u[..., 0])
    y, x = np.mgrid[:u.shape[0], :u.shape[1]] * float(STEP)
    m = lambda q: uniform_filter(np.where(ok, q, 0.), WIN, mode='constant')
    n = m(1.)
    g = []
    with np.errstate(all='ignore'):
        cov = lambda p, q: m(p * q) / n - m(p) * m(q) / n ** 2
        xx, yy, xy = cov(x, x), cov(y, y), cov(x, y)
        det = np.where(n > 0.6, xx * yy - xy ** 2, np.nan)
        for c in (0, 1):
            q = np.where(ok, u[..., c], 0)
            xu, yu = cov(x, q), cov(y, q)
            g.append(((yy * xu - xy * yu) / det, (xx * yu - xy * xu) / det))
    return np.stack([g[0][0], g[1][1], (g[0][1] + g[1][0]) / 2], -1)


def dis(a, b):
    """Simple fast baseline: dense inverse search optical flow from OpenCV."""
    q = [cv2.GaussianBlur(i, (0, 0), 1.0).clip(0, 255).astype(np.uint8) for i in (a, b)]
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setFinestScale(0)
    return d.calc(q[0], q[1], None)


def pyvale(a, b, M, threads=4, repeat=1, threshold=0.5):
    """Pyvale on the same grid. Its subset corners lie at multiples of the step, so the image is cut by a few pixels to line the grids up."""
    ys, xs = points(a.shape, STEP, MARGIN)
    c, tmp = -M % STEP, f'{CACHE}/pv_{os.getpid()}'
    np.savez(tmp + '_in.npz', a=a[c:, c:], b=b[c:, c:], margin=MARGIN - STEP, subset=2 * M + 1, step=STEP, threads=threads, repeat=repeat, threshold=threshold)
    r = subprocess.run([PYVALE, 'pyvale_run.py', tmp + '_in.npz', tmp + '_out.npz'], capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': str(threads)})
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    z = np.load(tmp + '_out.npz')
    d, out = z['data'], np.full((len(ys), len(xs), 2), np.nan, np.float32)
    i, j = (d[:, 1] + c - MARGIN) / STEP, (d[:, 0] + c - MARGIN) / STEP
    assert np.allclose(i, i.round()) and np.allclose(j, j.round())
    k = (i >= 0) & (i < len(ys)) & (j >= 0) & (j < len(xs))
    out[i[k].astype(int), j[k].astype(int)] = d[k, 2:4]
    return out, z['times'], z['cpu']


CASES = {'small (1 px, noise 4)': (1, .005, 0., 4), 'medium (5 px, noise 15)': (5, .02, 0., 15),
         'large (15 px, noise 15)': (15, .04, 0., 15), 'crack (5 px, noise 15)': (5, .01, 1., 15)}


def cpu_methods(a, b, ys, xs):
    return {'DIC 41': dic_cpu(a, b, ys, xs, 20)[..., :2], 'DIC 61': dic_cpu(a, b, ys, xs, 30)[..., :2],
            'Pyvale 41': pyvale(a, b, 20)[0], 'Pyvale 61': pyvale(a, b, 30)[0], 'DIS flow': dis(a, b)[ys][:, xs]}


def make_cache(n=4, size=(768, 1024)):
    rng, gen = np.random.default_rng(99), torch.Generator('cpu').manual_seed(99)
    tex = {'SEM 2500x': [torch.tensor(real_textures('test')[0])] * n,
           'disk speckle': [torch.tensor(speckle_disks(1400, d, rng)) for d in np.geomspace(5, 14, n)]}
    ys, xs = points(size, STEP, MARGIN)
    for tname, T in tex.items():
        for c, (shift, st, crack, noise) in enumerate(CASES.values()):
            a, b, u, m = [t.numpy() for t in render(T, size, gen, (0.8, 1.2), shift, st, crack, (noise, noise))]
            for i in range(n):
                np.savez(f'{CACHE}/{tname}_{c}_{i}.npz', a=a[i, 0], b=b[i, 0], u=u[i], m=m[i, 0], **cpu_methods(a[i, 0], b[i, 0], ys, xs))
            print(tname, c, 'done', flush=True)
    for key in REAL:
        a, b = [load(f) for f in REAL[key]]
        ys2, xs2 = points(a.shape, STEP, MARGIN)
        np.savez(f'{CACHE}/real_{key}.npz', **cpu_methods(a, b, ys2, xs2))
        print(key, 'done', flush=True)


def synthetic(net, n=4, size=(768, 1024)):
    ys, xs = points(size, STEP, MARGIN)
    table, conf = [], []
    for tname in ('SEM 2500x', 'disk speckle'):
        for c, (cname, (_, _, crack, _)) in enumerate(CASES.items()):
            res = {}
            for i in range(n):
                z = np.load(f'{CACHE}/{tname}_{c}_{i}.npz')
                a, b, t, k = z['a'], z['b'], z['u'].transpose(1, 2, 0), z['m'][ys][:, xs]
                jump = np.hypot(*[abs(np.diff(t, axis=x, append=np.nan)).max(-1) for x in (0, 1)]) > 0.3 if crack else np.zeros(size, bool)
                near = cv2.dilate(jump.astype(np.uint8), np.ones((61, 61), np.uint8))[ys][:, xs] > 0
                t = t[ys][:, xs]
                full = net_run(net, a, b).cpu().numpy().transpose(1, 2, 0)[ys][:, xs]
                out = {q: z[q] for q in ('DIC 41', 'DIC 61', 'Pyvale 41', 'Pyvale 61', 'DIS flow')}
                out.update({'DIC 61 GPU': dic_gpu(a, b, ys, xs, 30)[..., :2], 'network': full[..., :2]})
                te = strain(np.where(k[..., None], t, np.nan))
                for name, o in out.items():
                    e = np.hypot(*(o - t).transpose(2, 0, 1))
                    far = k & ~near
                    r = res.setdefault(name, {'far': [], 'near': [], 'lost': [], 'strain': []})
                    r['far'].append(e[far]), r['near'].append(e[k & near]), r['lost'].append(~(e[far] < 1))
                    se = abs(strain(np.where(k[..., None], o, np.nan)) - te)[far & ~(cv2.dilate(near.astype(np.uint8), np.ones((WIN, WIN), np.uint8)) > 0)]
                    r['strain'].append(se.ravel())
                conf.append(np.stack([full[..., 2][k], np.hypot(*(full[..., :2] - t).transpose(2, 0, 1))[k], near[k]]))
            for name, r in res.items():
                c = {q: np.concatenate(v) for q, v in r.items()}
                row = dict(texture=tname, case=cname, method=name, median=np.nanmedian(c['far']), p95=np.nanpercentile(c['far'], 95), lost=c['lost'].mean(),
                           strain=np.nanmedian(c['strain']) * 1e6, near=np.nanmedian(c['near']) if len(c['near']) else np.nan)
                table.append({q: (float(v) if not isinstance(v, str) else v) for q, v in row.items()})
                print(f"{tname:13s}{cname:25s}{name:11s} median {row['median']:.4f} p95 {row['p95']:.3f} px | lost or >1 px {100 * row['lost']:.1f} % | strain {row['strain']:.0f} um/m | near crack {row['near']:.3f}", flush=True)
    c = np.concatenate(conf, 1)
    q = np.quantile(c[0], np.linspace(0, 1, 6))
    cal = [float(np.median(c[1][(c[0] >= lo) & (c[0] <= hi)])) for lo, hi in zip(q[:-1], q[1:])]
    print('median true error in the five classes of expected error, best to worst:', np.round(cal, 4))
    return table, cal


def best(f, k):
    """Median wall time, and CPU time / 4 threads: the second does not count waiting when the machine is busy with other jobs."""
    w, c = [], []
    for _ in range(k + 1):
        t0, c0 = time.perf_counter(), time.process_time(); f(); w.append(time.perf_counter() - t0); c.append(time.process_time() - c0)
    return dict(wall=float(np.median(w[1:])) * 1e3, fastest=min(w[1:]) * 1e3, cpu4=float(np.median(c[1:])) / 4 * 1e3)   # first call: warm-up


def timing_cpu(a, b):
    global STEP
    ys, xs = points(a.shape, STEP, MARGIN)
    T = {}
    for M in (20, 30):
        T[f'DIC {2 * M + 1}, CPU 4 threads'] = best(lambda: dic_cpu(a, b, ys, xs, M), 3)
        _, w, c = pyvale(a, b, M, repeat=4)
        T[f'Pyvale {2 * M + 1}, CPU 4 threads'] = dict(wall=float(np.median(w[1:])) * 1e3, fastest=min(w[1:]) * 1e3, cpu4=float(np.median(c[1:])) / 4 * 1e3)
    STEP = 16                                                             # four times fewer points: what an online user of Pyvale would do
    _, w, c = pyvale(a, b, 20, repeat=4)
    STEP = 8
    T['Pyvale 41 coarse, CPU 4 threads'] = dict(wall=float(np.median(w[1:])) * 1e3, fastest=min(w[1:]) * 1e3, cpu4=float(np.median(c[1:])) / 4 * 1e3)
    T['DIS flow, CPU 4 threads'] = best(lambda: dis(a, b), 5)
    T['load'] = os.getloadavg()[0]
    print(json.dumps(T, indent=1))
    json.dump(T, open(f'{CACHE}/timing_cpu.json', 'w'))


def timing(net, a, b):
    ys, xs = points(a.shape, STEP, MARGIN)
    T = json.load(open(f'{CACHE}/timing_cpu.json'))
    T['DIC 61, GPU'] = best(lambda: dic_gpu(a, b, ys, xs, 30), 5)
    T['network, GPU'] = best(lambda: net_run(net, a, b).cpu(), 30)
    cpu = Net().eval(); cpu.load_state_dict(net.state_dict())
    torch.set_num_threads(4)
    T['network, CPU 4 threads'] = best(lambda: net_run(cpu, a, b, 'cpu'), 2)
    print(f'image {a.shape}, {len(ys) * len(xs)} points', json.dumps(T, indent=1))
    return T


def back_corr(a, b, u, k):
    """Independent check without truth: correlation of I0 with I1 moved back by the measured field (blurred against noise)."""
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    w = cv2.remap(b, x + u[..., 0], y + u[..., 1], cv2.INTER_CUBIC)
    a, w = [cv2.GaussianBlur(i, (0, 0), 1.5) for i in (a, w)]
    m = lambda q: cv2.blur(q, (41, 41))
    c = (m(a * w) - m(a) * m(w)) / np.sqrt((m(a * a) - m(a) ** 2) * (m(w * w) - m(w) ** 2) + 1e-6)
    return c[k]


def real(net, key):
    a, b = [load(n) for n in REAL[key]]
    ys, xs = points(a.shape, STEP, MARGIN)
    full = net_run(net, a, b).cpu().numpy().transpose(1, 2, 0)
    z = np.load(f'{CACHE}/real_{key}.npz')
    n, o, pv = full[ys][:, xs], z['DIC 61'], z['Pyvale 61']
    d = n[..., :2] - o[..., :2]
    ok = np.isfinite(d[..., 0])
    r = np.hypot(d[..., 0], d[..., 1])[ok]
    big = cv2.resize(np.where(ok[..., None], o[..., :2], 0).astype(np.float32), None, fx=STEP, fy=STEP)   # for the back-correlation only
    k = np.zeros(a.shape, bool); k[100:-100, 100:-100] = True
    bu = np.zeros(a.shape + (2,), np.float32); hh, ww = big.shape[:2]; bu[MARGIN - 4:MARGIN - 4 + hh, MARGIN - 4:MARGIN - 4 + ww] = big[:a.shape[0] - MARGIN + 4, :a.shape[1] - MARGIN + 4]
    s1, s2 = strain(n[..., :2]), strain(o[..., :2])
    e = np.hypot(*(pv - o).transpose(2, 0, 1))
    out = dict(pyvale_lost=float(np.isnan(pv[..., 0]).mean()), pyvale_minus_dic=float(np.nanmedian(e)), pyvale_minus_net=float(np.nanmedian(np.hypot(*(pv - n[..., :2]).transpose(2, 0, 1)))), dic_lost=float(1 - ok.mean()), median_diff=float(np.median(r)), p95_diff=float(np.percentile(r, 95)), mean_diff=[float(np.median(d[ok][:, c])) for c in (0, 1)],
               strain_diff=float(np.nanmedian(abs(s1 - s2)) * 1e6), corr_before=float(np.median(back_corr(a, b, np.zeros_like(bu), k))),
               corr_net=float(np.median(back_corr(a, b, full[..., :2], k))), corr_dic=float(np.median(back_corr(a, b, bu, k))), median_strain=[float(x) for x in np.nanmedian(s1, (0, 1))])
    print('REAL', key, json.dumps(out))
    np.savez(f'{CACHE}/fields_{key}.npz', net=n, dic=o, pyvale=pv, strain_net=s1, strain_dic=s2, ys=ys, xs=xs)
    return out


if __name__ == '__main__':
    os.makedirs(CACHE, exist_ok=True)
    pair = [load(n) for n in REAL['2500x']]
    if sys.argv[1] == 'cpu':
        cv2.setNumThreads(4)
        make_cache(), timing_cpu(*pair)
    elif sys.argv[1] == 'timing':
        cv2.setNumThreads(4)
        timing_cpu(*pair)
    else:
        net = Net().cuda().eval()
        net.load_state_dict(torch.load(sys.argv[2]))
        table, cal = synthetic(net)
        R = {k: real(net, k) for k in REAL}
        json.dump(dict(table=table, calibration=cal, real=R, timing=timing(net, *pair)), open('results.json', 'w'), indent=1)
