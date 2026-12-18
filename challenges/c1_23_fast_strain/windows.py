"""Is the DIC baseline handicapped by its window? Windows of 41-101 px and the network on the saved test pairs, at the same points.
    python windows.py weights.pt        needs the pairs saved by `evaluate.py cpu`; no GPU; writes windows.json
"""
import json, sys
import cv2
import numpy as np
import torch
from dic import points, dic_cpu
from evaluate import CACHE, CASES, STEP, MARGIN, WIN, net_run, strain
from net import Net

if __name__ == '__main__':
    net = Net().eval()
    net.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
    ys, xs = points((768, 1024), STEP, MARGIN + 8)                        # room for windows up to 101 px
    out = []
    for tex in ('SEM 2500x', 'disk speckle'):
        for c, name in enumerate(CASES):
            res = {}
            for i in range(4):
                z = np.load(f'{CACHE}/{tex}_{c}_{i}.npz')
                t, k = z['u'].transpose(1, 2, 0), z['m'][ys][:, xs]
                jump = np.hypot(*[abs(np.diff(t, axis=x, append=np.nan)).max(-1) for x in (0, 1)]) > 0.3 if 'crack' in name else np.zeros(t.shape[:2], bool)
                near = cv2.dilate(jump.astype(np.uint8), np.ones((61, 61), np.uint8))[ys][:, xs] > 0
                inner = k & ~(cv2.dilate(near.astype(np.uint8), np.ones((WIN, WIN), np.uint8)) > 0)
                t = t[ys][:, xs]
                d = {'network': net_run(net, z['a'], z['b'], 'cpu').float().numpy().transpose(1, 2, 0)[ys][:, xs][..., :2]}
                d.update({f'DIC {2 * M + 1}': dic_cpu(z['a'], z['b'], ys, xs, M)[..., :2] for M in (20, 30, 40, 50)})
                te = strain(np.where(k[..., None], t, np.nan))
                for m, o in d.items():
                    e = np.hypot(*(o - t).transpose(2, 0, 1))
                    se = abs(strain(np.where(k[..., None], o, np.nan)) - te)[inner]
                    res.setdefault(m, []).append((e[k & ~near], e[k & near], se.ravel()))
            for m, r in res.items():
                far, close, s = [np.concatenate(v) for v in zip(*r)]
                out.append(dict(texture=tex, case=name, method=m, median=float(np.nanmedian(far)), lost=float((~(far < 1)).mean()), strain=float(np.nanmedian(s) * 1e6),
                                near=float(np.nanmedian(close)) if len(close) else None, pairs=[float(np.nanmedian(v[0])) for v in r]))
                print(json.dumps(out[-1]), flush=True)
    json.dump(out, open('windows.json', 'w'), indent=1)
