"""Could the network be good only because the test fields come from the same family as the training fields?
Three deformations that were never in the training: rigid shift, shear band, and waves that shorten across the image
(idea of the star pattern of the DIC Challenge). Unseen 2500x SEM texture, noise 15. python stress_test.py weights.pt"""
import json, sys
import numpy as np
import torch
import data
from data import real_textures, render
from dic import points, dic_cpu
from evaluate import net_run, strain, MARGIN, STEP
from net import Net


class Other(data.Field):
    kind = None

    def side(self, x, sgn):
        u = torch.zeros_like(x)
        if self.kind == 'rigid shift 0.5 px':
            u[..., 0] = 0.5
        elif self.kind == 'shear band, 4 px over 40 px':
            d = x @ torch.tensor([0.6, 0.8], device=x.device)
            s = 2 * torch.tanh(d / 20)
            u = torch.stack([0.8 * s, -0.6 * s], -1)
        else:                                                             # wavelength from 400 px (left) to 40 px (right)
            lam = 400 * torch.exp(-(x[..., 0] / 1024 + 0.5).clamp(0, 1) * np.log(10))
            u[..., 1] = 0.5 * torch.cos(2 * np.pi * x[..., 1] / lam)
        return u


if __name__ == '__main__':
    net = Net().cuda().eval()
    net.load_state_dict(torch.load(sys.argv[1]))
    tex, gen, out = [torch.tensor(real_textures('test')[0])] * 4, torch.Generator('cpu').manual_seed(7), []
    ys, xs = points((768, 1024), STEP, MARGIN)
    data.Field = Other
    for kind in ('rigid shift 0.5 px', 'shear band, 4 px over 40 px', 'waves 0.5 px, 400 to 40 px'):
        Other.kind = kind
        a, b, u, m = [t.numpy() for t in render(tex, (768, 1024), gen, (0.8, 1.2), 0, 0, 0., (15, 15))]
        res = {}
        for i in range(4):
            t, k = u[i].transpose(1, 2, 0)[ys][:, xs], m[i, 0][ys][:, xs]
            core = k.copy()
            X, Y = np.meshgrid(xs - 511.5, ys - 383.5)
            if 'band' in kind: core &= abs(0.6 * X + 0.8 * Y) < 30
            if 'waves' in kind: core &= X > 170                           # wavelengths below about 90 px
            for name, o in (('network', net_run(net, a[i, 0], b[i, 0]).cpu().numpy().transpose(1, 2, 0)[ys][:, xs][..., :2]),
                            ('DIC 41', dic_cpu(a[i, 0], b[i, 0], ys, xs, 20)[..., :2]), ('DIC 61', dic_cpu(a[i, 0], b[i, 0], ys, xs, 30)[..., :2])):
                d = o - t
                e = np.hypot(d[..., 0], d[..., 1])
                res.setdefault(name, []).append((np.nanmedian(e[k]), np.nanmedian(e[core]), np.nanmedian(d[k][:, 0]), np.nanmedian(d[k][:, 1])))
        for name, r in res.items():
            r = np.mean(r, 0)
            out.append(dict(field=kind, method=name, median=float(r[0]), hard_part=float(r[1]), bias=[float(r[2]), float(r[3])]))
            print(f'{kind:30s}{name:9s} median {r[0]:.4f} px, hardest part {r[1]:.4f}, bias {r[2]:+.4f} {r[3]:+.4f}', flush=True)
    json.dump(out, open('stress.json', 'w'), indent=1)
