"""Choose subset size and pre-blur of the conventional DIC on development pairs (strip of the 1000x image + training speckle)."""
import numpy as np, torch
from data import real_textures, speckle_noise, render
from dic import points, dic_cpu
rng, gen = np.random.default_rng(5), torch.Generator('cpu').manual_seed(5)
tex = [torch.tensor(real_textures('dev')[0])] * 3 + [torch.tensor(speckle_noise(1024, d, rng)).float() for d in (4, 7, 12)]
ys, xs = points((512, 640), 16, 48)
for noise in (4., 15.):
    a, b, u, m = [t.numpy() for t in render(tex, (512, 640), gen, (1, 2), 4, .02, 0., (noise, noise))]
    for sig in (0, 0.7, 1.5):
        for M in (15, 20, 30, 40):
            e = []
            for i in range(len(tex)):
                d = dic_cpu(a[i, 0], b[i, 0], ys, xs, M, sig)
                t = u[i][:, ys][:, :, xs]
                ok = m[i, 0][ys][:, xs] & np.isfinite(d[..., 0])
                r = np.hypot(d[..., 0] - t[0], d[..., 1] - t[1])[ok]
                e.append((np.median(r), (r > 0.5).mean() + 1 - ok.mean()))
            e = np.array(e)
            print(f'noise {noise:.0f} blur {sig} subset {2 * M + 1}: median error SEM {e[:3, 0].mean():.4f} speckle {e[3:, 0].mean():.4f} px; lost or wrong SEM {e[:3, 1].mean():.3f} speckle {e[3:, 1].mean():.3f}', flush=True)
