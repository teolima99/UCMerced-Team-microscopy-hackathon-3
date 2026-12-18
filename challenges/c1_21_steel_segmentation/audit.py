"""Do two images show the same area? Best normalised correlation over all shifts with an overlap of at least 64 x 64 pixels."""
import numpy as np, torch
from scipy.ndimage import gaussian_filter
from data import load, names

N, MIN = 512, 64 * 64
dev = "cuda" if torch.cuda.is_available() else "cpu"
ids = names()
hp = lambda x: gaussian_filter(x.astype(np.float32), 1.5) - gaussian_filter(x.astype(np.float32), 20)
x = torch.tensor(np.stack([hp(load(n)[0]) for n in ids])[:, ::2, ::2].copy(), device=dev)
F = lambda a: torch.fft.rfft2(a, (N, N))
one = torch.ones_like(x)
fx, f2, f1 = F(x), F(x ** 2), F(one)
inv = lambda a: torch.fft.irfft2(a, (N, N))
n = inv(f1[:1] * f1[:1].conj()).round()
found = []
for i in range(len(ids) - 1):
    j = slice(i + 1, None)
    c = inv(fx[j] * fx[i].conj())
    sj, si = inv(fx[j] * f1[i].conj()), inv(f1[j] * fx[i].conj())
    vj = inv(f2[j] * f1[i].conj()) - sj ** 2 / n.clamp(min=1)
    vi = inv(f1[j] * f2[i].conj()) - si ** 2 / n.clamp(min=1)
    r = (c - sj * si / n.clamp(min=1)) / (vi.clamp(min=1) * vj.clamp(min=1)).sqrt()
    r = torch.where(n >= MIN / 4, r, torch.zeros_like(r)).flatten(1)
    best, at = r.max(1)
    for k in range(len(best)):
        s = [(int(v) + N // 2) % N - N // 2 for v in (at[k] // N, at[k] % N)]
        found.append((float(best[k]), ids[i], ids[i + 1 + k], 2 * s[0], 2 * s[1]))
found.sort(reverse=True)
print("correlation, image, image, shift (rows, columns)")
for f in found[:60]:
    print("%.3f %s %s %d %d" % f, "overlap %.0f %%" % (100 * (1 - abs(f[3]) / 512) * (1 - abs(f[4]) / 512)))
