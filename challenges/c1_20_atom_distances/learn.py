"""The learned comparison: a U-Net that marks the three kinds of column and, around each, says where its centre is (offset in pixels).
Trained on the 700 development images with flips (scan lines stay horizontal) and some extra noise and blur. python learn.py STEPS"""
import sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from data import *
OUT = ROOT / "outputs/1.20"; _net = None


class UNet(nn.Module):
    def __init__(self, c=48, depth=4):
        super().__init__(); b = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        w = [c * min(2 ** k, 6) for k in range(depth + 1)]; self.down = nn.ModuleList([b(1 if k == 0 else w[k - 1], w[k]) for k in range(depth + 1)]); self.up = nn.ModuleList([b(w[k + 1] + w[k], w[k]) for k in range(depth)]); self.out = nn.Conv2d(w[0], 5, 1)
    def forward(self, x):
        s = []
        for k, f in enumerate(self.down): x = f(x if k == 0 else F.max_pool2d(x, 2)); s.append(x)
        for k in reversed(range(len(self.up))): x = self.up[k](torch.cat([F.interpolate(x, scale_factor=2), s[k]], 1))
        return self.out(x)


def norm(I): return (I - I.mean()) / I.std()


def target(L, n=256, s=2.):
    Y, X = np.mgrid[:n, :n]; h = np.zeros((3, n, n), np.float32); best = np.full((n, n), 1e9); o = np.zeros((2, n, n), np.float32)
    for x, y, t in L[:, :3]:
        a, b, c, d = max(int(y) - 8, 0), int(y) + 10, max(int(x) - 8, 0), int(x) + 10; q = np.s_[a:b, c:d]; dx, dy = x - X[q], y - Y[q]; r = dx ** 2 + dy ** 2; h[int(t)][q] = np.maximum(h[int(t)][q], np.exp(-r / 2 / s ** 2)); k = r < best[q]; o[0][q][k] = dx[k]; o[1][q][k] = dy[k]; best[q][k] = r[k]
    return np.concatenate([h, o, (best < 16)[None]]).astype(np.float32)


def train(steps, batch=24):
    D = "cuda"; torch.manual_seed(0); S = split()[0]; I = torch.tensor(np.stack([norm(image(i)) for i in S]).astype(np.float32), device=D); T = torch.tensor(np.stack([target(labels(i)) for i in S]), device=D); net, ema = UNet().to(D), UNet().to(D); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, steps, pct_start=.05); t = time.time(); run = np.zeros(2); sign = torch.ones(6, device=D)
    for k in range(steps):
        j = torch.randint(len(I), (batch,), device=D); v, y = I[j][:, None], T[j]; g = int(torch.randint(4, (1,)))
        if g & 1: v, y = v.flip(3), y.flip(3) * torch.where(torch.arange(6, device=D) == 3, -1., 1.)[None, :, None, None]
        if g & 2: v, y = v.flip(2), y.flip(2) * torch.where(torch.arange(6, device=D) == 4, -1., 1.)[None, :, None, None]
        v = v + torch.randn_like(v) * torch.rand(batch, 1, 1, 1, device=D) * .25
        with torch.autocast(D, torch.bfloat16): o = net(v)
        o = o.float(); a = (F.binary_cross_entropy_with_logits(o[:, :3], y[:, :3], reduction="none") * (1 + 5 * y[:, :3])).mean(); w = y[:, 5:]; b = (F.smooth_l1_loss(o[:, 3:], y[:, 3:5], reduction="none", beta=.2) * w).sum() / w.sum() / 2; loss = a + b
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); run += [a.item(), b.item()]
        with torch.no_grad(): [p.lerp_(q, .002 if k > 1000 else .05) for p, q in zip(ema.parameters(), net.parameters())]
        if (k + 1) % 1000 == 0: print("unet", k + 1, "spots %.4f offset %.4f" % tuple(run / 1000), "%.0f s" % (time.time() - t), flush=True); run[:] = 0; torch.save(ema.state_dict(), OUT / "unet.pt")
    print("UNET TRAINED", flush=True)


def locate(I, weights="unet.pt"):
    """Positions and kind (1 = In), averaged over the four flips."""
    global _net; from scipy.ndimage import maximum_filter
    if _net is None or _net.name != weights: torch.set_num_threads(1); _net = UNet().eval(); f = OUT / weights; f = f if f.exists() else pathlib.Path(__file__).parent / "weights" / weights; _net.load_state_dict(torch.load(f, map_location="cpu")); _net.name = weights
    v = torch.tensor(norm(I).astype(np.float32), device=next(_net.parameters()).device)[None, None]; s = 0
    with torch.no_grad():
        for g in range(4):
            d = [x for x, k in ((3, g & 1), (2, g & 2)) if k]; o = _net(v.flip(d) if d else v); o = o.flip(d) if d else o; o = torch.cat([o[:, :3].sigmoid(), o[:, 3:4] * (-1 if g & 1 else 1), o[:, 4:] * (-1 if g & 2 else 1)], 1); s = s + o[0].cpu().numpy() / 4
    h = s[:3].max(0); q = np.argwhere((h == maximum_filter(h, 9)) & (h > .3)); p, t = [], []
    for r, c in q:
        z = np.s_[max(r-2, 0):min(r+3, h.shape[0]), max(c-2, 0):min(c+3, h.shape[1])]; Y, X = np.mgrid[z]; w = h[z]; p.append(((w * (X + s[3][z])).sum() / w.sum(), (w * (Y + s[4][z])).sum() / w.sum())); t.append(int(s[0, r, c] == h[r, c]))
    return np.array(p).reshape(-1, 2), np.array(t, int)


if __name__ == "__main__": train(int(sys.argv[1]))
