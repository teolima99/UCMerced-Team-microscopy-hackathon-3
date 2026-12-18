"""Small U-Net: any subset of the channels in, boundary probability and distance map out. Trained only on simulated images.
python net.py FOLDER/train.npz    trains two networks, FOLDER/net2.pt and net3.pt"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from channels import edges

SEEDS = (2, 3)
SUBSETS = {"height": (0,), "error": (1,), "amplitude": (2,), "phase": (3,), "amplitude+phase": (2, 3), "height+error": (0, 1),
           "height+amplitude": (0, 2), "height+phase": (0, 3), "height+amplitude+phase": (0, 2, 3), "all four": (0, 1, 2, 3)}


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, c=(32, 64, 128, 192)):
        super().__init__()
        self.down = nn.ModuleList([block(i, o) for i, o in zip((8,) + c[:-1], c)])
        self.up = nn.ModuleList([block(c[k] + c[k - 1], c[k - 1]) for k in range(len(c) - 1, 0, -1)])
        self.out = nn.Conv2d(c[0], 2, 1)

    def forward(self, x, on):
        """x: B,4,H,W. on: B,4 - which channels are given; the others are set to zero and flagged."""
        m = on[:, :, None, None].expand_as(x)
        x = torch.cat([x * m, m], 1)
        s = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        for i, b in enumerate(self.up):
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), s[-2 - i]], 1))
        return self.out(x)


def targets(lab):
    """Boundary band, and distance to the boundary relative to the largest distance in the same grain."""
    e = edges(lab)
    d = ndi.distance_transform_edt(~e)
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape)
    top = ndi.maximum(d, inv, np.arange(len(u)))
    return np.stack([d <= 1, d / np.maximum(top, 1)[inv]]).astype(np.float16)


def half_lines(x, first):
    """Keep every second scan line and fill the others by interpolation (as for the odd/even test on real images)."""
    y = x.clone()
    r = torch.arange(1 - first, x.shape[-2], 2, device=x.device)
    y[..., r, :] = 0.5 * (x[..., (r - 1).clamp(0) if first == 0 else (r - 1).abs(), :] + x[..., torch.where(r + 1 < x.shape[-2], r + 1, r - 1), :])
    return y


def train(seed, path, out, minutes=7):
    torch.manual_seed(seed)
    np.random.seed(seed)
    z = np.load(path)
    X = torch.from_numpy(z["im"]).cuda()
    Y = torch.from_numpy(np.stack([targets(l) for l in z["lab"]])).cuda()
    net = UNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    t0, it, log = time.time(), 0, []
    while (el := (time.time() - t0) / 60) < minutes:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, (it + 1) / 300) * 0.5 * (1 + np.cos(np.pi * el / minutes)) + 1e-6
        i = torch.randint(len(X), (16,), device="cuda")
        y0, x0 = np.random.randint(0, 65, 2)
        x, y = X[i, :, y0:y0 + 192, x0:x0 + 192].float(), Y[i, :, y0:y0 + 192, x0:x0 + 192].float()
        if torch.rand(()) < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        if torch.rand(()) < 0.5:
            x, y = x.flip(-2), y.flip(-2)
        if torch.rand(()) < 0.3:
            x = half_lines(x, int(torch.randint(2, ())))
        on = (torch.rand(16, 4, device="cuda") < 0.5).float()
        on[torch.arange(16), torch.randint(4, (16,))] = 1
        with torch.autocast("cuda", torch.bfloat16):
            p = net(x, on)
        loss = F.binary_cross_entropy_with_logits(p[:, 0].float(), y[:, 0], pos_weight=torch.tensor(2.0, device="cuda")) + 4 * F.mse_loss(p[:, 1].float(), y[:, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        it += 1
        log.append(loss.item())
        if it % 500 == 0:
            print(it, round(el, 1), np.mean(log[-500:]).round(4), flush=True)
    torch.save(net.state_dict(), out)


@torch.no_grad()
def predict(nets, im, subset):
    """im: n,4,256,256 (numpy). Returns the mean over the networks: boundary probability and distance map."""
    dev = next(nets[0].parameters()).device
    on = torch.zeros(1, 4, device=dev)
    on[0, list(subset)] = 1
    out = []
    for k in range(0, len(im), 16):
        x = torch.from_numpy(np.asarray(im[k:k + 16], np.float32)).to(dev)
        r = 0
        for n in nets:
            p = n(x, on.expand(len(x), -1)).float()
            r = r + torch.stack([p[:, 0].sigmoid(), p[:, 1]], 1)
        out.append((r / len(nets)).cpu().numpy())
    return np.concatenate(out)


def to_grains(p, depth):
    """Grains from the two maps: seeds are the tops of the distance map that rise by `depth` above their saddle."""
    d = ndi.gaussian_filter(p[1], 0.7)
    return watershed(-d + p[0], label(h_maxima(d, depth)))


def load(paths):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = []
    for f in paths:
        n = UNet().to(dev)
        n.load_state_dict(torch.load(f, map_location=dev, weights_only=True))
        nets.append(n.eval())
    return nets


if __name__ == "__main__":
    folder = Path(sys.argv[-1]).parent
    for s in SEEDS:
        if not (folder / f"net{s}.pt").exists():
            train(s, folder / "train.npz", folder / f"net{s}.pt")
            torch.cuda.empty_cache()
