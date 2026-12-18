"""Small U-Net: per pixel a column probability, the offset to the column centre, the log error of that offset and a clean image."""
import torch
from torch import nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class Net(nn.Module):
    def __init__(self, w=(24, 48, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(i, o) for i, o in zip((1,) + w[:-1], w)); self.up = nn.ModuleList(block(a + b, b) for a, b in zip(w[:0:-1], w[-2::-1]))
        self.out = nn.Conv2d(w[0], 5, 1); nn.init.zeros_(self.out.weight); nn.init.constant_(self.out.bias[0:1].detach(), -3)

    def forward(self, x):
        z, s = torch.cat([x], 1), []
        for k, d in enumerate(self.down): z = d(z if k == 0 else nn.functional.avg_pool2d(z, 2)); s.append(z)
        for u, q in zip(self.up, s[-2::-1]): z = u(torch.cat([nn.functional.interpolate(z, scale_factor=2.0, mode="bilinear"), q], 1))
        return self.out(z)                                                                   # logit, dx, dy, ln error, clean
