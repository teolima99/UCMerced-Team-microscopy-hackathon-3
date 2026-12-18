"""Displacement network: coarse-to-fine matching, then sub-pixel refinement on the full-resolution images."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(i, o, s=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.LeakyReLU(0.1, True))


def warp(im, flow, mode='bilinear'):
    """im at x + flow(x); flow in pixels of im."""
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=im.device), torch.arange(w, device=im.device), indexing='ij')
    g = torch.stack([(2 * (x + flow[:, 0].float()) + 1) / w - 1, (2 * (y + flow[:, 1].float()) + 1) / h - 1], -1)
    return F.grid_sample(im.float(), g, mode=mode, padding_mode='border', align_corners=False)


def corr(a, b, r):
    """Correlation of the features a with b at all integer shifts up to r."""
    n, c, h, w = a.shape
    k = 2 * r + 1
    b = F.unfold(b.float(), k, padding=r).view(n, c, k * k, h, w)
    return (a.float()[:, :, None] * b).mean(1)


def up(f, s=2):
    return F.interpolate(f, scale_factor=s, mode='bilinear', align_corners=False)


class Net(nn.Module):
    R = (4, 3, 3)                                                         # search radius at 1/16, 1/8, 1/4

    def __init__(self, c=(24, 48, 64, 96)):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(conv(1, c[0], 2, 5), conv(c[0], c[0])), nn.Sequential(conv(c[0], c[1], 2), conv(c[1], c[1])),
                                  nn.Sequential(conv(c[1], c[2], 2), conv(c[2], c[2])), nn.Sequential(conv(c[2], c[3], 2), conv(c[3], c[3]))])
        self.dec = nn.ModuleList([nn.Sequential(conv((2 * r + 1) ** 2 + n + 2, 96), conv(96, 96), conv(96, 64), nn.Conv2d(64, 2, 3, 1, 1))
                                  for r, n in zip(self.R, (c[3], c[2], c[1]))])
        self.ref = nn.ModuleList([nn.Sequential(conv(32 + c[1] + 2, 96), conv(96, 96), conv(96, 96), conv(96, 64), conv(64, 64), nn.Conv2d(64, 3, 3, 1, 1))
                                  for _ in range(2)])

    def forward(self, a, b, every=False):
        """a, b: grey images, sides multiple of 16. Returns displacement and log error scale, both in full-resolution pixels at 1/4 size."""
        a, b = [(i - i.mean((1, 2, 3), True)) / i.std((1, 2, 3), keepdim=True) for i in (a, b)]
        fa, fb, x, y = [], [], a, b
        for e in self.enc:
            x, y = e(x), e(y)
            fa.append(x), fb.append(y)
        flow, outs = torch.zeros_like(fa[3][:, :2]), []
        for i, (dec, r) in enumerate(zip(self.dec, self.R)):
            A, B = fa[3 - i], fb[3 - i]
            if i:
                flow = 2 * up(flow)
                B = warp(B, flow)
            flow = flow.float() + dec(torch.cat([corr(A, B, r), A, flow], 1)).float()
            outs.append((flow * 2 ** (4 - i), None))
        flow = flow * 4
        ua = F.pixel_unshuffle(a, 4)
        for ref in self.ref:
            w = warp(b, up(flow, 4), 'bicubic')
            d = ref(torch.cat([ua, F.pixel_unshuffle(w, 4), fa[1], flow - flow.mean((2, 3), True)], 1)).float()
            flow = flow + d[:, :2]
            outs.append((flow, d[:, 2:].clamp(-6, 4)))
        return outs if every else outs[-1]
