"""Causal network for challenge 3.10: one scan line in, one opinion out. Line y never sees line y+1.

`forward` reads whole scans (training); `Stream` reads one line at a time with the same weights and gives the same numbers."""
import torch
from torch import nn
from torch.nn import functional as F


def features(tr, rt, prev, pitch):
    """One line (B, ..., X) of trace and retrace, and the line before, to 7 channels. Offsets between lines are removed."""
    tr, rt = tr - tr.median(-1, True).values, rt - rt.median(-1, True).values
    low = torch.minimum(tr, rt)                                   # removes the feedback tails
    pt, pr = prev
    pt, pr = pt - pt.median(-1, True).values, pr - pr.median(-1, True).values
    dy = low - torch.minimum(pt, pr)
    dy = dy - dy.median(-1, True).values
    dx = F.pad(low[..., 1:] - low[..., :-1], (1, 0))
    cx = F.pad(low[..., 2:] - 2 * low[..., 1:-1] + low[..., :-2], (1, 1))
    s = lambda v, a: torch.asinh(v / a)
    return torch.stack([s(low, .3) / 3, s(low, 10.), s(dx, .3) / 2, s(cx, .3) / 2, s(dy, .3) / 2, s(tr - rt, .3) / 2,
                        torch.full_like(low, pitch) if not torch.is_tensor(pitch) else pitch.expand_as(low)], 1)


def norm(c):
    """Batch statistics, fixed after training: unlike a per-pixel normalisation they keep how strong a signal is, which is the
    information here (how sharp a top is, how deep a ghost). At run time they are constants, so nothing leaks from later lines."""
    return nn.BatchNorm2d(c)


class Block(nn.Module):
    """Sees 3 lines (this one and two earlier ones, `dil` apart) and 7 pixels."""
    def __init__(s, c, dil):
        super().__init__()
        s.keep = 2 * dil
        s.dw, s.n = nn.Conv2d(c, c, (3, 7), padding=(0, 3), dilation=(dil, 1), groups=c), norm(c)
        s.a, s.b = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(3 * c, c, 1)
        s.g = nn.Parameter(torch.full((1, c, 1, 1), .2))

    def forward(s, x, past=None):
        z = F.pad(x, (0, 0, s.keep, 0)) if past is None else torch.cat([past, x], 2)
        y = x + s.g * s.b(F.gelu(s.a(s.n(s.dw(z)))))
        return y if past is None else (y, z[:, :, -s.keep:])


class Net(nn.Module):
    def __init__(s, c=(32, 64, 96, 160), dil=((1, 2), (1, 2, 4), (1, 4, 8), (1, 8)), d=256):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(7, c[0], (1, 7), (1, 2), (0, 3)), norm(c[0]))
        s.down = nn.ModuleList([nn.Identity()] + [nn.Sequential(norm(a), nn.Conv2d(a, b, (1, 2), (1, 2))) for a, b in zip(c, c[1:])])
        s.blocks = nn.ModuleList([nn.ModuleList([Block(a, k) for k in q]) for a, q in zip(c, dil)])
        s.att, s.mix = nn.Conv2d(c[-1], 4, 1), nn.Sequential(nn.Linear(6 * c[-1], d), nn.GELU(), nn.LayerNorm(d))
        s.rnn = nn.GRU(d, d, 2, batch_first=True)
        s.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 6))        # damaged?, classes 1-4, radius

    def lines(s, x, past=None):
        new, n = [], 0
        x = s.stem(x)
        for down, stage in zip(s.down, s.blocks):
            x = down(x)
            for b in stage:
                if past is None:
                    x = b(x)
                else:
                    x, p = b(x, past[n]); new.append(p); n += 1
        a = s.att(x).softmax(-1)                                                       # (B, 4, Y, X)
        v = torch.einsum("bayx,bcyx->byac", a, x).flatten(2)
        v = s.mix(torch.cat([v, x.mean(-1).transpose(1, 2), x.amax(-1).transpose(1, 2)], 2))
        return v if past is None else (v, new)

    def forward(s, scan, pitch):
        """scan (B, 2, Y, X) -> (B, Y, 6)"""
        tr, rt = scan[:, 0], scan[:, 1]
        prev = [torch.cat([v[:, :1], v[:, :-1]], 1) for v in (tr, rt)]
        v = s.lines(features(tr, rt, prev, (pitch.view(-1, 1, 1) > 2).float()))
        return s.head(torch.cat([v, s.rnn(v)[0]], 2))


class Stream:
    def __init__(s, net, pitch):
        s.net, s.p, s.past, s.h, s.prev = net, float(pitch > 2), None, None, None

    @torch.no_grad()
    def step(s, tr, rt):
        tr, rt = tr.view(1, 1, -1), rt.view(1, 1, -1)
        x = features(tr, rt, s.prev or (tr, rt), s.p)
        s.prev = (tr, rt)
        if s.past is None:
            s.past, w = [], x.shape[-1] // 2
            for stage in s.net.blocks:
                for b in stage:
                    s.past.append(torch.zeros(1, b.g.shape[1], b.keep, w))
                w //= 2
        v, s.past = s.net.lines(x, s.past)
        r, s.h = s.net.rnn(v, s.h)
        return s.net.head(torch.cat([v, r], 2))[0, 0]


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    n = Net().eval(); print(sum(p.numel() for p in n.parameters()) / 1e6, "M weights")
    x = torch.randn(1, 2, 60, 1024); y = x.clone(); y[:, :, 40:] += 5
    with torch.no_grad():
        a, b = n(x, torch.tensor([1.])), n(y, torch.tensor([1.]))
    st, t = Stream(n, 1.0), time.time()
    c = torch.stack([st.step(x[0, 0, i], x[0, 1, i]) for i in range(60)])
    print("later lines change earlier answers by", float((a - b)[:, :40].abs().max()), "| line by line against whole scan", float((a[0] - c).abs().max()),
          "|", round((time.time() - t) / 60 * 1024, 1), "s per scan")
