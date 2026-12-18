"""A network that has to measure, not remember: the same U-Net as learn.py, trained only on images WE draw, in which no two crystals have the same distances.
Every training image starts from a development image: its spot shapes, brightness, noise and line jitter are measured by fit.py; then the crystal is strained, rotated,
its atomic layers are shifted and every column is displaced at random, and the image is drawn again. No organisers' image is used for training the weights.
python varied.py fits WORKERS   (about 10 s per image)      python varied.py train STEPS"""
import sys, time
import numpy as np
from data import *
OUT = ROOT / "outputs/1.20"; MAX = 420


def planted_ids(): S = [i for i in split()[0] if meta()[i]["group"] != "clean"]; return set(S[40:64])      # kept out: planted.py tests on them


def one(i):
    """Drawing recipe of one development image: columns (also those just outside the frame), spot shapes, brightness, background, noise, jitter."""
    import fit as F
    from evaluate import axes
    try:
        L = labels(i); r = F.fit(image(i), three=True, crystal=True, full=True); t = np.array([1, 0, 2])[L[:, 2].astype(int)]; p = L[:, :2]; u, v, _ = F.lattice(p, (t == 1).astype(int) + 2 * (t == 2)); c = [p]; k = [t]
        for a in range(-9, 10):
            for b in range(-9, 10):
                if a or b: q = p + a * u + b * v; z = ((q > -45) & (q < 300)).all(1); c.append(q[z]); k.append(t[z])
        c, k = np.concatenate(c), np.concatenate(k); keep = []; from scipy.spatial import cKDTree; T = cKDTree(c); done = np.zeros(len(c), bool)
        for j in range(len(c)):
            if not done[j]: keep.append(j); done[T.query_ball_point(c[j], 5)] = True
        c, k = c[keep], k[keep]; e = axes(L)[1]; h = c @ e; o = np.argsort(h); lay = np.empty(len(c), int); lay[o] = np.r_[0, np.cumsum(np.diff(h[o]) > 5)]
        am = np.array([np.median(r["a"][r["t"] == q]) if (r["t"] == q).any() else np.median(r["a"][r["g"] == 0]) for q in range(3)]); sd = np.median([np.std(r["a"][r["t"] == q]) / am[q] for q in range(3) if (r["t"] == q).sum() > 5])
        return i, c, k, lay, e, am, sd, r["W"], r["bg"], np.polyfit(r["model"].ravel(), r["res"].ravel() ** 2, 1), np.mean(r["res"] ** 2), r["jitter"], r["line"]
    except Exception as ex: print("fit", i, type(ex).__name__, ex, flush=True)


def fits(W):
    from multiprocessing import Pool
    S = [i for i in split()[0] if i not in planted_ids()]
    with Pool(W) as P: R = [r for r in P.imap_unordered(one, S, chunksize=2) if r]
    n = len(R); p = np.full((n, MAX, 2), 1e4, np.float32); k = np.zeros((n, MAX), int); l = np.zeros((n, MAX), int)
    for j, r in enumerate(R): m = min(len(r[1]), MAX); p[j, :m], k[j, :m], l[j, :m] = r[1][:m], r[2][:m], r[3][:m]
    np.savez(OUT / "recipes.npz", id=[r[0] for r in R], p=p, k=k, l=l, **{q: np.array([r[a] for r in R], np.float32) for a, q in ((4, "e"), (5, "am"), (6, "sd"), (7, "W"), (8, "bg"), (9, "var"), (10, "v0"), (11, "jit"), (12, "line"))})
    print("RECIPES", n, "columns per image", np.median([len(r[1]) for r in R]), "to", max(len(r[1]) for r in R), flush=True)


class Draw:
    """Batches of new images on the GPU, with the true positions of the columns and their kind (learn.py's order: In, outer Se, middle Se)."""
    def __init__(self, D):
        import torch; self.t, self.D = torch, D; z = np.load(OUT / "recipes.npz"); self.z = {k: torch.tensor(z[k], device=D) for k in z.files if k != "id"}; self.S = torch.tensor([2.6, 3.6, 5., 7., 10., 14.5], device=D)
        o = torch.arange(-30, 31, device=D); self.oy, self.ox = (q.reshape(-1) for q in torch.meshgrid(o, o, indexing="ij"))
    def __call__(self, b):
        t, D = self.t, self.D; R = lambda *s: t.rand(*s, device=D); G = lambda *s: t.randn(*s, device=D); j = t.randint(len(self.z["bg"]), (b,), device=D); z = {k: v[j] for k, v in self.z.items()}; B = t.arange(b, device=D)[:, None]
        real = z["p"][..., 0] < 9e3; p = t.where(real[..., None], z["p"], 0.) - 127.5
        th = (R(b) - .5) * .6; A = t.stack([t.stack([th.cos(), -th.sin()], 1), t.stack([th.sin(), th.cos()], 1)], 1) @ (t.eye(2, device=D) + .03 * G(b, 2, 2).clamp(-2, 2))      # rotation, 3 % strain and shear
        s = G(b, MAX, 2).gather(1, z["l"][..., None].expand(-1, -1, 2)) * R(b, 1, 1) * 3.; w = G(b, MAX, 2) * R(b, 1, 1) * 4.                                                       # layers up to 30 pm rms, columns up to 40 pm rms
        p = (p + s + w) @ A.transpose(1, 2) + 127.5 + (R(b, 1, 2) - .5) * 8; f = R(b, 1) < .5; p[..., 0] = t.where(f, 255 - p[..., 0], p[..., 0]); f = R(b, 1) < .5; p[..., 1] = t.where(f, 255 - p[..., 1], p[..., 1])
        on = real & (p > -28).all(2) & (p < 283).all(2); a = z["am"].gather(1, z["k"]) * (1 + z["sd"][:, None].clamp(max=.1) * G(b, MAX)) * on
        sh = G(b, 256) * (z["jit"] * (.7 + .6 * R(b)))[:, None]; c = p.round().long(); X = c[..., 0, None] + self.ox; Y = c[..., 1, None] + self.oy; ok = on[..., None] & (X >= 0) & (X < 256) & (Y >= 0) & (Y < 256); q = t.nonzero(ok, as_tuple=True); x, y = X[q], Y[q]
        r2 = (x - p[q[0], q[1], 0] - sh[q[0], y]) ** 2 + (y - p[q[0], q[1], 1]) ** 2; scale = (.93 + .14 * R(b))[q[0]]; v = 0
        for k in range(6): v = v + z["W"][q[0], z["k"][q[0], q[1]], k] * t.exp(-r2 / 2 / (self.S[k] * scale) ** 2)
        M = t.zeros(b * 65536, device=D).index_add_(0, q[0] * 65536 + y * 256 + x, a[q[0], q[1]] * v).view(b, 256, 256) + z["bg"][:, None, None] + (G(b, 256) * z["line"][:, None])[..., None]
        var = t.maximum(z["var"][:, 0, None, None] * M + z["var"][:, 1, None, None], .2 * z["v0"][:, None, None]) * (.6 + R(b, 1, 1)); I = M + G(b, 256, 256) * var.sqrt(); I = (I - I.mean((1, 2), keepdim=True)) / I.std((1, 2), keepdim=True)
        return I[:, None], p, t.tensor([1, 0, 2], device=D)[z["k"]], on
    def target(self, p, kind, on, s=2.):
        t = self.t; b = len(p); g = t.arange(256., device=self.D); best = t.full((b, 256, 256), 1e9, device=self.D); h = t.full((b, 3, 256, 256), 1e9, device=self.D); o = t.zeros(b, 2, 256, 256, device=self.D); c = p.round().long(); r = t.arange(-9, 10, device=self.D); oy, ox = (q.reshape(-1) for q in t.meshgrid(r, r, indexing="ij"))
        X, Y = c[..., 0, None] + ox, c[..., 1, None] + oy; ok = on[..., None] & (p > -.5).all(2)[..., None] & (p < 255.5).all(2)[..., None] & (X >= 0) & (X < 256) & (Y >= 0) & (Y < 256); q = t.nonzero(ok, as_tuple=True); x, y = X[q], Y[q]; dx, dy = p[q[0], q[1], 0] - x, p[q[0], q[1], 1] - y; r2 = dx ** 2 + dy ** 2
        i = q[0] * 65536 + y * 256 + x; best = best.view(-1).scatter_reduce(0, i, r2, "amin"); near = r2 <= best[i] + 1e-6; o = t.zeros(b * 65536, 2, device=self.D); o[i[near]] = t.stack([dx, dy], 1)[near]
        m = (q[0] * 3 + kind[q[0], q[1]]) * 65536 + y * 256 + x; h = h.view(-1).scatter_reduce(0, m, r2, "amin").view(b, 3, 256, 256); return t.cat([t.exp(-h / 2 / s ** 2), o.view(b, 256, 256, 2).permute(0, 3, 1, 2), (best.view(b, 1, 256, 256) < 16).float()], 1)


def train(steps, batch=24):
    import torch, torch.nn as nn, torch.nn.functional as F
    from learn import UNet
    D = "cuda"; torch.manual_seed(0); draw = Draw(D); net, ema = UNet().to(D), UNet().to(D); ema.load_state_dict(net.state_dict()); opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, steps, pct_start=.05); t = time.time(); run = np.zeros(2)
    for k in range(steps):
        with torch.no_grad(): v, p, kind, on = draw(batch); y = draw.target(p, kind, on)
        with torch.autocast(D, torch.bfloat16): o = net(v)
        o = o.float(); a = (F.binary_cross_entropy_with_logits(o[:, :3], y[:, :3], reduction="none") * (1 + 5 * y[:, :3])).mean(); w = y[:, 5:]; b = (F.smooth_l1_loss(o[:, 3:], y[:, 3:5], reduction="none", beta=.2) * w).sum() / w.sum() / 2; loss = a + b
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); run += [a.item(), b.item()]
        with torch.no_grad(): [q.lerp_(r, .002 if k > 1000 else .05) for q, r in zip(ema.parameters(), net.parameters())]
        if k == 5: np.savez_compressed(OUT / "drawn.npz", I=v[:4, 0].cpu().half().numpy(), p=p[:4].cpu().numpy(), on=on[:4].cpu().numpy())
        if (k + 1) % 1000 == 0: print("varied", k + 1, "spots %.4f offset %.4f" % tuple(run / 1000), "%.0f s" % (time.time() - t), flush=True); run[:] = 0; torch.save(ema.state_dict(), OUT / "unet_varied.pt")
    print("VARIED TRAINED", flush=True)


if __name__ == "__main__": fits(int(sys.argv[2])) if sys.argv[1] == "fits" else train(int(sys.argv[2]))
