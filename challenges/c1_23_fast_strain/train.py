"""Train on endless synthetic pairs. Run again to continue: python train.py MINUTES LAST(0/1). LAST=1 lets the learning rate go to zero."""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from data import real_textures, speckle_noise, render
from net import Net

OUT = os.environ.get('C123_OUT', 'out')


def main(minutes, last, B=10, S=384):
    torch.backends.cudnn.benchmark = True
    os.makedirs(OUT, exist_ok=True)
    dev, net = 'cuda', Net().cuda()
    opt = torch.optim.AdamW(net.parameters(), 4e-4, weight_decay=1e-5)
    step, ck = 0, f'{OUT}/net.pt'
    if os.path.exists(ck):
        s = torch.load(ck)
        net.load_state_dict(s['net']), opt.load_state_dict(s['opt'])
        step = s['step']
    rng, gen = np.random.default_rng(step + 1), torch.Generator(dev).manual_seed(step + 1)
    real = [torch.tensor(t, device=dev) for t in real_textures('train')]
    area = np.array([t.numel() for t in real]) / sum(t.numel() for t in real)
    spk = [torch.tensor(speckle_noise(1024, d, rng), device=dev, dtype=torch.float32) for d in np.geomspace(3, 20, 40)]
    t0, log = time.time(), []
    while (f := (time.time() - t0) / 60 / minutes) < 1:
        lr = float(4e-4 * min(1, (step + 1) / 500) * (0.5 * (1 + np.cos(np.pi * f)) if last else 1))
        for p in opt.param_groups:
            p['lr'] = lr
        with torch.no_grad():
            tex = [real[rng.choice(len(real), p=area)] if rng.random() < 0.5 else spk[rng.integers(len(spk))] for _ in range(B)]
            shift, strain = [(1, .01), (4, .02), (20, .04)][rng.integers(3)]
            a, b, u, m = render(tex, (S, S), gen, (0.7, 2.5), shift, strain, 0.3, (0, 25))
            # truth at the centre of each 4 x 4 block; blocks cut by a crack do not count
            t, k = F.avg_pool2d(u, 4), (F.avg_pool2d(m.float(), 4) > 0.99)
            k = k & (F.max_pool2d(u, 4) - t < 0.5).all(1, keepdim=True)
        with torch.autocast('cuda', torch.bfloat16):
            outs = net(a, b, every=True)
        loss = 0
        for w, (o, ls) in zip((.02, .02, .05, .5, 1), outs):
            s = t.shape[-1] // o.shape[-1]
            tt, kk = (F.avg_pool2d(t, s), F.avg_pool2d(k.float(), s) > 0.99) if s > 1 else (t, k)
            e = (o - tt).abs().sum(1, keepdim=True)
            e = torch.sqrt(e ** 2 + 1e-6)
            loss = loss + w * ((e * torch.exp(-ls) + 2 * ls) if ls is not None else e)[kk].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        log.append(((o - t) ** 2).sum(1, keepdim=True)[k].median().sqrt().item() if step % 20 == 0 else np.nan)
        if step % 1000 == 0:
            print(f'{step} {60 * f * minutes:.0f}s loss {loss.item():.3f} median error {np.nanmean(log[-1000:]):.4f} px', flush=True)
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': step}, ck)
    if last:
        torch.save(net.state_dict(), 'weights.pt')                        # what evaluate.py reads


if __name__ == '__main__':
    main(float(sys.argv[1]), int(sys.argv[2]))
