"""Train the dose network through the simulator: no dose labels, the loss is 1 - IoU of the developed pattern."""
import argparse
import time

import torch

from litho import *
from twinlitho import PRESETS, geometry

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=30000)
ap.add_argument('--minutes', type=float, default=27)
ap.add_argument('--out', default='dosenet.pt')
a = ap.parse_args()
dev = 'cuda'
torch.manual_seed(0)
torch.set_float32_matmul_precision('high')

# Validation: kit generator, seeds never used by the benchmark, no bowties (they must stay unseen).
val = torch.tensor(np.stack([geometry(f, s) for f in ('lines', 'dots', 'rings') for s in range(1000, 1040)]),
                   dtype=torch.float32, device=dev)
nominal = vector(PRESETS['SEM', 'PMMA/Si']).to(dev).expand(len(val), 6)
vr = torch.Generator(dev).manual_seed(5)
draws = [perturb(nominal, torch.ones(len(val), device=dev), vr) for _ in range(16)]

net = DoseNet().to(dev)
print('parameters', sum(p.numel() for p in net.parameters()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
B, M = 64, 4
start, best = time.time(), 0
for step in range(a.steps + 1):
    x = max(step / a.steps, (time.time() - start) / 60 / a.minutes)   # progress: steps or time, whichever is ahead
    if step % 1000 == 0 or x >= 1:
        net.eval()
        with torch.no_grad():
            d0 = net(val, nominal, torch.zeros(len(val), device=dev))
            d1 = net(val, nominal, torch.ones(len(val), device=dev))
            clean = [hard_iou(expose(d, nominal), val).mean().item() for d in (d0, d1)]
            rough = [torch.stack([hard_iou(expose(d, q), val) for q in draws]).mean().item() for d in (d0, d1)]
        score = clean[0] + rough[1]
        if score > best:
            best = score
            torch.save(net.state_dict(), a.out)
        print(f'{step} {(time.time()-start)/60:.1f} min | planned process: tol0 {clean[0]:.3f} tol1 {clean[1]:.3f}'
              f' | perturbed: tol0 {rough[0]:.3f} tol1 {rough[1]:.3f}', flush=True)
        net.train()
    if x >= 1:
        break
    for g in opt.param_groups:
        g['lr'] = 1e-3 * min(1, step / 500) * (0.5 * (1 + math.cos(math.pi * min(1, x))) + 0.01)
    contrast = 5 + 15 * min(1, x / 0.6)
    t, p = random_layouts(B, dev), random_process(B, dev)
    tol = torch.rand(B, device=dev) * (torch.rand(B, device=dev) < 0.7)      # 30 % of the layouts: no tolerance
    tol = torch.where(torch.rand(B, device=dev) < 0.3, torch.ones_like(tol), tol)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        d = net(t, p, tol)
    q = perturb(p.repeat_interleave(M, 0), tol.repeat_interleave(M))
    e = expose(d.float().repeat_interleave(M, 0), q)
    tt = t.repeat_interleave(M, 0)
    loss = iou_loss(e, tt, contrast).mean() + 0.002 * d.mean()
    if step < 1500:                                                         # start: exposure error, always has a gradient
        loss = loss + ((e - 1.3 * tt) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
