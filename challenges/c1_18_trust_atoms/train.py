"""python train.py STEPS WORKERS: trains on endless random scenes (scenes.py)."""
import sys, time
import numpy as np
import torch
import torch.nn.functional as F
from net import Net
from scenes import N, measure, normalise, scene


class Scenes(torch.utils.data.IterableDataset):
    def __iter__(self):
        w = torch.utils.data.get_worker_info(); r = np.random.default_rng([7, w.id if w else 0])
        g = np.arange(N, dtype=np.float32)
        while True:
            C, I, dose = scene(r); x, lo, hi = normalise(measure(I, dose, r)); clean = ((I - lo) / (hi - lo)).astype(np.float32)
            heat, off, near = np.zeros((N, N), np.float32), np.zeros((2, N, N), np.float32), np.full((N, N), 99., np.float32)
            for cx, cy in C[:, :2]:
                j0, j1, i0, i1 = max(int(cx) - 4, 0), int(cx) + 6, max(int(cy) - 4, 0), int(cy) + 6
                dx, dy = cx - g[None, j0:j1], cy - g[i0:i1, None]; d = dx ** 2 + dy ** 2; s = np.s_[i0:i1, j0:j1]
                b = d < near[s]; near[s] = np.where(b, d, near[s]); dx, dy = np.broadcast_to(dx, b.shape), np.broadcast_to(dy, b.shape)
                off[0][s] = np.where(b, dx, off[0][s]); off[1][s] = np.where(b, dy, off[1][s])
            yield x[None], np.exp(-near / 2), off, (near < 2.3).astype(np.float32), clean


def loss_of(p, heat, off, m, clean):
    q = torch.sigmoid(p[:, 0]); bce = F.binary_cross_entropy_with_logits(p[:, 0], heat, reduction="none"); det = (bce * (.05 + (q - heat).abs() ** 1.)).mean() * 40
    e = ((p[:, 1:3] - off) ** 2).sum(1).add(1e-6).sqrt(); ls = p[:, 3].clamp(-4, 2); k = m.sum() + 1
    pos = ((e * torch.exp(-ls) + 2 * ls) * m).sum() / k
    den = F.smooth_l1_loss(p[:, 4], clean, beta=.1)
    return det + .2 * pos + 3 * den, (det.item(), ((e * m).sum() / k).item(), den.item())


if __name__ == "__main__":
    steps, workers = int(sys.argv[1]), int(sys.argv[2]); torch.manual_seed(0); torch.set_num_threads(12)
    it = iter(torch.utils.data.DataLoader(Scenes(), 16, num_workers=workers, prefetch_factor=8)); net = Net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.1); t0, log = time.time(), []
    for k in range(1, steps + 1):
        x, *t = next(it); l, parts = loss_of(net(x.to(memory_format=torch.channels_last)), *t); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); log.append(parts)
        if k % 500 == 0: print(k, f"{time.time()-t0:.0f}s det %.3f position error px %.3f clean %.4f" % tuple(np.mean(log[-300:], 0)), flush=True); torch.save(net.state_dict(), "../../outputs/1.18/net.pt")
    print("TRAINED")
