"""Small 1D CNN on the approach branch, trained on simulated curves. Two outputs, each with its own uncertainty (Gaussian head):
the start of the attraction (t_on) and first touch, the gap closes (t_touch), as sample indices."""
import os, numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3)))
L = 307; NT = 2

def prep(x, z):
    """channels: x minus its mean on the baseline window, / 20 nm; calibrated tip height z minus its first sample, / 100 nm; time coordinate."""
    x = x[:, :L]; z = z[:, :L]; mu = x[:, 40:130].mean(1, keepdims=True)
    t = np.linspace(-1, 1, L, dtype=np.float32)[None].repeat(len(x), 0)
    return np.stack([(x - mu) / 20.0, (z - z[:, :1]) / 100.0, t], 1).astype(np.float32)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o, s): return nn.Sequential(nn.Conv1d(i, o, 7, s, 3), nn.BatchNorm1d(o), nn.ReLU())
        self.f = nn.Sequential(blk(3, 24, 1), blk(24, 32, 2), blk(32, 48, 2), blk(48, 64, 2), blk(64, 64, 2))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(64 * 20, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 2 * NT))
    def forward(self, z): return self.h(self.f(z))

TC0, TCS = 225.0, 60.0

def train(X, y, Xv, yv, epochs=25, seed=0, log=print):
    """y, yv: (n, 2) = (t_on, t_touch)"""
    torch.manual_seed(seed); net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(X) // 256 + 1))
    Xt, yt = torch.tensor(X), torch.tensor((y - TC0) / TCS, dtype=torch.float32)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]; o = net(Xt[b]); mu, ls = o[:, :NT], o[:, NT:].clamp(-6, 3)
            loss = (0.5 * torch.exp(-2 * ls) * (mu - yt[b]) ** 2 + ls).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            m, _ = predict(net, Xv); log('  epoch', ep + 1, 'val MAE samples (onset, touch)', np.abs(m - yv).mean(0).round(2))
    return net

def predict(net, X, bs=2048):
    """returns mean (n,2) and sigma (n,2) in samples"""
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(net(torch.tensor(X[i:i + bs])).numpy())
    o = np.concatenate(out); return o[:, :NT] * TCS + TC0, np.exp(np.clip(o[:, NT:], -6, 3)) * TCS

def ensemble(nets, X):
    """mean prediction, total sigma (head and ensemble spread combined) for both targets"""
    pr = [predict(n, X) for n in nets]; mu = np.mean([a for a, _ in pr], 0)
    var = np.mean([b ** 2 for _, b in pr], 0) + np.var([a for a, _ in pr], 0); return mu, np.sqrt(var)
