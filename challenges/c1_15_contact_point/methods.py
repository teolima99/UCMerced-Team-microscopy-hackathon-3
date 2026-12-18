"""Contact-point estimators. Input: x (n,T) deflection minus free wave (nm) and z (n,T) tip height (nm) on the calibrated axis (z = P + x).
Approach-branch estimators use the first L samples and return a sample index; retract-branch estimators (Nanosurf's route) need the
full period and return a HEIGHT (nm), because their point lies on the way back. Which physical point each one aims at:
  dynamic_fit, hertz_fit       FIRST TOUCH (the gap closes; zero indentation): the contact point of this study
  fastest                      fastest fall of the deflection (Morozov 2024), meant as a marker of first touch
  dip_onset                    start of the attraction
  dip_min                      end of the jump: on a soft sample the tip is already inside
  threshold                    force back to zero after the jump
  retract_dmt                  surface height of a contact model, on the way back
  retract_zero                 zero force on the way back (Nanosurf's analysis script)
  retract_adhmin               adhesion minimum = pull-off (the script's alternative)"""
import numpy as np
L = 307
WIN = (40, 130)

def _smooth(x, w):
    k = np.ones(w, np.float32) / w; pad = np.pad(x, ((0, 0), (w // 2, w // 2)), mode='edge')
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=1); return (c[:, w:] - c[:, :-w]) / w

def baseline(x):
    a, b = WIN; t = np.arange(a, b, dtype=np.float32); tc = t - t.mean(); seg = x[:, a:b]
    mu = seg.mean(1); sl = (seg * tc).sum(1) / (tc ** 2).sum(); res = seg - mu[:, None] - sl[:, None] * tc[None]
    return mu, sl, t.mean(), res.std(1)

def flat(x, w=5):
    """x minus its linear baseline (window WIN), smoothed over w samples; and the rms of the baseline residual (it contains the ringing)."""
    mu, sl, tm, sd = baseline(x); t = np.arange(x.shape[1], dtype=np.float32)
    return _smooth(x - mu[:, None] - sl[:, None] * (t[None] - tm), w), sd

def threshold(x, d=None, nsig=3.0, minnm=1.0):
    """first sample (after 135) above nsig * baseline rms for 3 samples in a row."""
    xc, sd = flat(x[:, :L]); thr = np.maximum(nsig * sd, minnm)[:, None]
    ab = xc[:, 135:] > thr; ok = ab[:, :-2] & ab[:, 1:-1] & ab[:, 2:]
    has = ok.any(1); i = ok.argmax(1) + 135
    return np.where(has, i, L - 1).astype(np.float32)

def _rise(x, nsig):
    """index of the repulsive rise (threshold) and the flattened curve"""
    xc, sd = flat(x[:, :L]); return threshold(x, nsig=nsig).astype(int), xc, sd

def dip_min(x, d=None, nsig=3.0, look=40):
    """deepest point of the attractive dip in the `look` samples before the repulsive rise: the end of the jump."""
    ir, xc, sd = _rise(x, nsig); idx = np.arange(L)[None]
    w = (idx <= ir[:, None]) & (idx >= ir[:, None] - look); return np.where(w, xc, np.inf).argmin(1).astype(np.float32)

def dip_onset(x, d=None, nsig=3.0, look=40, frac=0.25):
    """start of the attraction: going back from the dip minimum, the last sample where the curve is still above a quarter of the dip depth
    (not lower than nsig * baseline rms). Equal to dip_min when there is no dip."""
    ir, xc, sd = _rise(x, nsig); im = dip_min(x, nsig=nsig, look=look).astype(int); n = len(x); idx = np.arange(L)[None]
    depth = -xc[np.arange(n), im]; lev = -np.maximum(frac * depth, nsig * sd)
    before = (idx < im[:, None]) & (idx >= im[:, None] - look) & (xc > lev[:, None])
    last = np.where(before, idx, -1).max(1)
    return np.where((depth > nsig * sd) & (last >= 0), last, im).astype(np.float32)

def fastest(x, d=None, nsig=3.0, look=40, w=3):
    """fastest fall of the deflection in the `look` samples before the repulsive rise (Morozov 2024 proposes it as the contact on soft samples)."""
    ir, _, _ = _rise(x, nsig); xs = _smooth(x[:, :L], w); v = np.full_like(xs, np.inf); v[:, 1:-1] = xs[:, 2:] - xs[:, :-2]; i = np.arange(L)[None]
    return np.where((i <= ir[:, None]) & (i >= ir[:, None] - look), v, np.inf).argmin(1).astype(np.float32)

PRING, QRING = 38.5, 15.0        # free ringing of this lever: period in samples and quality factor, as ringing() finds them in all 7 maps (77.8 kHz in the files)

def ringing(x, free, near=PRING):
    """period (samples) and quality factor of the lever from the curves before the contact (samples 30-160): damped oscillation + offset + tilt + background linear in
    the height, the pair with the lowest residual over all the curves. near = expected period. Also returns that residual (nm, rms)."""
    t = np.arange(130.0); fr = np.broadcast_to(free, x.shape)[0, 30:160] / 100.0; y = x[:, 30:160].astype(float); best = None
    for P in near * np.linspace(0.95, 1.05, 21):
        for Q in (6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100):
            w = 2 * np.pi / P; g = np.exp(-w / (2 * Q) * t); q = np.linalg.qr(np.stack([np.ones(130), t / 100, fr, g * np.cos(w * t), g * np.sin(w * t)], 1))[0]; e = np.median(((y - (y @ q) @ q.T) ** 2).mean(1))
            if best is None or e < best[0]: best = (e, float(P), float(Q))
    return best[1], best[2], float(np.sqrt(best[0]))

def _lever(T, PRING, QRING, sub=8):
    """matrix H: deflection caused by a tip force (in units of force / k) for a damped point mass; force linear between samples"""
    w0 = 2 * np.pi / PRING; g = w0 / (2 * QRING); wd = np.sqrt(w0 ** 2 - g ** 2); u = (np.arange(T * sub) + 0.5) / sub; H = np.zeros((T, T))
    imp = (w0 ** 2 / wd * np.exp(-g * u) * np.sin(wd * u) / sub).reshape(T, sub); fr = (np.arange(sub) + 0.5) / sub; now = (imp * (1 - fr)).sum(1); before = (imp * fr).sum(1)
    for lag in range(T):
        i = np.arange(lag, T); H[i, i - lag] += now[lag]; i = i[1:]; H[i, i - lag - 1] += before[lag]
    t = np.arange(T); return H, np.stack([np.ones(T), (t - 100) / 100.0, np.exp(-g * t) * np.cos(wd * t), np.exp(-g * t) * np.sin(wd * t)], 1)

def dynamic_fit(x, d, nsig=None, lams=(1.5, 3.0, 5.0, 8.0), step=False, height=True, power=1.5, ring=(PRING, QRING), coarse=4, chunk=250, at=None, hertz=False, start=40, end=L, quad=False):
    """First touch from a contact model that includes the motion of the lever; nothing is trained. The tip force is written as
        a1 exp(-gap / lam) + a2 h^1.5 + a3 sqrt(h) dh/dt        (attraction, constant once in contact; Hertz; drag of the contact; h = indentation)
    and passed through the equation of motion of the lever, so the jump and its ringing are part of the model and not a disturbance. Added: offset, tilt
    and the ringing left from the previous pull-off. For each candidate touch sample and lam this is a linear least-squares problem; the signs must be
    physical (a1 attractive, a2 repulsive, a3 against the motion); lowest residual wins. height=True adds a background linear in the height, as on the real curves; power=2 is a
    cone instead of a sphere; step=True adds extra adhesion once in contact.
    at = contact samples imposed from outside (no search). hertz=True also returns a2 in nm / nm^1.5 (modulus E* = a2 k / (4/3 sqrt(R)), free of inertia
    and drag) and the rms residual in nm. start, end = samples used; quad=True adds a background quadratic in the height (both only for stress.py)."""
    import torch
    a = start; T = end - a; D = torch.float64; H, fix = [torch.tensor(v, dtype=D) for v in _lever(T, *ring)]; zs = _smooth(d[:, :L], 5); free = (d - x)[:, a:end] / 100.0; out = np.empty(len(x), np.float32); a2 = np.empty(len(x)); res = np.empty(len(x)); nf = 4 + height + quad; tt = torch.arange(T)[None, None]
    def sse(xx, zz, cand, fx):
        s = zz[:, None, :] - torch.gather(zz, 1, cand - a)[:, :, None]; con = (tt >= (cand - a)[:, :, None]) & (s <= 0); h = torch.where(con, -s, torch.zeros_like(s))
        v = torch.gradient(zz, dim=1)[0][:, None, :]; own = [h ** power, torch.sqrt(h) * v] + ([con.to(D)] if step else []); own = torch.stack([u @ H.T for u in own], -1); best = None
        for lam in lams:
            at = torch.where(con, torch.ones_like(s), torch.exp(-torch.clamp(s, min=0) / lam)) @ H.T
            B = torch.cat([fx[:, None].expand(-1, s.shape[1], -1, -1), at[..., None], own], -1); G = torch.einsum('nktc,nktd->nkcd', B, B); r = torch.einsum('nktc,nt->nkc', B, xx)
            G = G + torch.diag_embed(torch.diagonal(G, dim1=-2, dim2=-1) * 1e-8 + 1e-9); c = torch.linalg.solve(G, r[..., None])[..., 0]
            e = (xx ** 2).sum(1)[:, None] - (c * r).sum(-1); e = e + 1e6 * ((c[..., nf + 1] <= 0) | (c[..., nf] > 0) | (c[..., nf + 2:] > 0).any(-1)); new = torch.stack([e, c[..., nf + 1]]); best = new if best is None else torch.where(new[0] < best[0], new, best)
        return best
    for s0 in range(0, len(x), chunk):
        xx, zz = [torch.tensor(np.asarray(q[s0:s0 + chunk, a:end]), dtype=D) for q in (x, zs)]; c = torch.arange(130, end - 4, coarse)[None].expand(len(xx), -1)
        fx = fix[None].expand(len(xx), -1, -1); fx = torch.cat([fx, torch.tensor(np.asarray(free[s0:s0 + chunk]), dtype=D)[..., None]], -1) if height else fx
        if quad: fx = torch.cat([fx, (fx[..., 4:5] - fx[..., 4:5].mean(1, keepdim=True)) ** 2], -1)
        if at is None: f = torch.clamp(torch.gather(c, 1, sse(xx, zz, c, fx)[0].argmin(1)[:, None]) + torch.arange(1 - coarse, coarse)[None], 130, end - 4)
        else: f = torch.tensor(np.clip(np.round(at[s0:s0 + chunk]), a, end - 4).astype(int))[:, None]
        e, q = sse(xx, zz, f, fx); j = e.argmin(1)[:, None]; out[s0:s0 + chunk] = torch.gather(f, 1, j)[:, 0].numpy(); a2[s0:s0 + chunk] = torch.gather(q, 1, j)[:, 0].numpy(); res[s0:s0 + chunk] = np.sqrt(np.maximum(torch.gather(e, 1, j)[:, 0].numpy(), 0) / T)
    return (out, a2, res) if hertz else out

FLOOR = 1.5        # samples: 68 % of the errors of dynamic_fit on simulated validation curves are below this when all the variants agree

def first_touch(x, d, ring=(PRING, QRING)):
    """the contact point of this study and its uncertainty (samples): dynamic_fit, and how far it moves when the model changes (no background in the height; a cone
    instead of a sphere), never below FLOOR. Also the Hertz coefficient and the rms residual."""
    t, a2, res = dynamic_fit(x, d, ring=ring, hertz=True); v = np.stack([t, dynamic_fit(x, d, ring=ring, height=False), dynamic_fit(x, d, ring=ring, power=2.0)])
    return t, np.hypot(FLOOR, np.abs(v - t).max(0)), a2, res

def hertz_fit(x, d, nsig=None, step=2, chunk=400):
    """classical fit on the approach: x = b0 + b1 t + C (zc - z)_+^1.5 , zc scanned over the tip heights; least squares for b0, b1, C; best SSE."""
    x = x[:, :L]; d = d[:, :L]
    n = len(x); a = 40; t = np.arange(a, x.shape[1], dtype=np.float64); tn = (t - 150) / 100.0
    cands = np.arange(130, x.shape[1] - 4, step); out = np.empty(n, np.float32)
    ds = _smooth(d, 5)
    for s0 in range(0, n, chunk):
        xx = x[s0:s0 + chunk, a:].astype(np.float64); dd = d[s0:s0 + chunk, a:].astype(np.float64); zc = ds[s0:s0 + chunk][:, cands].astype(np.float64)
        u = np.maximum(zc[:, :, None] - dd[:, None, :], 0) ** 1.5          # (n,K,T)
        one = np.ones_like(u); tt = np.broadcast_to(tn[None, None], u.shape)
        B = np.stack([one, tt, u], -1)                                       # (n,K,T,3)
        G = np.einsum('nktc,nktd->nkcd', B, B) + 1e-9 * np.eye(3); r = np.einsum('nktc,nt->nkc', B, xx)
        co = np.linalg.solve(G, r[..., None])[..., 0]
        sse = (xx ** 2).sum(1)[:, None] - (co * r).sum(-1)
        sse = np.where(co[..., 2] > 0, sse, np.inf)
        j = sse.argmin(1); out[s0:s0 + chunk] = cands[j]
    return out

# ---------------- retract branch (full period needed) ----------------
def _retract(x):
    """flattened curve, index of the force peak, index of the adhesion minimum after it"""
    mu, sl, tm, sd = baseline(x); t = np.arange(x.shape[1], dtype=np.float32); xc = _smooth(x - mu[:, None] - sl[:, None] * (t[None] - tm), 5)
    ip = xc[:, 200:400].argmax(1) + 200; idx = np.arange(x.shape[1])[None]
    io = np.where(idx > ip[:, None], xc, np.inf).argmin(1); return xc, ip, io

def _height(z, i):
    zs = _smooth(z, 5); return zs[np.arange(len(z)), np.clip(i, 0, z.shape[1] - 1)]

def retract_zero(x, z):
    """Nanosurf script: first sample after the force peak where the force is back to zero; returns the tip height there."""
    xc, ip, io = _retract(x); idx = np.arange(x.shape[1])[None]
    neg = (idx > ip[:, None]) & (xc <= 0); i = np.where(neg.any(1), neg.argmax(1), io); return _height(z, i).astype(np.float32), i

def retract_adhmin(x, z):
    """tip height at the adhesion minimum (pull-off)."""
    xc, ip, io = _retract(x); return _height(z, io).astype(np.float32), io

def retract_dmt(x, z, ncand=60):
    """DMT fit on the way back (paper Eq. 6): x = -x_adh + C (z0 - z)_+^1.5 between the force peak and the adhesion minimum,
    x_adh = measured adhesion, z0 scanned from the height at the peak to 30 nm above the height at pull-off; returns z0."""
    xc, ip, io = _retract(x); n, T = x.shape; idx = np.arange(T)[None]; zsm = _smooth(z, 5)
    w = ((idx >= ip[:, None]) & (idx <= io[:, None])).astype(np.float64); xadh = -xc[np.arange(n), io]
    zlo = zsm[np.arange(n), ip]; zhi = zsm[np.arange(n), io] + 30.0; y = (xc + xadh[:, None]) * w
    best = np.full(n, np.inf); z0b = np.full(n, np.nan)
    for q in np.linspace(0.02, 1.0, ncand):
        z0 = zlo + q * (zhi - zlo); u = np.maximum(z0[:, None] - zsm, 0) ** 1.5 * w
        C = (u * y).sum(1) / np.maximum((u * u).sum(1), 1e-9); sse = ((y - C[:, None] * u) ** 2).sum(1); sse = np.where(C > 0, sse, np.inf)
        better = sse < best; best = np.where(better, sse, best); z0b = np.where(better, z0, z0b)
    return z0b.astype(np.float32), io

APPROACH = {'dynamic_fit': dynamic_fit, 'hertz_fit': hertz_fit, 'fastest': fastest, 'dip_onset': dip_onset, 'dip_min': dip_min, 'threshold': threshold}
RETRACT = {'retract_zero': retract_zero, 'retract_adhmin': retract_adhmin, 'retract_dmt': retract_dmt}
