"""Simulated WaveMode curves with known contact points (1.15). Lengths nm, forces nN, k in N/m (= nN/nm), time in samples (3 MS/s).
The cantilever is a damped point mass driven so that its free motion is the calibrated free position P(t) = a * fw(theta - phi)
(see ../c1_13_force_segmentation/forcelib/calib.py); the tip-sample force acts on it:   m z'' + c z' + k (z - P) = F(z - z_s) + drive terms.
Because the motion is integrated in time (not solved as an equilibrium), the attraction may be steeper than the spring (A/lam > k):
the tip then JUMPS into contact, and on a soft sample goes on into it; it rings, and on the way back sticks until pull-off, whose ringing is
still there at the next approach.
Force law, gap s = z - z_s:
  approach, s > 0:   F = -A exp(-s/lam)                         (long-range attraction)
  in contact:        F = -A_ret + (4/3) E* sqrt(R) h^1.5 - damping,  h = -s   (DMT with a larger adhesion once contact is made; Kelvin-Voigt damping)
  the contact is kept until the gap exceeds h_j (0 = DMT pull-off at the surface, > 0 = a neck at constant force, JKR-like);
  after that the neck force dies out over lam_r (a sudden release would ring three times more than the real curves do).
Two true points per curve: t_on = the attraction reaches 10 % of A (start of the attraction), t_touch = the gap closes (FIRST TOUCH, the contact point
of this study). The end of the jump (deflection at its lowest) comes later: end_of_jump() below. True contact height = z_s (the undeformed surface).
Other laws, never used for training, to test what happens when the assumptions are wrong (p['law']): 'vdw' attraction A / (1 + s / (2 lam))^2;
'cone' contact force ~ h^2 with the same force at h = 10 nm; 'noextra' no additional adhesion after contact (Aret = A, no neck)."""
import numpy as np
NP = 612; L = 307; NH = 10; SUB = 16

BANDS = dict(E=(0.03, 0.2), lam=(4.0, 6.0))      # held out of training (test curves have E and lam inside these bands)
RANGE = dict(E=(0.002, 6.0), lam=(1.0, 10.0))    # E* in GPa: from a rubbery matrix (MPa) to a glassy polymer


def _loguni(rng, lo, hi, n): return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def draw_params(rng, n, split):
    """split: 'train' (E and lam outside the held-out bands), 'test' (both inside), 'all'"""
    def draw(name, log):
        lo, hi = RANGE[name]; b0, b1 = BANDS[name]; out = np.empty(n); todo = np.arange(n)
        while len(todo):
            v = _loguni(rng, lo, hi, len(todo)) if log else rng.uniform(lo, hi, len(todo)); inb = (v > b0) & (v < b1)
            ok = {'train': ~inb, 'test': inb, 'all': np.ones(len(todo), bool)}[split]; out[todo[ok]] = v[ok]; todo = todo[~ok]
        return out
    p = dict(E=draw('E', True), lam=draw('lam', False))
    p['R'] = _loguni(rng, 10, 100, n)
    p['A'] = np.where(rng.random(n) < 0.15, 0.0, rng.uniform(0.3, 8.0, n))     # nN; A/lam goes from below k to 25 times k
    p['Aret'] = p['A'] + rng.uniform(0, 15, n)                                  # adhesion on the way back (pull-off force)
    p['hj'] = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0, 15, n))         # neck length at pull-off
    p['tand'] = _loguni(rng, 0.02, 0.5, n)                                      # loss tangent of the contact at the drive frequency
    p['lamr'] = _loguni(rng, 15, 150, n)                                          # decay length of the neck force after pull-off
    p['D'] = rng.uniform(10, 120, n)                                            # how far below the surface the free wave would go
    p['k'] = rng.uniform(0.28, 0.34, n); p['Pring'] = rng.uniform(37, 40, n); p['Q'] = rng.uniform(8, 20, n)   # Q near the surface, from the decay of the real ringing
    p['a'] = rng.uniform(1.0, 1.2, n); p['phi'] = rng.uniform(-6, 0, n)         # true height calibration (amplitude factor, phase in deg)
    p['a_est'] = p['a'] * (1 + 0.015 * rng.normal(size=n)); p['phi_est'] = p['phi'] + 0.5 * rng.normal(size=n)   # what the analysis knows
    p['b1'] = rng.uniform(-0.05, 0.05, n); p['b0'] = rng.uniform(-10, 10, n)    # baseline tilt (nm/sample) and offset left in x
    p['sig'] = _loguni(rng, 0.1, 0.6, n); p['file'] = rng.integers(0, 7, n)
    return p


def free_position(fws, file, a, phi, n_out=NP, kc=None, m=None, c=None):
    """P = a fw(theta - phi) from the first NH harmonics, at n_out points per period. With kc, m, c also the force that makes P the free motion."""
    F = np.fft.rfft(fws, axis=1)[file, :NH + 1]; h = np.arange(NH + 1)[None]
    G = F * a[:, None] * np.exp(-1j * h * np.radians(phi)[:, None]); pad = np.zeros((len(G), n_out // 2 + 1), complex); pad[:, :NH + 1] = G
    P = np.fft.irfft(pad, n_out, axis=1) * (n_out / NP)
    if kc is None: return P
    w = h * 2 * np.pi / NP; pad[:, :NH + 1] = G * (kc[:, None] - m[:, None] * w ** 2 + 1j * c[:, None] * w)
    return P, np.fft.irfft(pad, n_out, axis=1) * (n_out / NP)


def _run(p, fws):
    n = len(p['k']); k = p['k']; w0 = 2 * np.pi / p['Pring']; m = k / w0 ** 2; c = k / (w0 * p['Q'])
    P, drive = free_position(fws, p['file'], p['a'], p['phi'], NP * SUB, k, m, c)
    zs = P.min(1) + p['D']; ch = (4.0 / 3.0) * p['E'] * np.sqrt(p['R']); tv = p['tand'] * NP / (2 * np.pi)   # damping time, samples
    dt = 1.0 / SUB; i0 = 150 * SUB; z = P[:, i0].copy(); v = (P[:, i0 + 1] - P[:, i0 - 1]) / (2 * dt)
    stuck = np.zeros(n, bool); rel = np.zeros(n, bool); zrec = np.empty((n, NP)); Frec = np.empty((n, NP)); t_touch = np.full(n, np.nan); t_on = np.full(n, np.nan); ever_free = np.zeros(n, bool)
    lam = p['lam']; A = p['A']; Ar = p['Aret']; hj = p['hj']; law = p.get('law', 'exp'); Ftot = np.empty((n, NP))
    if law == 'noextra': Ar = A; hj = np.zeros(n)
    for step in range(i0, 2 * NP * SUB):
        j = step % (NP * SUB); second = step >= NP * SUB
        if j == 0: rel[:] = False
        s = z - zs; was = stuck; stuck = (stuck | (s <= 0)) & (s <= hj); rel |= was & ~stuck; h = -s
        hp = np.maximum(h, 0.0); Fc = -Ar + (ch * hp ** 1.5 if law != 'cone' else ch * hp ** 2 / 10 ** 0.5); cd = 2 * p['E'] * np.sqrt(p['R'] * (hp + 0.05)) * tv
        Ff = -A * (np.exp(-np.maximum(s, 0) / lam) if law != 'vdw' else (1 + np.maximum(s, 0) / (2 * lam)) ** -2.0); Fr = np.where(rel, -Ar * np.exp(-np.maximum(s - hj, 0) / p['lamr']), 0.0)
        F = np.where(stuck, Fc, np.minimum(Ff, Fr)); cd = np.where(stuck, cd, 0.0)
        if second:
            if j % SUB == 0: zrec[:, j // SUB] = z; Frec[:, j // SUB] = F; Ftot[:, j // SUB] = F - cd * v      # Ftot: with the drag of the contact
            if j == 0: ever_free = ~stuck
            new = stuck & np.isnan(t_touch) & ever_free; t_touch[new] = j / SUB
            on = (~stuck) & np.isnan(t_on) & np.isnan(t_touch) & (Ff < -0.1 * A) & (A > 0); t_on[on] = j / SUB
        v = (v + dt * (drive[:, j] + F - k * z) / m) / (1 + dt * (c + cd) / m); z = z + dt * v
    t_on = np.where(np.isnan(t_on), t_touch, t_on)
    return P[:, ::SUB], zrec, Frec, zs, t_on, t_touch, ever_free, Ftot


def end_of_jump(zclean, P, t_touch):
    """noise-free end of the jump: first sample after first touch where the deflection (tip height minus free position) stops falling"""
    d = np.diff(zclean - P, axis=1); i = np.ceil(t_touch).astype(int); return np.array([k + np.argmax(d[q, k:] > 0) for q, k in enumerate(i)], float)


def simulate(rng, n, split, fws, chunk=4000, law='exp'):
    """fws: (7, 612) raw free waves in nm. Returns a dict: x (n,612) observed deflection minus free wave, fw (raw free wave), Pest (calibrated position
    with the calibration the analysis knows), zclean (true tip height, no noise), P (true free position), Fclean and Ftot (true force without and with drag), zs, t_on, t_touch (sample index), params p. Curves that never touch, never
    let go, touch outside samples 120-300, or are unlike the real curves (peak deflection above 65 nm, ringing before contact above 7 nm rms;
    the real maps have 10-60 nm and 1-5 nm) are redrawn."""
    out = {}; got = 0
    while got < n:
        nn = min(chunk, max(int((n - got) * 1.3) + 50, 200)); p = draw_params(rng, nn, split)
        P, z, F, zs, t_on, t_touch, free, Ftot = _run(dict(p, law=law), fws)
        ok = free & np.isfinite(t_touch) & (t_touch > 120) & (t_touch < 300) & np.isfinite(z).all(1)
        t = np.arange(NP)[None]
        x = (z - P) + p['b0'][:, None] + p['b1'][:, None] * (t - 100.0) + rng.normal(size=z.shape) * p['sig'][:, None]
        Pest = free_position(fws, p['file'], p['a_est'], p['phi_est'])
        zx = z - P; ok &= (zx[:, 200:400].max(1) < 65) & (zx[:, 40:130].std(1) < 7)
        d = dict(x=x, fw=fws[p['file']], Pest=Pest, zclean=z, P=P, Fclean=F, Ftot=Ftot, zs=zs, t_on=t_on, t_touch=t_touch)
        for k_, v in d.items(): out.setdefault(k_, []).append(v[ok].astype(np.float32))
        for k_, v in p.items(): out.setdefault('p_' + k_, []).append(v[ok])
        got += int(ok.sum())
    out = {k_: np.concatenate(v)[:n] for k_, v in out.items()}
    out['p'] = {k_[2:]: out.pop(k_) for k_ in [q for q in out if q.startswith('p_')]}
    return out
