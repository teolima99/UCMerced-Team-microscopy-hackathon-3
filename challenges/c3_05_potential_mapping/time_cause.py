"""Why does the total energy not converge with time? The same 300 s of evenly spread points, fitted in several ways.

Decay lengths:  assumed, or the true ones of the surface (only the exponential family has exact lengths).
Frequencies:    measured (readout noise, feedback corrected), or exact (no noise, no feedback), or exact plus white noise of the same size.
Development surfaces 0-4, 12 functions per axis. None of this is possible in an experiment: it is a diagnosis, not a method.
"""
import numpy as np

from surfaces import EV_A2_TO_N_M, F0, K, Surface
from time_curve import HEIGHTS, WT, acquisitions, errors
from reconstruct import EnergyBasis, Posterior, grid

T = 300.
p, _ = grid(dict(x=(0, 20), y=(0, 20)), 31, HEIGHTS)
out, size = {}, []
for sid in range(5):
    surf = Surface(sid, "exp")
    truth = surf.values(p)
    for _, t, acq, b, md in acquisitions(sid, "exp", ("spacefill",), (T,)):
        obs = [o for o in acq.obs if o["valid"]]
        loc = np.array([o["locations"] for o in obs])
        y, s = np.array([o["corrected_df_hz"] for o in obs]), np.array([o["sigma_hz"] for o in obs])
        exact = surf.values(loc.reshape(-1, 3))["df"].reshape(-1, 3) @ WT
        d, z = y - exact, loc[:, 1, 2]
        size.append([d.mean(), d.std(), d[z < 1].mean(), d[z < 1].std(), d[z > 5].mean(), d[z > 5].std()])
        white = exact + np.random.default_rng(sid).normal(0, d.std(), len(d))
        for lengths, kw in (("assumed", {}), ("true", dict(apex_lengths=surf.len[:2], bulk_lengths=surf.len[2:]))):
            B = EnergyBasis(b, md["resonance_frequency"], md["oscillation_amplitude"], 1800., 12, **kw)
            A = np.einsum("j,ijk->ik", WT, B.frequency(loc.reshape(-1, 3)).reshape(len(obs), 3, -1)) / s[:, None]
            C = np.linalg.inv(np.eye(B.n) + A.T @ A)
            for data, v in (("measured", y), ("exact", exact), ("exact + noise", white)):
                mu = C @ (A.T @ (v / s))
                r = [errors(B.energy(p, q) @ mu - truth[q]) for q in ("total", "apex")]
                out.setdefault((lengths, data), []).append([r[0]["contrast"], r[1]["contrast"], r[0]["rms"], r[1]["rms"]])
print(f"{T} s, mean over 5 surfaces (meV)            contrast error: total, apex | error with the mean level: total, apex")
for (a, c), v in out.items():
    print(f"  decay lengths {a:8s} frequencies {c:14s}", np.round(np.mean(v, 0), 1))
print("measured minus exact frequency (Hz), mean and spread: all, below 1 A, above 5 A:", np.round(np.mean(size, 0), 4))
for L in (.5, 1.2, 4., 9.):
    print(f"frequency shift of 10 meV of energy with decay length {L} A: {F0 / (2 * K) * EV_A2_TO_N_M * .010 / L ** 2:.3f} Hz")
