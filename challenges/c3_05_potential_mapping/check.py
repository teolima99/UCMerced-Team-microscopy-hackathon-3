"""Checks: (1) our loop gives the first version's numbers when it stops at his 120 targets; (2) serving the maps from memory changes nothing;
(3) the frequency shift of the random surfaces agrees with a direct numerical integral of the force."""
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from surfaces import AMP, EV_A2_TO_N_M, F0, K, Surface, simulator, write_h5
from policies import posterior_at, run
from benchmark import create_fixture, synthetic_truth
from reconstruct import grid

with tempfile.TemporaryDirectory() as d:
    f = create_fixture(Path(d) / "case0.h5", 0)
    import h5py
    with h5py.File(f) as h:
        mem = {c: h[c][:] for c in ("Current", "FrequencyShift")}
    noise = dict(noise_f=.10, noise_phase=.001, noise_amp=.04, noise_log_i=.025, model_sigma=.25)
    for policy, first_version_mev, first_version_s in (("adaptive", 37.5837, 8.18447), ("spacefill", 14.7997, 9.76817)):
        for arrays in (None, mem):
            with simulator(f, arrays) as sim:
                b = sim.get_bounds()
                basis, acq = run(sim, policy, None, 123, 6, 13, noise=noise, max_targets=120, reserve=20)
                post, n = posterior_at(basis, acq)
                t = sim.elapsed_time_s
            p, _ = grid(b, 31, np.array([0, .3, .7, 1.4, 3, 6]))
            e = 1e3 * np.sqrt(np.mean((basis.energy(p) @ post.mu - synthetic_truth(p, 0)["total"]) ** 2))
            print(f"{policy:10s} {'memory' if arrays else 'file':7s} {n} targets {t:.5f} s, total energy error {e:.4f} meV (first version {first_version_mev}, {first_version_s} s)")

for fam in ("exp", "morse"):
    s = Surface(3, fam)
    for q in ([8., 9., .3], [12., 5., 2.]):
        U = lambda z: s.values([[q[0], q[1], z]])["total"][0]
        F = lambda z: -(U(z + 1e-4) - U(z - 1e-4)) / 2e-4 * EV_A2_TO_N_M
        num = -F0 / (np.pi * K * AMP) * quad(lambda a: F(q[2] + AMP * np.cos(a)) * np.cos(a), 0, np.pi, epsabs=1e-6)[0]
        print(fam, q, "frequency shift", round(s.values([q])["df"][0], 5), "integral", round(num, 5))
for fam in ("exp", "morse"):
    for seed in range(5):
        v = Surface(seed, fam).values(grid(dict(x=(0, 20), y=(0, 20)), 31, np.array([0., 1.4]))[0])
        print(fam, seed, {k: (round(float(a.reshape(-1, 2)[:, 0].min()), 2), round(float(a.reshape(-1, 2)[:, 0].max()), 2)) for k, a in v.items()})
