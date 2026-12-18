"""What the apex/bulk split can claim: test surfaces, space-filling points, 16.5 s, refitted with other assumed decay lengths."""
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from surfaces import Surface, simulator, write_h5
from policies import posterior_at, run
from reconstruct import EnergyBasis, grid

LENGTHS = {"default (0.48, 1.15 | 4, 9)": ((.48, 1.15), (4., 9.)), "shorter (0.40, 0.90 | 3, 7)": ((.40, .90), (3., 7.)),
           "longer (0.65, 1.65 | 5, 12)": ((.65, 1.65), (5., 12.))}
Z = np.array([0., 1.4, 3.])


def job(a):
    fam, sid, centers = a
    s = Surface(sid, fam)
    with tempfile.TemporaryDirectory() as d:
        arr = write_h5(Path(d) / "s.h5", s)
        with simulator(Path(d) / "s.h5", arr) as sim:
            basis, acq = run(sim, "spacefill", 16.5, 1000 * sid, centers)
            b = sim.get_bounds()
    p, _ = grid(b, 31, Z)
    t = s.values(p)
    out = {}
    for name, (la, lb) in LENGTHS.items():
        bb = EnergyBasis(b, basis.f0, basis.A * 100, basis.k, centers, la, lb)
        for o in acq.obs:
            o["row"] = np.array([1, 4, 1]) / 6 @ bb.frequency(o["locations"])
        post, _ = posterior_at(bb, acq)
        resid = np.array([o["row"] @ post.mu - o["corrected_df_hz"] for o in acq.obs])
        r = [np.sqrt(np.mean(resid ** 2))]
        for c in ("total", "apex", "bulk"):
            m, q = (bb.energy(p, c) @ post.mu).reshape(-1, 3), t[c].reshape(-1, 3)
            r += [*(1e3 * (m - q).mean(0)), *(1e3 * np.sqrt(np.mean(((m - m.mean(0)) - (q - q.mean(0))) ** 2, 0))), *(1e3 * q.mean(0)), *(1e3 * q.std(0))]
        out[name] = r
    return fam, out


if __name__ == "__main__":
    import json
    from surfaces import HERE
    centers = json.loads((HERE / "settings.json").read_text())["centers"]
    with Pool(4) as pool:
        res = pool.map(job, [(f, i, centers) for f in ("exp", "morse") for i in range(100, 120)])
    for fam in ("exp", "morse"):
        for name in LENGTHS:
            a = np.array([o[name] for f, o in res if f == fam])
            print(f"\n{fam}, {name}: frequency residual at the measured points {a[:, 0].mean():.3f} Hz; columns z = 0, 1.4, 3 A, meV")
            for k, c in enumerate(("total", "apex", "bulk")):
                v = a[:, 1 + 12 * k:13 + 12 * k].reshape(-1, 4, 3)
                f = lambda x: " ".join(f"{q:7.1f}" for q in x)
                print(f"  {c:5s} plane mean: error mean {f(v[:, 0].mean(0))}, rms {f(np.sqrt((v[:, 0] ** 2).mean(0)))}, truth {f(v[:, 2].mean(0))}"
                      f" | lateral contrast: rms error {f(np.sqrt((v[:, 1] ** 2).mean(0)))}, truth {f(np.sqrt((v[:, 3] ** 2).mean(0)))}")
    print("SEPARATION DONE")
