"""Random tip-sample potentials with known energy, and a fast way to feed any map to the TipVoxel simulator.

Two families, so that the truth does not always have the form that the reconstruction assumes:
  'exp'    as in the first version's two surfaces (sums of exponentials in z), but with random features, strengths and decay lengths;
  'morse'  apex: one Morse bond per surface feature, each with its own depth, decay and height;
           bulk: sphere-plane van der Waals attraction, a power law that the exponential basis cannot represent exactly.
Units: Angstrom, eV, Hz. 'apex' and 'bulk' are known separately only because we built the surface.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.special import i1

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE / "first_version"), str(ROOT / "ext/TipVoxel")]
from reconstruct import EV_A2_TO_N_M, K_REF  # noqa: E402

F0, AMP, K = 28520.0, 0.40, K_REF
NODES = np.cos((np.arange(1, 25) - 0.5) * np.pi / 24)  # Gauss-Chebyshev nodes for the average over one oscillation


class Surface:
    def __init__(self, seed, family):
        r = np.random.default_rng([seed, {"exp": 0, "morse": 1}[family]])
        self.family = family
        n = r.integers(4, 10)
        self.c = r.uniform(3, 17, (n, 2))
        self.w = r.uniform(0.4, 1.0, n) * np.where(r.random(n) < 0.15, -0.5, 1)
        self.s = r.uniform(1.1, 2.1, n)
        self.tilt = r.uniform(-0.1, 0.1, 3)
        f = r.uniform(0.7, 1.3, 4)
        if family == "exp":
            self.len = np.array([r.uniform(.4, .6), r.uniform(.9, 1.5), r.uniform(3.2, 5.2), r.uniform(7, 12)])
            self.amp = np.array([.045, .11, .28, .16]) * f
        else:
            self.kappa = r.uniform(0.75, 1.1, n)          # 1/A, decay of the attractive part
            self.depth = 0.10 * np.abs(self.w) * f[0]     # eV
            self.ze = r.uniform(-0.8, 0.5, n)             # height of the energy minimum on the relative z axis
            self.hr = r.uniform(1.5, 3.5)                 # eV A: Hamaker constant x tip radius / 6
            self.d = r.uniform(4, 8)                      # A: distance of the bulk tip at z = 0
        # The operator stops the approach at a repulsive frequency shift of a few Hz (CoPc data: +1.9 Hz): z = 0 is put there.
        self.z0, stop = 0., r.uniform(1, 6)
        g = np.linspace(0, 20, 41)
        xx, yy = np.meshgrid(g, g)
        while self.values(np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)])["df"].max() > stop:
            self.z0 += .02

    def _lateral(self, x, y):
        return np.exp(-((x[:, None] - self.c[:, 0]) ** 2 + (y[:, None] - self.c[:, 1]) ** 2) / (2 * self.s ** 2))

    def _exp_terms(self, x, y):
        g = self._lateral(x, y)
        q = g @ self.w
        u, v = x / 10 - 1, y / 10 - 1
        t = self.tilt
        return np.c_[.017 + self.amp[0] * q, -.028 - self.amp[1] * q,
                     -self.amp[2] * (1 + t[0] * u + t[1] * v), -self.amp[3] * (1 + t[2] * u * v)]

    def _morse_terms(self, x, y):
        """Morse potentials are two exponentials per feature: (coefficients, inverse lengths)."""
        g = self._lateral(x, y) * self.depth
        return np.c_[g * np.exp(2 * self.kappa * self.ze), -2 * g * np.exp(self.kappa * self.ze)], np.r_[2 * self.kappa, self.kappa]

    def _vdw(self, x, y):
        t = self.tilt
        return -self.hr * (1 + t[0] * (x / 10 - 1) + t[1] * (y / 10 - 1))

    def values(self, p):
        """Energies (eV) and equilibrium frequency shift (Hz) at points p = (x, y, z)."""
        x, y, z = np.asarray(p, float).T
        z = z + self.z0
        fac = F0 / (2 * K) * EV_A2_TO_N_M
        if self.family == "exp":
            lam = 1 / self.len
            e = self._exp_terms(x, y) * np.exp(-z[:, None] * lam)
            apex, bulk = e[:, :2].sum(1), e[:, 2:].sum(1)
            df = e @ (fac * lam ** 2 * 2 * i1(lam * AMP) / (lam * AMP))
        else:
            c, lam = self._morse_terms(x, y)
            e = c * np.exp(-z[:, None] * lam)
            apex = e.sum(1)
            h = self._vdw(x, y)
            bulk = h / (z + self.d)
            df = e @ (fac * lam ** 2 * 2 * i1(lam * AMP) / (lam * AMP))
            # df = -(f0 / k A) <F cos>, F = -dU/dz = h / (z + d)^2
            force = h[:, None] / (z[:, None] + self.d + AMP * NODES) ** 2
            df += -F0 / (K * AMP) * EV_A2_TO_N_M * (force * NODES).mean(1)
        return dict(apex=apex, bulk=bulk, total=apex + bulk, df=df)

    def maps(self):
        ax = dict(x=np.linspace(0, 20, 81), y=np.linspace(0, 20, 81), z=np.linspace(0, 30, 301))
        yy, xx, zz = np.meshgrid(ax["y"], ax["x"], ax["z"], indexing="ij")
        df = np.concatenate([self.values(np.c_[a.ravel(), b.ravel(), c.ravel()])["df"] for a, b, c in zip(xx, yy, zz)])
        q = np.maximum(self._lateral(xx[:, :, 0].ravel(), yy[:, :, 0].ravel()) @ self.w, 0).reshape(81, 81, 1)
        cur = (.005 + .024 * q) * np.exp(-1.45 * zz) + 2e-7
        return ax, cur.astype("f4"), df.reshape(xx.shape).astype("f4")


class _Memory(dict):
    """Stands in for the open HDF5 file inside the simulator: same arrays, read from memory instead of compressed chunks."""
    attrs = {}

    def close(self):
        pass


def simulator(h5path, arrays=None):
    """TipVoxel simulator on a file; with `arrays` the same maps are served from memory (about 10x faster, same values)."""
    from TipVoxel_API import Simulator
    sim = Simulator(h5path)
    if arrays is not None:
        sim._reader.h5.close()
        sim._reader.h5 = _Memory(arrays)
    return sim


def write_h5(path, surface):
    ax, cur, df = surface.maps()
    with h5py.File(path, "w") as h:
        for a, v in ax.items():
            h[a] = v
        h["Current"], h["FrequencyShift"] = cur, df
        h.attrs.update(axis_order="y,x,z", data_description="Clean synthetic fixture", resonance_frequency=F0,
                       resonance_frequency_unit="Hz", oscillation_amplitude=AMP * 100, oscillation_amplitude_unit="pm",
                       spring_constant=K, spring_constant_unit="N/m")
    return dict(Current=cur, FrequencyShift=df)
