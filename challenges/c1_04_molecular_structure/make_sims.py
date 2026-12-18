"""Simulate (1) every candidate with the nominal tip and (2) 'measurements' with a random tip, pose and noise.
Truth is known for (2). Output: sims/cand_<core>.npz and sims/meas_<core>.npz"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

import afm
import library as L

N_REP = 2          # random measurements per molecule
N_H, STEP = 6, 2   # images per measured series, spacing in units of afm.DZ


def measurement(core, group, rep, hard=False):
    rng = np.random.default_rng([rep, sum(map(ord, core + group))])
    xyz, Z, q = afm.geometry(L.smiles(core, group), seed=int(rng.integers(1, 10**6)),
                             tilt_deg=rng.uniform(-2, 2, 2), rot_deg=0.0)
    mirror = bool(rng.integers(2))
    if mirror:
        xyz[:, 1] *= -1
    a = np.radians(rng.uniform(0, 360)); c, s = np.cos(a), np.sin(a)
    xyz[:, :2] = xyz[:, :2] @ np.array([[c, -s], [s, c]]).T
    tip = dict(k_lat=float(rng.uniform(0.16, 0.40)), q_scale=float(rng.uniform(0.0, 2.0)),
               amp_steps=int(rng.choice([6, 10, 14])))
    if hard:        # a tip outside everything used for calibration: stiff, opposite charge; sample charges doubled
        tip.update(k_lat=float(rng.uniform(0.5, 0.8)), q_scale=float(rng.uniform(-2.0, -1.0)))
        q = 2.0 * q
    stack, heights = afm.simulate(xyz, Z, q, shift=rng.uniform(-1, 1, 2), **tip)
    z_close = rng.uniform(6.3, 6.9)                       # nominal-tip height of the closest image
    i0 = int(np.argmin(abs(heights - z_close)))
    idx = i0 - STEP * np.arange(N_H)                      # closest first, then farther
    imgs = []
    blur = rng.uniform(0.2, 0.5) / afm.PIX
    noise = rng.uniform(0.03, 0.15)
    yy, xx = np.mgrid[-1:1:1j * stack.shape[1], -1:1:1j * stack.shape[2]]
    for i in idx:
        im = ndi.shift(stack[i], rng.uniform(-0.2, 0.2, 2) / afm.PIX, order=1, mode="nearest")   # drift
        im = ndi.gaussian_filter(im, blur)
        sd = im.std()
        im = im + sd * rng.uniform(-0.15, 0.15) * xx + sd * rng.uniform(-0.15, 0.15) * yy        # background slope
        imgs.append(im + noise * sd * rng.standard_normal(im.shape))
    return np.array(imgs, np.float32), (heights[i0] - heights[idx]) * -1.0, dict(tip, mirror=mirror, angle=float(np.degrees(a)), z_close=float(heights[i0]), noise=float(noise))


def do_core(core):
    os.makedirs("sims", exist_ok=True)
    if os.path.exists(f"sims/meas_{core}.npz"):
        return core
    cand, meas, dz, truth, info = {}, [], [], [], []
    for g in L.GROUPS:
        xyz, Z, q = afm.geometry(L.smiles(core, g))
        cand[g], heights = afm.simulate(xyz, Z, q)
        for rep in range(N_REP):
            m, d, i = measurement(core, g, rep)
            meas.append(m); dz.append(d); truth.append(g); info.append(str(i))
    np.savez_compressed(f"sims/cand_{core}.npz", heights=heights, **cand)
    np.savez_compressed(f"sims/meas_{core}.npz", meas=np.array(meas), dz=np.array(dz), truth=np.array(truth), info=np.array(info))
    return core


def do_core_hard(core):
    """Stress test: the test cores measured with a tip the method was never calibrated for."""
    out = [(measurement(core, g, 7, hard=True), g) for g in L.GROUPS]
    np.savez_compressed(f"sims/hard_{core}.npz", meas=np.array([o[0][0] for o in out]), dz=np.array([o[0][1] for o in out]),
                        truth=np.array([o[1] for o in out]), info=np.array([str(o[0][2]) for o in out]))
    return core


if __name__ == "__main__":
    if "--hard" in sys.argv:
        with Pool(4) as pool:
            print(pool.map(do_core_hard, list(L.CORES_TEST)))
        sys.exit()
    cores = list(L.CORES_CAL) + list(L.CORES_TEST)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for c in pool.imap_unordered(do_core, cores):
            print("done", c, flush=True)
