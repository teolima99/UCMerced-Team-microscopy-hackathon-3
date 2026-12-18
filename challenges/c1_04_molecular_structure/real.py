"""Measured height series: PTCDA on Ag(111) (15 aligned PNG images) and TOAT-Cl-2Br on Au(111) (GXSM NetCDF).
Each candidate structure is simulated with the nominal CO tip and scored against the series."""
import glob
import json
import os
import sys

import netCDF4
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import afm
import library as L
import match

DATA = os.environ.get("DATA_104", "HRAFM-exp-images")
N = int(round(afm.SIZE / afm.PIX))


def resample(img, dx, centre):
    """Crop afm.SIZE around centre (row, col in pixels) and resample to afm.PIX."""
    img = ndi.gaussian_filter(img, max(afm.PIX / dx / 2.5, 0.01))
    g = (np.arange(N) - (N - 1) / 2) * afm.PIX / dx
    yy, xx = np.meshgrid(centre[0] + g, centre[1] + g, indexing="ij")
    return ndi.map_coordinates(img, [yy, xx], order=1, mode="nearest").astype(np.float32)


def nc(path):
    ds = netCDF4.Dataset(path)
    v = ds.variables["FloatField"]
    a = np.array(v[:], float).reshape(v.shape[-2:]) * float(np.ravel(ds.variables["dz"][:])[0])
    return a, float(np.ravel(ds.variables["dx"][:])[0]), float(np.ravel(ds.variables["sranger_mk2_hwi_z_setpoint"][:])[0])


def toat_series(z_max=15.5):
    imgs, zs, cur = [], [], []
    for f in sorted(glob.glob(f"{DATA}/TOAT-Cl-2Br/*McBSP-Freq.nc")):
        df, dx, z = nc(f)
        I = nc(f.replace("McBSP-Freq", "MixmIn-0mITunnel"))[0]
        w = ndi.gaussian_filter(np.abs(I), 3)
        centre = ndi.center_of_mass(np.where(w > 0.5 * w.max(), w, 0))        # molecule = where the current flows
        if z <= z_max:
            imgs.append(resample(df, dx, centre)); zs.append(z); cur.append(resample(I, dx, centre))
    zs = np.array(zs)                                   # larger set-point = tip farther (the current falls)
    return np.array(imgs), zs - zs.min(), np.array(cur)


def ptcda_series():
    files = sorted(glob.glob(f"{DATA}/PTCDA/*_Z*.png"), key=lambda p: int(p.split("_Z")[1][:-4]))
    imgs = []
    for f in files:
        a = np.array(Image.open(f).convert("F"))
        imgs.append(resample(a, 25.0 / a.shape[0], ((a.shape[0] - 1) / 2, (a.shape[1] - 1) / 2)))
    return np.array(imgs)


def rank(meas, dz, candidates, T, free):
    out = []
    for name, smi in candidates.items():
        xyz, Z, q = afm.geometry(smi)
        stack, heights = afm.simulate(xyz, Z, q)
        s, pose = match.score(meas, dz, stack, free_heights=free)
        out.append(dict(name=name, smiles=smi, score=s, pose=pose))
        np.save(f"sims/real_{name.split(' (')[0].replace(' ', '_').replace(chr(39), '').replace(',', '')}.npy", stack)
    p = match.confidence([o["score"] for o in out], T)
    for o, pi in zip(out, p):
        o["confidence"] = float(pi)
    return sorted(out, key=lambda o: -o["score"])


if __name__ == "__main__":
    sim = json.load(open("results_sim.json"))
    T = sim["temperature"]["series"]
    floor = float(np.percentile(sim["calibration"]["series"]["score_true"], 5))
    res = dict(temperature=T, score_floor_simulation=floor)
    m = ptcda_series(); np.save("sims/real_meas_ptcda.npy", m)
    res["PTCDA"] = rank(m, np.zeros(len(m)), L.PTCDA_CANDIDATES, T, free=True)
    m, dz, cur = toat_series(); np.save("sims/real_meas_toat.npy", m); np.save("sims/real_cur_toat.npy", cur)
    res["TOAT-Cl-2Br"] = rank(m, dz, L.TOAT_CANDIDATES, T, free=False)
    res["TOAT-Cl-2Br dz"] = dz.tolist()
    json.dump(res, open("results_real.json", "w"), indent=1)
    for k in ("PTCDA", "TOAT-Cl-2Br"):
        print(k, "(score of the true structure in simulation: 5 % are below", round(floor, 3), ")")
        for o in res[k]:
            print(f"   {o['name']:28s} score {o['score']:.4f}  confidence {o['confidence']:.3f}  {o['pose']}")
