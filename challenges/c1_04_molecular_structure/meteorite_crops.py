"""Murchison meteorite series of the challenge: one 24 x 24 Angstrom window per molecule and height, resampled as for TOAT in real.py.
The centre of each molecule was pointed at by eye in the full frame: a search in the current map, enough for TOAT, missed several of them.
Output: sims/meteorite.npz (one entry per series, lowest set-point first) and meteorite_series.json."""
import collections
import glob
import json
import os
import re

import netCDF4
import numpy as np
from scipy import ndimage as ndi

import afm
from real import DATA, nc, resample

# series = folder / number of its first file (the microscope was moved between series of one folder): centres (row, column) in Angstrom
CENTRE = {"00/590": [(19, 19)], "01/600": [(26, 22.5)], "02/645": [(18, 30)], "02b/676": [(24, 18)], "03/695": [(20, 19)], "04/729": [(20, 19)],
          "05/764": [(13, 22)], "06/802": [(36, 41)], "07/823": [(19, 18.5)], "09/855": [(14, 27), (49, 29)], "10/917": [(15, 23)],
          "11/952": [(24, 25)], "11/981": [(50, 38), (10, 26)]}
MIN_HEIGHTS = 4

if __name__ == "__main__":
    out, info = {}, []
    for d in sorted(glob.glob(f"{DATA}/Meteorite-[0-9]*")):
        groups = collections.defaultdict(dict); first = {}
        for f in sorted(glob.glob(d + "/*McBSP-Freq.nc")):
            v = netCDF4.Dataset(f).variables
            df, dx, z = nc(f)
            where = tuple(round(float(np.ravel(v[k][:])[0])) for k in ("offsetx", "offsety", "rangex"))
            groups[where][z] = (df, dx); first.setdefault(where, re.search(r"Ar5x-(\d+)", f).group(1))     # last image at each set-point
        for where, g in groups.items():
            zs = sorted(g); key = os.path.basename(d)[10:] + "/" + first[where]
            if len(zs) < MIN_HEIGHTS:
                info.append(dict(name=key, heights=len(zs), run=False)); print(key, "only", len(zs), "heights: not run"); continue
            for k, c in enumerate(CENTRE[key]):
                name = key.split("/")[0] + ("" if key[:2] not in ("09", "11") else "-" + ("abc"[k] if key[:2] == "09" else {"952": "a", "981": "bc"[k]}[key[3:]]))
                a = np.array([resample(g[z][0], g[z][1], np.array(c) / g[z][1]) for z in zs], np.float32)
                out[name] = a
                # size of the molecule: where the image at the middle height differs from the metal around it
                m = ndi.gaussian_filter(np.abs(a[len(a) // 3] - np.median(a[len(a) // 3])), 3); lab, _ = ndi.label(m > 0.2 * m.max())
                lb = lab[60 - 10:60 + 10, 60 - 10:60 + 10]; p = np.argwhere(lab == np.bincount(lb[lb > 0]).argmax()) * afm.PIX
                _, vec = np.linalg.eigh(np.cov(p.T)); q = p @ vec
                info.append(dict(name=name, series=key, heights=len(zs), run=True, z=zs, length=float(np.ptp(q[:, 1])), width=float(np.ptp(q[:, 0]))))
                print(name, key, len(zs), "heights", zs[0], "-", zs[-1], "size %.0f x %.0f A" % (info[-1]["length"], info[-1]["width"]), flush=True)
    np.savez_compressed("sims/meteorite.npz", **out)
    json.dump(info, open("meteorite_series.json", "w"), indent=1)
