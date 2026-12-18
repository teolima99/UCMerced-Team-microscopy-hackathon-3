import pickle, numpy as np
from scipy import ndimage as ndi
out = pickle.load(open("/tmp/c313_raster.pkl", "rb"))
def count(a, px, s_nm, k, amin_nm2):
    g = ndi.gaussian_filter(a, s_nm/px); g = g - ndi.gaussian_filter(a, 15.0/px)
    sd = 1.4826 * np.median(np.abs(g - np.median(g)))
    lab, n = ndi.label(g < -k * sd)
    if n == 0: return 0
    area = ndi.sum(np.ones_like(lab), lab, range(1, n+1)) * px * px
    return int((area >= amin_nm2).sum())
for o in out:
    if o["df"] == 0: continue
    a = o["img"].astype(float); px = o["px"]; nt = len(o["parts"])
    row = []
    for s in (1.0, 2.0):
        for k in (5, 8, 12):
            for amin in (4, 12):
                row.append("s%g k%d a%d:%d" % (s, k, amin, count(a, px, s, k, amin)))
    print(o["seed"], o["mag"], o["n"], o["df"], "true", nt, " | ".join(row))
