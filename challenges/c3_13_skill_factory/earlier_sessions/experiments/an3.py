import pickle, numpy as np
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = pickle.load(open("/tmp/c313_raster.pkl", "rb"))
def detect(a, px, k, s1=1.5, s2=6.0, sign=-1):
    g = ndi.gaussian_filter(a, s1/px) - ndi.gaussian_filter(a, s2/px)
    g = sign * g / np.median(a)
    sd = 1.4826 * np.median(np.abs(g - np.median(g)))
    mx = ndi.maximum_filter(g, size=max(3, int(round(4.0/px))))
    pk = (g == mx) & (g > k * sd)
    return np.argwhere(pk), g, sd
fig, ax = plt.subplots(2, 3, figsize=(21, 14)); ax = ax.ravel(); j = 0
for o in out:
    a = o["img"].astype(float); px = o["px"]; nt = len(o["parts"])
    row = []
    for sign in (-1, 1):
        for k in (4, 6, 8, 10):
            row.append("%s%d:%d" % ("d" if sign < 0 else "b", k, len(detect(a, px, k, sign=sign)[0])))
    d = np.array([p[2] for p in o["parts"]])
    print(o["seed"], o["mag"], o["n"], o["df"], "true", nt, "true>5nm", (d > 5).sum(), " ".join(row))
    if o["seed"] == 1 and j < 6:
        c = slice(0, 500); ax[j].imshow(a[c, c], cmap="gray", vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5)); ax[j].set_title("%d n%d df %.0e" % (o["mag"], o["n"], o["df"])); j += 1
plt.tight_layout(); plt.savefig("/tmp/c313_raster_crops.png", dpi=50)
