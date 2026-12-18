import pickle, numpy as np, sys
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pickle.load(open("/tmp/c313_particles.pkl", "rb"))
ORI = {"x,y": (1,0,0,1), "x,-y": (1,0,0,-1), "-x,y": (-1,0,0,1), "-x,-y": (-1,0,0,-1), "y,x": (0,1,1,0), "y,-x": (0,1,-1,0), "-y,x": (0,-1,1,0), "-y,-x": (0,-1,-1,0)}
for task in d:
    T = d[task]; cx, cy = T["centre"]
    P = np.array([[q["x_nm"] - cx, q["y_nm"] - cy, q["equivalent_diameter_nm"]] for q in T["particles"]])
    print(task, "n truth", len(P), "params", T["params"])
    for k, im in enumerate(T["images"]):
        if not (im["mag"] == 20000 and im["n"] == 2048 and abs(im["df"] + 3e-6) < 1e-9): continue
        a = im["img"].astype(float); n = a.shape[0]; px = im["px"]
        f = ndi.gaussian_filter(a, 2); f = f - ndi.gaussian_filter(a, 25)
        b = f[::2, ::2]; nb = b.shape[0]; pb = px * 2
        best = None
        for scale in (1.0, 0.734):
            for name, (a11, a12, a21, a22) in ORI.items():
                u = (a11*P[:,0] + a12*P[:,1]) / (pb*scale) + nb/2; v = (a21*P[:,0] + a22*P[:,1]) / (pb*scale) + nb/2   # col, row
                ok = (u > 0) & (u < nb-1) & (v > 0) & (v < nb-1)
                t = np.zeros((nb, nb)); np.add.at(t, (v[ok].astype(int), u[ok].astype(int)), P[ok, 2]**2)
                t = ndi.gaussian_filter(t, 2)
                cc = np.fft.ifft2(np.fft.fft2(-b) * np.conj(np.fft.fft2(t - t.mean()))).real
                j, i = np.unravel_index(np.argmax(cc), cc.shape); z = (cc.max() - cc.mean()) / cc.std()
                j = j - nb if j > nb/2 else j; i = i - nb if i > nb/2 else i
                print("  scale", scale, name, "z %.1f" % z, "offset px(binned) col,row", i, j, "=> nm", round(i*pb, 1), round(j*pb, 1))
                if best is None or z > best[0]: best = (z, scale, name, i*2, j*2)
        print(" BEST", best)
        z, scale, name, oi, oj = best; a11, a12, a21, a22 = ORI[name]
        u = (a11*P[:,0] + a12*P[:,1]) / (px*scale) + n/2 + oi; v = (a21*P[:,0] + a22*P[:,1]) / (px*scale) + n/2 + oj
        fig, ax = plt.subplots(1, 2, figsize=(20, 10))
        ax[0].imshow(a, cmap="gray", vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5)); ax[0].scatter(u, v, s=P[:,2]*2, facecolors="none", edgecolors="r", lw=0.5); ax[0].set_xlim(0, n); ax[0].set_ylim(n, 0)
        c = slice(700, 1100)
        ax[1].imshow(a[c, c], cmap="gray", vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5), extent=(700, 1100, 1100, 700)); ax[1].scatter(u, v, s=60, facecolors="none", edgecolors="r", lw=0.6); ax[1].set_xlim(700, 1100); ax[1].set_ylim(1100, 700)
        plt.tight_layout(); plt.savefig("/tmp/c313_overlay_%s.png" % task, dpi=55)
