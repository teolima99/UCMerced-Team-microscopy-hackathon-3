import pickle, numpy as np
from scipy import ndimage as ndi
d = pickle.load(open("/tmp/c313_particles.pkl", "rb"))
SH = {"raster_count": ((-8.07, -73.16), (-73.50, 43.54)), "find_particles": ((-8.26, -75.0), (-74.97, 18.82))}
for task in d:
    T = d[task]; cx, cy = T["centre"]
    P = np.array([[q["x_nm"] - cx, q["y_nm"] - cy, q["equivalent_diameter_nm"]] for q in T["particles"]])
    im = [i for i in T["images"] if i["mag"] == 20000 and i["n"] == 1024][0]
    a = im["img"].astype(float); n = 1024
    b = ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 20)
    for use in ("own", "find_particles"):
        sx, sy = SH[task if use == "own" else use]
        for sgn in (1, -1):
            for variant in ("meas", "rot"):
                M = sgn * np.column_stack([sx, sy]) / 300.0
                if variant == "rot":      # pure rotation+scale built from the x column only
                    c = sgn * np.array(sx) / 300.0; M = np.array([[c[0], -c[1]], [c[1], c[0]]])
                    Ms = [M, M @ np.diag([1, -1])]
                else: Ms = [M]
                for mi, M in enumerate(Ms):
                    uv = P[:, :2] @ M.T + n/2
                    ok = (uv > 0).all(1) & (uv < n-1).all(1)
                    t = np.zeros((n, n)); np.add.at(t, (uv[ok, 1].astype(int), uv[ok, 0].astype(int)), P[ok, 2]**2)
                    t = ndi.gaussian_filter(t, 1.5)
                    cc = np.fft.ifft2(np.fft.fft2(-b) * np.conj(np.fft.fft2(t - t.mean()))).real
                    j, i = np.unravel_index(np.argmax(cc), cc.shape); z = (cc.max() - cc.mean()) / cc.std()
                    j = j - n if j > n/2 else j; i = i - n if i > n/2 else i
                    print(task, use, sgn, variant, mi, "z %.1f" % z, "offset px", i, j, "n in", ok.sum())
