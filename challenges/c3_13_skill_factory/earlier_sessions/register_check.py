"""Why does the particle skill of `skills/` fail on seeds 13016 and 13025? Repeats the cases and measures the common displacement between the answers and
the true positions. Simulator running, kit on PYTHONPATH:   python register_check.py ../skills > out.json   (our result: log/register_check.jsonl, session 2)"""
import sys, json, os
real, sys.stdout = sys.stdout, sys.stderr
sys.path.insert(0, sys.argv[1])
import numpy as np
from mlm3 import skills as S
import find_particles as F
m = S.connect(); out = []
for seed in (13024, 13025, 13016, 13025, 13016, 13002, 13017, 13025, 13016):
    params, truth = S.prepare(m, "find_particles", seed)
    met = json.loads(S._cfg(m).get_value("twin.metrics"))
    res = F.run(m, **params)
    ok, det = S.check(m, "find_particles", params, truth, res)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    P = S._particles("MgO_Au_ZnO_powder", cx + ox - 3300, cy + oy - 3300, cx + ox + 3300, cy + oy + 3300)
    T = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"]] for p in P])
    q = np.array(res["positions_nm"])
    # displacement that brings most answers within 10 nm of a particle of the asked size
    W = T[(T[:, 2] >= params["size_nm"][0]) & (T[:, 2] <= params["size_nm"][1])][:, :2]
    d = (W[None] - q[:, None]).reshape(-1, 2); d = d[np.abs(d).max(1) < 1500]
    h, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=np.arange(-1500, 1501, 10)); i = np.unravel_index(h.argmax(), h.shape)
    sh = np.array([ex[i[0]] + 5, ey[i[1]] + 5])
    for _ in range(5):                                        # median displacement of the matched ones, refined
        e = W[None] - (q + sh)[:, None]; n = np.hypot(e[..., 0], e[..., 1]); j = n.argmin(1); g = n.min(1) < 15
        sh = sh + np.median(e[np.arange(len(q)), j][g], 0)
    ok2, det2 = S.check(m, "find_particles", params, truth, {"positions_nm": (q + sh).tolist()})
    near = np.hypot(T[:, 0] - cx, T[:, 1] - cy)
    row = dict(seed=seed, ok=bool(ok), **det, params=params, **{k: v for k, v in res.items() if k != "positions_nm"}, defocus=met.get("defocus_nm"),
               shift_nm=[float(v) for v in sh.round(1)], f1_without_shift=round(det2['f1'], 3), at_best=int(h.max()), median_bin=float(np.median(h)), particles_600nm=int((near < 600).sum()), n_truth=len(T))
    print(row, file=sys.stderr, flush=True); out.append(row)
real.write(json.dumps(out, default=float)); real.flush()
