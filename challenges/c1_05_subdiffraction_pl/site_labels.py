#!/usr/bin/env python3
"""Do the released decay files and site positions agree with the paper (Breshears et al. 2025, arXiv 2412.04423)?

Read by eye from the paper's figures: EFM time against lifetime (Fig. S2b) and the two marked sites (Fig. 1e, 1f).
"""
import argparse, itertools, json, pathlib
import numpy as np
from scipy import optimize, special
import verify as V
K = V.K

S2B = {94.9: 1.325, 99.8: 1.290, 109.2: 1.375, 110.6: 1.525, 110.9: 1.500, 114.5: 1.550}   # lifetime ns: EFM time us
MARKS = {"cross, 111 ns": (10.0, 17.0), "plus, 100 ns": (10.0, 22.1)}                       # row, column after matching Fig. 1e to the released crop (r = 0.98)

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=pathlib.Path, required=True)
ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
a = ap.parse_args()
topo, tfp, shift, pl, raw, _, _ = K.load_data(a.data)
res, files = {}, ["peak1", "peak2", "peak3", "valley1", "valley2", "valley3"]


def notebook_lifetime(name):
    """The organisers' fit: crop [158:-2000], 0-2500 ns axis, curve normalised to 0-1, stretched exponential."""
    y = np.loadtxt(a.data / f"{name}_640nm_histogram_data.txt")[158:-2000, 1]
    t = np.linspace(0, 2500, len(y))
    p, _ = optimize.curve_fit(lambda t, tau, b: np.exp(-(t / tau) ** b), t, (y - y.min()) / np.ptp(y), bounds=([1, 0], [1000, 1]))
    return p[0] / p[1] * special.gamma(1 / p[1])


tau = np.array([notebook_lifetime(f) for f in files])
pub = np.array(sorted(S2B))
paper_efm = np.array([S2B[pub[np.argmin(abs(pub - t))]] for t in tau])
res["lifetimes_ns"] = dict(zip(files, tau.round(1).tolist()))
res["paper_figure_S2b"] = {"pearson_lifetime_vs_efm": K.corr(list(S2B), list(S2B.values()))}

c = np.genfromtxt(a.data / "PL_brightness_label_coords.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
positions = {"helper file": (c["PL_y_row"], c["PL_x_col"]),
             "Zenodo text": (np.array([11, 11, 14, 14, 4, 8.]), np.array([12, 24, 32, 14, 17, 31.]))}
q = K.register_pl(topo, pl, V.CORE)[0]
smooth = K.ndi.gaussian_filter
for pname, (r, col) in positions.items():
    for rname, p in (("our registration", q), ("no registration", np.zeros(3))):
        e = K.observe(tfp, p, .6, (col - 19.5) * .5, (r - 10.5) * .5)
        perms = np.array([K.corr(e[list(s)], tau) for s in itertools.permutations(range(6))])
        res[f"sites: {pname}, {rname}"] = {
            "pl_at_site": K.ndi.map_coordinates(pl, [r, col], order=1).round(0).tolist(), "efm_tfp_us_at_site": e.round(2).tolist(),
            "pearson_efm_vs_lifetime": K.corr(e, tau), "pearson_efm_vs_paper_efm": K.corr(e, paper_efm),
            "p_exact_efm_vs_lifetime": float(np.mean(abs(perms) >= abs(K.corr(e, tau)) - 1e-12)),
            "p_exact_efm_vs_paper_efm": float(np.mean([abs(K.corr(e[list(s)], paper_efm)) >= abs(K.corr(e, paper_efm)) - 1e-12
                                                       for s in itertools.permutations(range(6))])),
            "loo_rmse_ns_line_in_efm": V.rmse([tau[i] - np.polyval(np.polyfit(np.delete(e, i), np.delete(tau, i), 1), e[i]) for i in range(6)]),
            "loo_rmse_ns_constant": V.rmse([tau[i] - np.delete(tau, i).mean() for i in range(6)]),
            "best_pearson_over_all_720_assignments": float(perms.max()),
            "share_of_assignments_with_r_at_least_0.88": float(np.mean(perms >= .88))}
for m, (r, col) in MARKS.items():
    d = {n: float(np.hypot(rr - r, cc - col).min() * .5) for n, (rr, cc) in positions.items()}
    res[f"paper mark: {m}"] = {"pl": float(K.ndi.map_coordinates(pl, [[r], [col]], order=1)[0]), "um_to_nearest_released_site": d}
for pname, (r, col) in positions.items():
    res[f"peak3 (100 ns), {pname}"] = {"um_from_paper_mark": float(np.hypot(r[2] - 10, col[2] - 22.1) * .5)}
res["pl_percentiles_10_50_90"] = np.percentile(pl, [10, 50, 90]).tolist()
(a.out / "site_labels.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
