"""Where the errors sit, and whether the result depends on the seed.   python check.py DATA OUT"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.ndimage import distance_transform_edt as edt
from scipy.stats import spearmanr
from reliable_sem.core import Dataset
from method import blocks, features

d, out = Dataset(sys.argv[1]), pathlib.Path(sys.argv[2]); M = np.load(out / "masks_0.npz")
print("Wrong area (% of region), share within 4 blocks (16 px) of the reference edge, grey of missed carbide on the scale carbide 0 / matrix 1; low BSE")
for r in d.regions:
    y = blocks(d.label(r["roi"])).mean((2, 3)) > 0.5; p = M[r["roi"] + "__bse_low"]; q = M[r["roi"] + "__bse_high"]
    e = np.where(y, edt(y), edt(~y)); miss, extra = y & ~p, p & ~y; g = features(d.image(r["roi"], "bse_low"))[..., 0]
    print(f"{r['roi']:28s} missed {100 * miss.mean():5.1f}  added {100 * extra.mean():5.1f}  near the edge {((miss | extra) & (e <= 4)).sum() / (miss | extra).sum():.2f}  grey of missed: trench (<-0.3) {(g[miss] < -.3).mean():.2f} carbide {((g[miss] >= -.3) & (g[miss] < .5)).mean():.2f} matrix {(g[miss] >= .5).mean():.2f} | low and high BSE disagree on {100 * (p != q).mean():.1f} %")
for f in sorted(out.glob("steps_*.csv")):
    s = pd.read_csv(f); L = s[s["views"] == "bse_low"]; res = json.loads((out / f.name.replace("steps", "summary").replace("csv", "json")).read_text())
    print("\n" + f.name, "macro MAE by views:", s.groupby("views").error.mean().round(2).to_dict())
    print("  bound against error, rank correlation:", round(spearmanr(L.bound, L.error)[0], 2), " bound holds", int((L.error <= L.bound).sum()), "of 12")
    for k, v in res.items(): print(f"  {k:42s} error {v['mae']:.2f}  accepted {v['accepted']:2d}  wrong {v['wrong_stops']}  cost {v['cost']:.1f}", v.get("interval", ""), v.get("per_specimen", ""))
