"""Share of a push that each network reports, with the rule of planted.py (nearest found column within 80 pm). python pushed_share.py  (reads outputs/1.20/new_pushed.npz, pos_pushed.json of compare.py)"""
import json
import numpy as np
from scipy.spatial import cKDTree
from compare import OUT, PX
z = np.load(OUT / "new_pushed.npz"); P = json.load(open(OUT / "pos_pushed.json"))
for h, pos in P.items():
    for push in (15, 30, 60):
        s, lost = [], 0
        for p, L, far, i in zip(pos, z["L"], z["far"], z["info"]):
            if i[1] != push: continue
            T = cKDTree(np.array(p))
            for a, dx, dy in far:
                t = L[int(a), :2]; d, j = T.query(t)
                if d * PX >= 80: lost += 1
                else: s.append(1 + (np.array(p[j]) - t) * PX @ [dx, dy] / push ** 2)
        print("%-16s push %d pm: share reported %.2f (median), lost %d of %d" % (h, push, np.median(s), lost, lost + len(s)))
