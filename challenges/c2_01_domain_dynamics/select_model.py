"""Choice of the settings. Reads frames 0-21 only: forecasts of 7 frames from frames 8, 10, 12 and 14."""
import sys

import numpy as np

import forecast as F
import learned
import walls as W

D = W.load(sys.argv[1])
D = {k: (a[:22] if k != "shift" else a) for k, a in D.items()}
m, v = D["m"], D["v"]
O = (8, 10, 12, 14)
rows = [("nothing moves", [F.score(np.repeat(m[o][None], 7, 0), m[o + 1:o + 8]) for o in O])]
for law, k in F.methods((None, 3, 5, 7)):
    for s in ((3,) if k is None else (4, 8, 12)):
        rows.append((f"{law}, k={k}, smooth={s}", [F.score(F.forecast(m, v, o, o + 7, law, k, s)[0], m[o + 1:o + 8]) for o in O]))
rows.append(("learned", [F.score(learned.forecast(D, o, o + 7), m[o + 1:o + 8]) for o in O]))
for name, s in sorted(rows, key=lambda r: np.mean([q["wrong"] for q in r[1]])):
    print(f"{name:36s} wrong um2 {np.mean([q['wrong'] for q in s]):.3f}  area err {np.mean([q['area_err'] for q in s]):.3f}  by origin", [round(q["wrong"], 2) for q in s])
