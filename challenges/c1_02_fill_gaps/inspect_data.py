"""List the files of the challenge 1.2 data folder: name, size, dtype, value range, and time-series groups."""
import os, sys, re, collections
import numpy as np
from PIL import Image
D = sys.argv[1] if len(sys.argv) > 1 else "data/1.2/Images"
for m in ("skimage", "tifffile", "scipy", "torch", "matplotlib"):
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING")
rows = []
for f in sorted(os.listdir(D)):
    if not f.lower().endswith((".png", ".tif", ".tiff")):
        continue
    try:
        im = Image.open(os.path.join(D, f)); a = np.array(im)
        rows.append((f, a.shape, str(a.dtype), im.mode, float(a.min()), float(a.max()), float(a.std())))
    except Exception as e:
        rows.append((f, "ERR", str(e)[:50], "", 0, 0, 0))
grp = collections.Counter((r[1], r[2], r[3]) for r in rows)
for k, v in grp.most_common(): print(v, k)
def day(f):
    m = re.match(r"(\d{4}-\d\d-\d\d)_(\d\d-\d\d-\d\d)__(\d+)", f)
    return m.group(1) if m else None
days = collections.defaultdict(list)
for r in rows:
    days[day(r[0]) or "undated:" + re.sub(r"\d+", "N", r[0])].append(r)
for d, v in sorted(days.items()):
    shp = collections.Counter((r[1], r[2]) for r in v)
    print(d, len(v), dict(shp), v[0][0], v[-1][0], "std_mean %.0f" % np.mean([r[6] for r in v]))
