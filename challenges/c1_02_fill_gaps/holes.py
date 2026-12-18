"""Five round holes (about 11 % missing) in the 16 scans of three days of 2022 that the network never saw: smoothest surface against our network.
Same scans, holes and networks as the row "lakes 1" of results/filling.txt. One process, CPU. Needs the kit (or KITDIR=folder of its scar.py).
python holes.py > results/holes.txt       writes the fills to $OUT/holes.npz for figure_fill.py (default outputs/1.2_fill/)"""
import os, re
import numpy as np, torch
from PIL import Image
from skimage.restoration import inpaint_biharmonic
torch.set_num_threads(1)
import next_frame as N
import common                                                     # puts the kit on the path
import scar

OUT = os.environ.get("OUT", os.path.join(N.HERE, "../../outputs/1.2_fill")); DAYS = ("2022-04-14", "2022-04-20", "2022-04-22"); FIRST = 12
# FIRST: in filling.txt 12 scans of June 17, 2020 come before these, and the number of the scan is the seed of its holes
frames, raw = [], None
for f in sorted(os.listdir(N.DATA)):
    if not re.match(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d__\d+", f) or not f.startswith(DAYS): continue
    a = np.array(Image.open(os.path.join(N.DATA, f)))
    if a.ndim == 3:
        if not (a[..., 0] == a[..., 1]).all(): continue
        a = a[..., 0]
    twice, raw = N.same_lines(a, raw) > .5, a
    if not twice: frames.append((f, N.norm01(a)[3:-3]))
nets = []
for s in (0, 1):
    z = torch.load(f"{N.HERE}/weights/model_s{s}.pt", map_location="cpu")
    m = common.UNet(z["width"]); m.load_state_dict(z["sd"]); nets.append(m)
keep = dict(name=[], full=[], miss=[], smooth=[], net=[])
print("file, % missing, error x 0.001 on the holes: smoothest surface, network, network / smooth, mean brightness error (negative = too dark) smooth, network")
for k, (n, x) in enumerate(frames):
    miss = scar.make_mask(x.shape, [("lakes", dict(n_lakes=5))], seed=1000 + FIRST + k); hid = np.where(miss, 0, x).astype(np.float32)
    s = np.clip(inpaint_biharmonic(hid, miss), 0, 1).astype(np.float32); u = np.mean([common.predict(m, hid, ~miss, dev="cpu")[0] for m in nets], 0)
    s, u = (np.where(miss, np.clip(z, 0, 1), x) for z in (s, u)); es, eu = (((z - x)[miss] ** 2).mean() * 1e3 for z in (s, u))
    print(f"{n[:25]} {miss.mean():5.1%} {es:7.2f} {eu:7.2f} {eu / es:6.2f} {(s - x)[miss].mean():+.3f} {(u - x)[miss].mean():+.3f}", flush=True)
    for q, v in zip(keep, (n, x, miss, s, u)): keep[q].append(v)
e = lambda q: np.array([((a - b)[m] ** 2).mean() * 1e3 for a, b, m in zip(keep[q], keep["full"], keep["miss"])])
print(f"mean over {len(frames)} scans: smooth {e('smooth').mean():.2f}, network {e('net').mean():.2f}; smooth better in {(e('smooth') < e('net')).sum()} scans")
os.makedirs(OUT, exist_ok=True); np.savez_compressed(f"{OUT}/holes.npz", **{k: np.array(v) for k, v in keep.items()})
