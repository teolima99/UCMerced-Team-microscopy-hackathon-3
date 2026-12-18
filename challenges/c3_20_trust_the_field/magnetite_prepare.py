"""python magnetite_prepare.py FOLDER OUT.npz : 30 object and 30 reference holograms of a magnetite cube, summed over 4 x 4 pixels.
FOLDER holds stack_obj_minus.dm4, stack_ref_minus.dm4 and minus.npz of Zenodo 21108532 (CC BY 4.0). Needs rosettasciio."""
import sys
import numpy as np
import rsciio.digitalmicrograph as dm

D, B = sys.argv[1] + "/", 4
out = {}
for key, name in (("O", "obj"), ("R", "ref")):
    s = max(dm.file_reader(D + f"stack_{name}_minus.dm4", lazy=True), key=lambda q: np.prod(q["data"].shape))
    print(name, s["data"].shape, s["data"].dtype, [(a["scale"], a["units"]) for a in s["axes"]])
    h, w = (n // B for n in s["data"].shape[1:])
    out[key] = np.array([np.asarray(f[:h * B, :w * B]).astype(np.float64).reshape(h, B, w, B).sum((1, 3)) for f in s["data"]], np.float32)
p = np.load(D + "minus.npz")                        # the data authors' own result, one value per 8 x 8 pixels
np.savez(sys.argv[2], published=p["unwrapped_phase"].astype(np.float32), brightfield=p["brightfield"].astype(np.float32), **out)
