"""Test on real AFM images with grains outlined by other people: the 7 validation images of GrainBot (perovskite films,
github.com/yalan-z/GrainBot-V2, no licence file: download it yourself, nothing of it is stored here). Height only.
Nothing is trained or tuned on them. The published images are coloured pictures, so height is their brightness.
python grainbot.py GRAINBOT_FOLDER OUT_FOLDER"""
import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.segmentation import watershed

from channels import height_watershed
from metrics import grain_f1, mean_diameter
from net import SEEDS, load, predict, to_grains
from simulate import normalise


def outlined(path):
    """Grains from the published mask. The outlines are thin and soft: a plain threshold at 128 joins touching grains (22 instead
    of 53 in image 5), so seeds come from the eroded bright part and grow back inside the mask. Checked by eye on all 7."""
    m = np.array(Image.open(path))
    seed = label(ndi.binary_erosion(m > 200, np.ones((3, 3)), border_value=1), connectivity=1)
    big = np.bincount(seed.ravel()) >= 10
    return watershed(np.zeros(m.shape), np.where(big[seed], seed, 0), mask=m > 128)


def masked_f1(true, pred):
    """Only the area outlined by the annotators counts (holes and boundary lines carry no label)."""
    m = true > 0
    return grain_f1(true[m], pred[m])


DB, DN = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2), (0.005, 0.02, 0.05, 0.12, 0.25, 0.4)

if __name__ == "__main__":
    repo, out = sys.argv[1:]
    nets = load([f"{out}/net{s}.pt" for s in SEEDS])
    par = json.load(open(f"{out}/params.json"))
    res = {}
    for size in (256, 192, 128):                             # original pixels, 3/4 and 1/2: the last is nearest to our grains in pixels
        rows, curve = [], []
        for i in range(1, 8):
            im = Image.open(f"{repo}/validationdata/JPEGImages/{i}.jpg").convert("RGB").convert("L").resize((size, size), Image.BOX)
            true = outlined(f"{repo}/validationdata/SegmentationClass/{i}.png")
            true = np.array(Image.fromarray(true.astype(np.int32)).resize((size, size), Image.NEAREST))
            z = np.array(im, float)
            x = normalise(np.stack([z] * 4))[None]
            base = height_watershed(x[0, 0], *par["baseline"])
            p = predict(nets, x, (0,))[0]
            net = to_grains(p, par["height"])
            curve.append([[masked_f1(true, height_watershed(x[0, 0], par["baseline"][0], dp, par["baseline"][2])) for dp in DB],
                          [masked_f1(true, to_grains(p, dp)) for dp in DN]])
            n = len(np.unique(true)) - 1
            rows.append([masked_f1(true, base), masked_f1(true, net), n, base.max(), net.max()])
        res[size] = rows
        r = np.array(rows)
        d = r[:, 1] - r[:, 0]
        print(f"{size} px: grain F1 watershed {r[:, 0].mean():.3f}, network {r[:, 1].mean():.3f}; difference {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(7):.3f}, network better on {int((d > 0).sum())} of 7;"
              f" grains outlined / watershed / network {r[:, 2:].astype(int).tolist()}")
        c = np.mean(curve, 0)
        print("   diagnosis only, not used: F1 against the depth setting; watershed", dict(zip(DB, c[0].round(2).tolist())), "network", dict(zip(DN, c[1].round(2).tolist())))
        print("   per image", r[:, :2].round(2).tolist())
    json.dump(res, open(f"{out}/grainbot.json", "w"), indent=1, default=float)
