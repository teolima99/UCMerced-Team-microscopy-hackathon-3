"""python walls_check.py DATA_DIR -> prints the distance of the GPT picks to the domain walls, with walls found in six other ways than in walls.py.
Phase jump: the phase 2 px before and 2 px after a pixel differs by more than a limit. Mixed phase: the mean phase vector of 5 x 5 pixels is short. Two groups: 2-means on the phase, median filter.
"""
import sys
import numpy as np
from scipy import ndimage
from loader import load_all


def walls(phase):
    u = np.exp(1j * np.deg2rad(phase)); out = {}
    for limit in (60, 90, 130):
        e = np.zeros(phase.shape, bool)
        for ax in (0, 1):
            jump = np.abs(np.angle(np.roll(u, -2, ax) * np.conj(np.roll(u, 2, ax)), deg=True)) > limit
            inside = [slice(None)] * 2; inside[ax] = slice(2, -2); inside = tuple(inside)
            e[inside] |= jump[inside]
        e = ndimage.binary_opening(ndimage.binary_closing(e))
        lab, n = ndimage.label(e, np.ones((3, 3))); size = ndimage.sum(e, lab, range(1, n + 1))
        out[f"phase jump over {limit} degrees"] = np.isin(lab, 1 + np.nonzero(size >= 40)[0])
    mean = np.hypot(ndimage.uniform_filter(u.real, 5), ndimage.uniform_filter(u.imag, 5))
    for limit in (.4, .6): out[f"mixed phase, vector under {limit}"] = mean < limit
    v = np.stack([u.real.ravel(), u.imag.ravel()], 1); c = np.array([v[0], -v[0]])
    for _ in range(50):
        group = ((v[:, None] - c[None]) ** 2).sum(2).argmin(1); c = np.array([v[group == i].mean(0) for i in (0, 1)])
    g = ndimage.median_filter(group.reshape(phase.shape), 5); out["two groups"] = g != ndimage.grey_erosion(g, (3, 3))
    return out


if __name__ == "__main__":
    D = sys.argv[1]; T = load_all(D + "/raw"); P = np.load(D + "/cand_pos.npz"); W = walls(np.load(D + "/image.npy")[3].T)
    for k in ("gpt0", "gpt1", "gpt2"):
        xy = P[k]; n = len(T[k]); y = np.array([T[k][i]["selected_candidate"] for i in range(n)])
        for name, e in W.items():
            d = ndimage.distance_transform_edt(~e)[xy[..., 1], xy[..., 0]]
            print(f"{k}  {name:30s} picked {d[np.arange(n), y].mean():5.1f} px   offered {d.mean():5.1f} px")
