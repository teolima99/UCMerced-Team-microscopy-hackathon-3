"""Where does the height error on silk paper come from? Practice samples 101-104, truth known. Writes paper_error.txt and paper.png

    for s in 101 102 103 104; do for t in S2-c S2-d; do python acquire.py $t $s; python surface.py ours $t $s; done; done      # 2.5 GB of memory
    python check_paper.py

Every fourth pixel in x and y. Each goes to one of three groups: the flat floor seen through the pores (from the truth), a strip of STRIP pixels along
the borders of our pieces, the inside of the fibres. "Best plane": the same pieces, each with the plane that fits the truth best; what is left
inside the fibres is then only their round shape, which a plane cannot follow. "Wrong side": pixels of the strip more than 3 um wrong, for which the
height that our map has within REACH pixels is at least twice as close to the truth: the border runs beside the true one.
The frames were recorded with the specimen drawn once (acquire.render_once); with the kit untouched the same samples give similar errors (results.txt)."""
import matplotlib
import numpy as np
from kit import OUT
from scipy.ndimage import distance_transform_edt, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRIP, REACH = 12, 16                                         # pixels
FINAL_MEAN = 7.1                                              # um, S2-c on the final samples: the sample shown is the one closest to it


def load(task, seed):
    o, quarter = np.load(OUT / f"ours_{task}_{seed}.npz"), OUT / f"truth_{task}_{seed}.npz"
    if quarter.exists():
        truth = np.load(quarter)["truth_um"].astype(float)
    else:
        d = np.load(OUT / f"{task}_{seed}.npz")
        truth = ((d["wd_ground_m"] + d["truth_offset_m"] - d["truth_wd_m"]) * 1e6)[::4, ::4]
    err = o["height_um"][::4, ::4] - truth
    return o, truth, err - err.mean()                         # the scorer does not count an overall shift


def borders(h):
    """Where our map jumps from one piece to the next (inside a piece it is a plane with a slope of less than 0.2)."""
    b = np.zeros(h.shape, bool)
    x, y = np.abs(np.diff(h, axis=1)) > 0.15, np.abs(np.diff(h, axis=0)) > 0.15
    b[:, 1:] |= x; b[:, :-1] |= x; b[1:] |= y; b[:-1] |= y
    return b


def study(task, seed):
    o, truth, err = load(task, seed)
    b = borders(o["height_um"])
    strip = (distance_transform_edt(~b) <= STRIP)[::4, ::4]
    lab = label(~b)[0][::4, ::4]
    floor = truth < np.percentile(truth, 0.5) + 2             # the stub is flat: everything within 2 um of the lowest level
    edge, inside = ~floor & strip, ~floor & ~strip
    yy, xx = np.mgrid[:lab.shape[0], :lab.shape[1]] / 100.0
    left = np.full(lab.shape, np.nan)                         # error of the best plane, inside the fibres
    for k in np.unique(lab[inside]):
        m = inside & (lab == k)
        if k and m.sum() > 20:
            P = np.stack([np.ones(m.sum()), xx[m], yy[m]], 1)
            left[m] = P @ np.linalg.lstsq(P, truth[m], rcond=None)[0] - truth[m]
    ours, near, size = o["height_um"][::4, ::4], np.abs(err), np.abs(err)
    shift, g = np.mean(ours - truth), np.arange(-REACH // 4, REACH // 4 + 1)
    for i, j in ((i, j) for i in g for j in g if i * i + j * j <= (REACH / 4) ** 2):
        near = np.minimum(near, np.abs(np.roll(ours, (i, j), (0, 1)) - shift - truth))
    side = edge & (size > 3) & (near < size / 2)
    rms, share = lambda e: float(np.sqrt(np.nanmean(e ** 2))), lambda m: float((err[m] ** 2).sum() / (err ** 2).sum())
    return dict(task=task, seed=seed, rms=rms(err), inside_rms=rms(err[inside]), plane=rms(left), over10=share(np.abs(err) > 10), floor=share(floor), edge=share(edge),
                inside=share(inside), side=share(side), low=share(side & (err < 0)), a_side=float(side.mean()), a_floor=float(floor.mean()), a_edge=float(edge.mean()), off=float(np.median(err[floor]) - np.median(err[~floor])),
                without=float(np.std(np.where(floor, np.median(err[~floor]), err))))


if __name__ == "__main__":
    R = [study(t, s) for t in ("S2-c", "S2-d") for s in (101, 102, 103, 104)]
    with open("paper_error.txt", "w") as f:
        f.write("""Height error of our map of silk paper, practice samples, um (rms). Made by check_paper.py, which explains the groups.
all = whole map; inside = inside the fibres; plane = inside the fibres, if every piece had the plane that fits the truth best (round shape only);
no floor error = whole map if the floor were right; floor level = our floor minus the true one, against the fibres (median)
shares of the squared error (and of the area): floor, strip along the borders, inside the fibres; >10 = pixels more than 10 um wrong
wrong side = pixels of the strip that belong to the piece next to them (area; of these, share of the error where our map is too low)
task sample   all  inside  plane  no floor error  floor level |  floor (area)  strip (area)  inside |  >10 | wrong side (area; too low)\n""")
        for r in R:
            f.write("{task} {seed}   {rms:5.1f}  {inside_rms:5.1f}  {plane:5.1f}  {without:8.1f}  {off:+14.1f}     | {floor:4.0%} ({a_floor:4.0%})   {edge:4.0%} ({a_edge:4.0%})   {inside:4.0%}   | {over10:4.0%} | {side:4.0%} ({a_side:4.0%}; {low:4.0%})\n".format(**r))
    print(open("paper_error.txt").read())
    seed = min((r for r in R if r["task"] == "S2-c"), key=lambda r: abs(r["rms"] - FINAL_MEAN))["seed"]
    o, truth, err = load("S2-c", seed)
    ours = o["height_um"][::4, ::4]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), constrained_layout=True)
    lim = dict(vmin=truth.min(), vmax=truth.max(), cmap="viridis")
    ax[0].imshow(o["image"][::2, ::2], cmap="gray"); ax[0].set_title("S2-c, silk paper, 200 um wide\nour image in focus everywhere")
    ax[1].imshow(truth, **lim); ax[1].set_title("true height")
    a = ax[2].imshow(ours - np.mean(ours - truth), **lim); ax[2].set_title("ours")
    b = ax[3].imshow(err, vmin=-20, vmax=20, cmap="coolwarm"); ax[3].set_title(f"ours minus true\nRMS error {np.sqrt(np.mean(err ** 2)):.1f} um")
    fig.colorbar(a, ax=ax[1:3], label="height (um)", shrink=0.9); fig.colorbar(b, ax=ax[3], label="um", shrink=0.9)
    for x in ax: x.axis("off")
    fig.savefig("paper.png", dpi=80)
    print("shown: S2-c", seed)
