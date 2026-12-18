# %% [markdown]
# # 1.18 Can we trust the atoms?
# Four ways to measure the same atomic columns, scored with the organisers' own code:
# **raw** (their finder on the noisy image), **gaussian** (after smoothing), **cleaned** (after our network's cleaning), **direct** (the network gives columns, not a picture).
# The network was trained only on random scenes of ours. Method and thresholds were frozen on the validation set before these images were run.
# %%
import numpy as np, matplotlib.pyplot as plt
from evaluate import load, methods, localization_metrics, pooled, selective_curve, match_coordinates
C = dict(raw="#257de0", gaussian="#f47230", cleaned="#00b894", direct="#f2a600")
def run(which):
    rows = {k: [] for k in C}; keep = []
    for name, img, ref, noise in load(which):
        M = methods(img); keep.append((name, img, ref, noise, M))
        for k, v in M.items(): rows[k].append(dict(localization_metrics(v["xy"], ref), image_confidence=v["image_confidence"], image_id=name, noise=noise))
    return rows, keep
def table(rows):
    print(f"{'':10s}{'F1':>8s}{'precision':>11s}{'recall':>8s}{'error px':>10s}{'images with F1 < 0.8':>23s}")
    for k, r in rows.items(): p = pooled(r); print(f"{k:10s}{p['f1']:8.3f}{p['precision']:11.3f}{p['recall']:8.3f}{p['mean_error_px']:10.2f}{sum(q['f1'] < .8 for q in r):15d} of {len(r)}")
# %% [markdown]
# ## Synthetic test images (variants of a base scene never cross the splits)
# %%
R, K = run("test"); table(R)
# %% [markdown]
# ## Where each method fails: by noise level
# %%
L = sorted({q["noise"] for q in R["raw"]}, key=lambda n: -pooled([q for q in R["raw"] if q["noise"] == n])["f1"]); fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k, r in R.items():
    P = [pooled([q for q in r if q["noise"] == n]) for n in L]
    for a, m in zip(ax, ("f1", "mean_error_px")): a.plot(range(len(L)), [p[m] for p in P], "o-", color=C[k], lw=2, label=k)
for a, t in zip(ax, ("F1", "position error, pixels")): a.set_xlabel("noise level, from the easiest to the hardest for the raw image"); a.set_ylabel(t); a.grid(axis="y", color="#e6e6e6"); [a.spines[s].set_visible(False) for s in ("top", "right")]
ax[0].legend(frameon=False); plt.tight_layout(); plt.show()
# %% [markdown]
# ## Does the confidence find the failures? Keep only the most confident images
# %%
for k in ("cleaned", "direct"):
    f = np.array([q["f1"] for q in R[k]]); c = np.array([q["image_confidence"] for q in R[k]]); o = np.argsort(-c)
    print(k, "| share of images kept, F1 of those, failures among them:", "; ".join(f"{int(100*s)} %: {f[o[:int(s*len(f))]].mean():.3f}, {(f[o[:int(s*len(f))]] < .8).sum()}" for s in (.25, .5, .75, 1)))
# %% [markdown]
# ## Experimental images (10)
# %%
Rx, Kx = run("experimental"); table(Rx)
d = []
for *_, M in Kx: a, b = M["raw"]["xy"], M["cleaned"]["xy"]; p, e = match_coordinates(a, b); d.append((len(b) - len(p), len(a) - len(p), e.mean()))
print("cleaning against raw, per image: %.1f columns appear, %.1f vanish, the others move by %.2f px" % tuple(np.mean(d, 0)))
# %%
name, img, ref, _, M = Kx[int(np.argmin([q["f1"] for q in Rx["cleaned"]]))]; fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
for a, (k, v) in zip(ax, M.items()):
    a.imshow(img if k in ("raw", "direct") else v.get("clean", M["direct"]["clean"]) if k == "cleaned" else img, cmap="gray"); a.scatter(*ref.T, s=60, fc="none", ec="#f2a600", lw=1); a.scatter(*v["xy"].T, s=8, color="#ec4647"); a.set_title(f"{k}: F1 {localization_metrics(v['xy'], ref)['f1']:.2f}", fontsize=10); a.axis("off")
fig.suptitle(f"{name}, the experimental image where cleaning did worst (rings: reference, dots: found)", fontsize=10); plt.tight_layout(); plt.show()
# %% [markdown]
# ## Are the vanished columns gone from the cleaned image?
# The finder ignores every peak below 25 % of the brightness range. Same images, same finder, with the limit at 1/16 (about 6 %).
# The lower limit was chosen after looking at these 10 images: it explains the loss, it is not a blind score.
# %%
from limit import ways, scaled, inside
from scipy.ndimage import maximum_filter
Wx = [(r, *ways(i)) for _, i, r, _, _ in Kx]
print(f"{'':10s}{'limit':>8s}{'missed':>8s}{'extra':>7s}{'F1':>8s}{'error px':>10s}{'F1 without 3 px border':>24s}")
for k in Wx[0][1]:
    p = pooled([localization_metrics(w[k], r) for r, w, _ in Wx]); q = pooled([localization_metrics(inside(w[k]), inside(r)) for r, w, _ in Wx])
    print(f"{k[0]:10s}{k[1] if k[1] == '-' else format(k[1], '.2f'):>8s}{p['fn']:8d}{p['fp']:7d}{p['f1']:8.3f}{p['mean_error_px']:10.2f}{q['f1']:24.3f}")
lost = []
for r, w, c in Wx:
    B = scaled(c); peaks = np.argwhere(B == maximum_filter(B, 3))[:, ::-1]
    for k in set(range(len(r))) - set(match_coordinates(w["cleaned", .25], r)[0][:, 1]): d = np.hypot(*(peaks - r[k]).T); lost.append((d.min(), B[tuple(peaks[d.argmin()][::-1])]))
lost = np.array(lost); print(f"columns lost after cleaning: {len(lost)}; with a local peak within 2 px in the cleaned image: {(lost[:, 0] <= 2).sum()}; height of these peaks {lost[:, 1].min():.2f} to {lost[:, 1].max():.3f} (limit 0.25)")
# %% [markdown]
# ## What it says
# * On noisy synthetic images cleaning helps a lot. On the experimental images the same finder finds slightly fewer correct columns after smoothing or cleaning than before. The missing columns are still peaks in the cleaned image: they lie under the finder's brightness limit. With a lower limit most come back, and the better positions stay. On noisy images a lower limit invents columns (`limit.py unused`, 200 new scenes), so it is not a better setting.
# * Reading the columns directly, without a picture in between, is the best of the four on both sets; on the experimental images more than half of its lead comes from spots cut by the frame.
# * Only one image of 252 fails, so the confidence is hardly tested as an alarm. On the 10 experimental images it does not rank them.
# * The author of the scene generator had seen the 10 experimental images once before writing it; they were not used to train or tune.
