# %% [markdown]
# # 1.20 Distances between atomic columns in In2Se3
# Atomap fits one Gaussian per column, one column at a time. In these images the tails of the neighbours overlap, and the outer selenium has indium on
# one side only, so it is pulled inwards and the van der Waals gap looks too wide. Here all the columns of the image are fitted together.
# %%
import json, numpy as np, matplotlib.pyplot as plt
from data import split, image, labels, meta, ROOT, PX
from distances import errors, NAMES
from methods import RUN
from evaluate import run
val = split()[1]; i = max(val[:40], key=lambda k: float(meta()[k]["blur_sigma_A"])); I, L = image(i), labels(i); print("validation image", i, "with", len(L), "columns, blur", meta()[i]["blur_sigma_A"], "A, thickness", meta()[i]["thickness_nominal_nm"], "nm")
# %% [markdown]
# ## One strongly blurred image
# Arrows: error of each column, 20 times enlarged. Atomap is started from our columns, to be fair to it. Printed below: how far the outer selenium columns are
# moved, on average, towards the indium of their own layer packet.
# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
for a, how, name in zip(ax, ("ours", "crystal", "atomap_start"), ("ours, free columns", "ours, tied to the crystal", "Atomap")):
    r = run((how, i)); p = np.array(r["p"]); g, e, _ = errors(r); a.imshow(I, cmap="gray")
    for row in r["rows"]:
        q = p[int(row[7])]; t = L[np.argmin(((L[:, :2] - q) ** 2).sum(1)), :2]; d = (q - t) * 20; a.arrow(*t, *d, color="#f2a600", width=.5, head_width=3)
    a.set_title(f"{name}: gap {e[g == 3].mean():+.1f} pm", fontsize=11); a.set_xlim(0, 255); a.set_ylim(255, 0); a.axis("off")
    S, N = L[L[:, 2] == 1, :2], L[L[:, 2] == 0, :2]; near = N[((S[:, None] - N[None]) ** 2).sum(2).argmin(1)]; s = []
    for row in r["rows"]:
        q = p[int(row[7])]; k = ((S - q) ** 2).sum(1).argmin(); w = near[k] - S[k]
        if row[1] == 1 and row[5] >= 12: s.append((q - S[k]) @ w / np.linalg.norm(w) * PX)
    print(f"{name:28s} outer selenium moved {np.mean(s):+.1f} pm towards its indium ({len(s)} columns)")
plt.tight_layout(); plt.show()
# %% [markdown]
# ## The 150 test images (run once, after all choices)
# %%
T = json.load(open(ROOT / "outputs/1.20/distances_test.json")); row = "{:30s}{:>16s}{:>16s}{:>16s}{:>16s}".format
print("error of the image mean, pm (mean +- spread over the images)"); print(row("", *NAMES))
for h, name in (("three", "ours, free columns"), ("crystal", "ours, tied to the crystal"), ("learned", "trained network"), ("atomap_start", "Atomap, from our columns"), ("atomap", "Atomap alone")):
    if f"{h}/gap" in T: print(row(name, *[f"{T[f'{h}/{k}']['image_mean']:+.2f} +- {T[f'{h}/{k}']['image_sd']:.2f}" for k in NAMES]))
# %% [markdown]
# ## Limits
# * All the images come from one simulated cell of one crystal. Nothing was tried on a real image or on Bi2Te3.
# * The tied version draws columns towards a perfect crystal, and the truth here is a perfect crystal. `planted.py` shows that it hides part of a small real displacement:
#   use it for average distances, and the free version to look for a single displaced column. The README has the numbers, also for the network.
