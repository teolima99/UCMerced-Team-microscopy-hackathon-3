# %% [markdown]
# # 3.19 Know when to stop
# Carbide area fraction from SEM views of one region, an error bound, and a decision: accept, ask for another recorded view, or abstain.
# The specimen that is measured is never used for training. The first part is our **first version, the blind result**. The last part is a version corrected
# **after we had seen the errors of the first one on these same specimens**: it is not a blind result. Set `DATA` to the `processed` folder made by the starter's `download_data.py`.
# %%
import os
import pandas as pd
from run import evaluate, policies
from budgets import budgets
from figure import draw
from reliable_sem.core import Dataset
DATA = os.environ.get("DATA_319", "data/processed")
pd.set_option("display.width", 200, "display.max_rows", 100)
# %% [markdown]
# ## Decisions first, labels afterwards
# The images come one at a time from the starter's `Replay`, which holds no labels. `bound` is the error bound in percentage points; a measurement is accepted when it is at most 5.
# %%
steps, trace, masks = evaluate(DATA, flat=False)
trace.round(2)
# %% [markdown]
# ## Against fixed acquisitions, random upgrades and the training average
# Cost is dwell per pixel in microseconds, summed over the views. Error is averaged over the accepted regions of each specimen, then over specimens.
# Rule A is the rule of this first version: it accepts nothing. Rule B was added later and is shown only for comparison.
# %%
result, _ = policies(steps)
pd.DataFrame(result).T[["mae", "per_specimen", "interval", "coverage", "accepted", "wrong_stops", "cost"]]
# %% [markdown]
# ## Random upgrades at several budgets
# In every specimen, k of the 4 regions also get the long BSE image: those with our largest error bound, or k at random (seeds 0-19).
# %%
budgets(steps)
# %% [markdown]
# ## Where one more view helped
# Error with each set of views minus the error with low BSE alone, in points (negative = the extra view helped).
# %%
t = steps.pivot(index="roi", columns="views", values="error"); t.sub(t["bse_low"], axis=0).round(1)
# %% [markdown]
# ## After the correction (not blind)
# The first version took the dark etched trenches for one of the two phases. Here the two main greys are read on the flat parts of the image only. Rule B was also added at this stage.
# %%
steps2, trace2, masks2 = evaluate(DATA)
result2, _ = policies(steps2)
pd.DataFrame(result2).T[["mae", "per_specimen", "interval", "coverage", "accepted", "wrong_stops", "cost"]]
# %%
trace2.round(2)
# %%
draw(steps, masks, Dataset(DATA), "result.png", steps2);
from IPython.display import Image; Image("result.png")
