# 3.19 Know when to stop: is one quick SEM image enough to measure the carbides?

> **In one sentence:** can a program measure the carbide fraction of cast iron and know when its number is good enough? On specimens it never saw, one quick image gives a mean error of **8.8 points** (starter: 15.7; always answering the training average: 14.3),
> but with three specimens this gain is not proven, and **the program does not know when to stop**: it accepts none of the 12 regions, although 7 were good. Adding images to the quick one helped clearly in 1 region of 12 and brought none of the 5 bad ones within the limit.

| | |
|---|---|
| Status | partly solved: measurement better on average, not in every specimen; decision to stop no |
| Data | real: 48 SEM images, 12 regions, 3 specimens of high-chromium cast iron, with masks corrected by experts |
| Checked by a microscopist of the team | the dark etched trench around a carbide belongs to the carbide, but the carbide should not be measured quantitatively there: the trenches are likely step bunches. The expert's masks seem to count trench pixels as carbide, so our as-cast numbers probably include them (our reading, see Results) |

## The problem
The share of the surface covered by eutectic carbides helps explain how cast iron resists wear. For each region four recorded images exist: backscattered (BSE) and secondary electrons (SE), each with a short (0.3 or 0.5 µs) and a long (10 µs) time per pixel. The program sees them one by one. It gives the carbide fraction and an error bound, then accepts, asks for another image, or abstains. We call a result wrong when it is more than 5 percentage points off.

## What we did
1. **Read the two main greys of each image** (meant to be carbide and matrix), so that contrast settings matter less.
2. **Mark the carbide pixels** with a random forest, a simple learned classifier, from grey level and roughness at several scales.
3. **Give an error bound:** the area where the classifier is unsure, times a safety factor measured on the two training specimens.
4. **Decide:** start with the cheapest image and accept if the bound is at most 5 points. Otherwise ask for the next one; abstain when none is left.

## Results
One whole specimen is kept out of training in turn. Error: distance from the expert's fraction in percentage points, averaged over specimens (low is good). Cost: time per pixel in µs, summed over the images used.
**This is our first version, measured before we had seen any held-out result.**

| Policy | Error | As-cast / Q980 0 h / Q980 9 h | Accepted | Wrong among them | Cost |
|---|---|---|---|---|---|
| Always answer the training average | 14.3 | 17.9 / 8.3 / 16.5 | 12 | 12 | 0 |
| Starter (Otsu threshold), short BSE | 15.7 | 15.4 / 18.9 / 12.7 | 12 | 9 | 0.4 |
| **Ours, short BSE only** | **8.8** | 18.2 / 5.1 / 3.2 | 12 | 5 | 0.4 |
| Ours, short BSE and SE | 9.4 | 21.3 / 3.8 / 3.2 | 12 | 6 | 0.8 |
| Ours, all four images | 10.0 | 22.0 / 4.8 / 3.4 | 12 | 6 | 20.8 |
| Our stopping rule | - | - / - / - | 0 | 0 | 20.8 |
| Perfect stopping (knows the answer) | 2.3 | 1.8 / 3.3 / 2.0 | 7 | 0 | 8.9 |

![Result](result.png)

*All points and solid lines are the blind version; "low" and "high" mean short and long time per pixel. Left: error as images are added; it does not fall. Middle: our bound against the true error; a region in the green zone would be accepted, and there is none. Right: the worst region; the black band is the etched trench, yellow is the expert's edge, cyan is ours.*

**What it says**
- **The gain comes from two specimens.** In the as-cast one we are worse than the starter (18.2 against 15.4) and no better than the training average. One region does most of the damage (8 % against the expert's 62 %): the program took the dark etched trenches for one of the two phases. A microscopist of the team confirms the trench belongs to the carbide, but no quantitative measurement of the carbide should be made there (likely step bunches). The expert's masks seem to count the trench as carbide: in the corrected version, 28-50 % of the as-cast area that the expert marks as carbide and we miss has the grey of the trench (`check.py`). In our reading, the as-cast fractions and errors on this page therefore include an area that should not be measured; we did not measure how much, nor recompute them without it.
- **The rule is useless as it is.** Its error bound is never below 13 points, so it buys all images and accepts nothing.
- **The bound does not choose better than chance, but this test could hardly show it.** If 1, 2 or 3 of the 4 regions of each specimen get the long BSE image too, those with the largest bound give 9.0, 9.3 and 9.4 points, random ones (20 seeds) 9.1, 9.3 and 9.5 on average. Even a perfect choice would reach only 8.7, against 8.8 with no extra image.

### When does another image help?
Error of each region in points as images are added (blind version; `decision_trace.csv`). A region is good below 5.

| Region | Quick BSE | + quick SE | + long BSE | + long SE | |
|---|---|---|---|---|---|
| Q980 0 h, overview, Nital | 10.7 | **5.2** | 9.6 | 8.6 | the only clear help, still not good |
| As-cast, overview, Nital | **1.7** | 6.8 | 8.1 | 7.7 | good result spoiled |
| As-cast, overview, Vilella | 5.8 | 9.5 | 11.6 | 11.8 | worse |
| As-cast, detail, Vilella | 11.6 | 13.3 | 12.5 | 11.6 | no help |
| As-cast, detail, Nital | 53.6 | 55.6 | 54.5 | 56.8 | no help: wrong phase |
| Q980 9 h, overview, Vilella | 6.7 | 7.0 | 7.7 | 7.7 | no help |
| the other six | 0.2 to 4.9 | 0.5 to 4.4 | 0.3 to 4.6 | 0.5 to 4.7 | good before and after; changes below 1 point |

**So, with our method, more images of the same place rarely repair a bad measurement**: the error seems to come from how the greys are read, not from noise. This holds for images *added* to the quick BSE one. The quick SE image *alone* would read the first region of the table right (below 1 point instead of 10.7), but it is worse than quick BSE in 9 regions of 12 (`notebook.ipynb`).

### After a correction: 6.0 points, not blind
We saw the trench error **on the held-out specimens**, then changed the method: the two main greys are now read on the flat parts of the image only. **So the 6.0 does not count as a result under the rules of the challenge.** It shows what the trenches cost; only a new specimen can confirm it.

- Short BSE: **6.0** points (8.9 / 5.7 / 3.4); three random starts give 6.0, 5.8 and 5.7. The as-cast specimen improves, but the regions more than 5 points off go from 5 to 7.
- The rule now accepts 4 regions, all of one specimen, and 2 of them are wrong (by 5.2 and 7.8 points).
- The remaining error is mostly not noise. In the as-cast specimen 28-50 % of the missed area is etched trench, which should not be measured (see above), so part of this error may not be a real carbide error; in the Q980 9 h overviews about 80 % has the grey of the matrix.

## Why we believe it, and how far
- **Not luck of the random start:** three runs of the blind version give 8.8, 8.9 and 8.7 points, always with 0 regions accepted.
- **Three specimens are few.** The 95 % interval of the 8.8 goes from -11.5 to 29.2, and that of the gain over the training average (5.4 points) from -12.2 to 23.1.

## Limits and open doubts
- **There are 6 places, not 12:** each was imaged after two etchings.
- **How good is the reference?** Between the two etchings the expert's fraction changes by 0.0-3.1 points, but in the as-cast specimen the two masks overlap poorly (IoU 0.47 and 0.64, against 0.74-0.95 in the others) after a simple shift.
- **No guarantee on the bound.** It held in 11 regions of 12 (10 after the correction), because it is wide. With only two specimens to set it, no method can promise more than 2 times out of 3.
- **Is the matrix-grey area marked as carbide in the Q980 9 h overviews really carbide?** If not, the two "wrong" values accepted after the correction may be right.
- **"Blind" has a limit:** we looked at all images and masks before designing the method, but at no held-out error before the 8.8.

## How to run it
From the repository root, with Python and numpy, scipy, scikit-learn, pandas, matplotlib, pillow:

```
git clone https://github.com/DL4EM/michack3-reliable-sem ext/michack3-reliable-sem
cd ext/michack3-reliable-sem && pip install -r requirements.txt && python scripts/download_data.py && cd ../..
export PYTHONPATH=$PWD/ext/michack3-reliable-sem/src D=$PWD/ext/michack3-reliable-sem/data
cd challenges/c3_19_know_when_to_stop
python run.py $D/processed out_first 0 first    # the blind version, 8.8 points; several minutes
python budgets.py out_first                     # random upgrades
python run.py $D/processed out                  # after the correction, 6.0 points
python check.py $D/processed out                # where its errors sit
python figure.py $D/processed out_first out     # result.png
python repeat.py RAW $D/selection.csv           # the two etchings; RAW = folder with the dataset's Masks/
```

`notebook.ipynb` shows both versions, the blind one first; `decision_trace.csv` (blind) and `decision_trace_corrected.csv` list every decision.

Run again from a clean copy: the blind version (three random starts), `budgets.py`, `figure.py` and the whole notebook. The other programs were run on saved results only.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: Bachmann, Stiefel, Müller, Mücklich 2026, [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0.
- Starter, baselines and data preparation: B. Kazimi, [michack3-reliable-sem](https://github.com/DL4EM/michack3-reliable-sem), MIT.
- Error bounds for grouped data: Lee, Barber, Willett, [arXiv 2306.06342](https://arxiv.org/abs/2306.06342) (method section read). The "2 out of 3" is our calculation from their formula.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
