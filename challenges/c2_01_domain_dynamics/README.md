# 2.1 Ferroelectric domain walls in PZT: which ones move, and can we forecast them?

> **In one sentence:** no, we cannot forecast them reliably: in the blind test every model was worse than "nothing moves" (best 2.83 against 2.46 µm² of wrong area).
> After correcting an error in our code, a second look at the same test gave 2.24 against 2.46: ratio 0.91, 95 % interval 0.64 to 1.29, so no proven gain.
> What we can describe: inside the central grain the walls retreat by about 650 nm, while the line on its upper rim stays still. A microscopist of the team says that this line is most likely only the edge between two grains, so we do not count it as a wall held by the grain boundary.
> **Local strain, which the task also asks about, is not measured.** But the surface itself changes: at that rim this grain rises by at least 50 nm above its neighbour. The cause is not known.

| | |
|---|---|
| Status | forecast: negative; behaviour of the walls: described on one area; strain: not measured |
| Data | real: series HH of the challenge, 39 piezoresponse (PFM) images of 10 µm, 5.8 min each, tip bias rising from 1 to 11.5 V with small steps back. Read from the organisers' GIF, not from the raw files |
| Please check first | why does the surface rise at the upper rim of the central grain (second figure): real strain, or an artefact? |
| Checked by a microscopist of the team | the still line on that rim is most likely the edge between two grains, not a domain wall held there |

![Main result](result.png)
*a: colour = last image in which a point had not switched, over the topography. b: forecast of the last image, made 17 images earlier. c: mean retreat per image. d: error of five forecasts. b and d show the second look, not the blind test.*

## The problem
A biased tip scans the same area again and again, and the domains that the field does not favour shrink. The challenge asks what governs the motion and, ideally, a model that predicts it.

## What we did
1. Turned the GIF colours back into amplitude and phase. A pixel is 40 nm, about twice the real one.
2. Gave each point a state, switched or not, from the sign of amplitude x cos(phase), after smoothing and drift correction (1.5 pixels in total).
3. Learned from images 0-21 only, then forecast images 22-38 from image 21 and the bias programme.

## Results
**Forecast of images 22-38** (area with the wrong state, mean over the images, µm²; low is good)

| | Blind test | Second look, after the correction |
|---|---|---|
| **Nothing moves (baseline)** | **2.46** | **2.46** |
| One constant speed | 3.81 | 3.81 |
| Constant speed of each piece of wall | 3.02 | 2.35 |
| The same, slowing with time | 2.84 | 2.24 |
| Learned (gradient boosting) | 2.83 | 2.85 |

The error: walls that never moved were given 3 nm per image. With less smoothing of the images the corrected model loses again (2.63 against 2.51).

**The test is weak in both directions:** the interval (0.64 to 1.29) allows a forecast 36 % better or 29 % worse than "nothing moves". Shorter forecasts, 8 images ahead, were not part of the planned test and carry no claim: the learned model errs less than "nothing moves" from four starts (images 18, 24, 27, 30: 2.05, 1.12, 0.94, 1.15 against 2.18, 1.35, 1.35, 1.48 µm²) and more from one (image 21: 1.69 against 1.38).

**Which walls move** (images 10 to 38, median retreat; "still" = less than 2 pixels, 80 nm)

| Walls | Retreat | Still |
|---|---|---|
| Inside the central grain | 652 nm | 17 % |
| Central grain, upper rim | 0 nm | 74 % |
| Striped grain, lower left side | 0 nm | 93 % |
| Striped grain, side to the central grain | 40 nm | 62 % |
| Central grain, left side | 80 nm | 40 % |
| Striped grain, right end | 432 nm | 13 % |
| Central grain, right side (18 pixels) | 1736 nm | 0 % |

So the line stays still on some grain boundaries and moves on others: "grain boundaries hold the walls" is not a rule here. On the upper rim the still line is most likely only the edge between two grains (a microscopist of the team). Our reading: the same may hold for the other still lines on grain borders, such as the lower left side of the striped grain, so the table does not show that any wall is pinned.

**A grain that rises (open observation).**

![Surface height](height.png)
*Left and centre: first and last height image, same colour scale. Right: how far the central grain stands above its upper right neighbour, just below the blue line and 1.2 to 2 µm further down. Both sides are taken in the same vertical line, because the images had been levelled line by line.*

In images 0-9 the two grains are level at the rim (-2 nm). The step jumps from 2 to 15 nm between images 10 and 11, while the voltage goes **down** from 5.5 to 5 V. It reaches 51 nm at image 21, then grows slowly to 57 nm, while the voltage rises from 8.5 to 11.5 V. From image 18 part of the rim is at the end of the colour scale, so the true step is larger. Further down, where the scale is never full, the curve has the same shape (-2 to 44 nm).

Every vertical scan line has mean and slope close to zero in these images. So **heights of distant places cannot be compared**: where one grain rises, levelling alone makes the others sink. Only the sharp step at the rim is safe.

We do not know the cause: strain, an electrostatic force on the tip or a change of the tip are all possible. By image 10 the switched share of the grain had already gone from 48 to 75 %, with almost no change in height. *Question for a PFM expert: real strain, or an artefact?*

**Slowing.** At 8.5 V the mean retreat falls at successive visits (10.7 to 3.0 nm per image), but not at 9 V once the still walls are left out. We cannot say why ([NOTES.md](NOTES.md)).

## Why we believe it, and how far
- **The still rim does not depend on our drawing:** with its corners moved at random by 3 pixels, 200 times, the median retreat stays between 0 and 40 nm. The same curve placed elsewhere in the central grain finds still walls in 1 % of cases, but anywhere in the image in 24 %: still walls are common.
- **It is most likely no pinned wall:** a microscopist of the team takes it for the edge between two grains. Our data fit this: the neighbouring grain had already switched in the first image, and we never saw a wall arrive there and stop.
- **The GIF is good enough for this:** a simulated disc with the noise of the data, passed through the same colours, keeps its radius. The organisers' notebook uses one colour scale for all images, so a step in one image can be compared with a step in another ([NOTES.md](NOTES.md)).
- **Literature:** in 50 nm PZT films, [Bhattacharya and Higgins](https://arxiv.org/abs/1001.0099) report strong pinning at grain boundaries and weak pinning inside. Ours is a ceramic with larger grains.

## Limits and open doubts
1. **The rim:** look at the raw amplitude, the height before levelling and, if recorded, the lateral signal.
2. **Odd and even images differ** at the end (-0.3, 10.0, -0.5, 8.1 nm). Up and down scans? All visits at 8.5 V are even images, all at 9 V are odd.
3. **Series CC and DD were left out.** There the signal shifts with the bias and the whole image can change sign, so our rule cannot separate electrostatic force from polarisation. They do contain real wall motion (CC, first 20 images): somebody should analyse them.
4. Grain outlines were drawn by hand and all images had been seen before the models were built. One area, one sample. No creep law could be measured.
5. The [raw files](https://doi.org/10.5281/zenodo.23320089) have twice the resolution; we could not download them.

## How to run it
Python 3 with NumPy, SciPy, pandas, Pillow, Matplotlib, scikit-image, scikit-learn. One core, about 2 minutes:
```bash
git clone https://github.com/KalininGroup/2026_ML_for_Microscopy
bash run.sh "2026_ML_for_Microscopy/2. Physics Discovery/2.1 Physics of Ferroelectric Domain Dynamics/output"
```
It writes `results/`, `result.png` and `height.png`. Run again from a clean copy, with the same numbers (learned model: up to 0.03 µm² of difference with the library versions). The blind test is kept in `results/test_first_run.json`; `run.sh` gives the second look.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: Roger Proksch, "Time-Resolved PFM Images of Ferroelectric Domain Switching in PZT Ceramics", [doi:10.5281/zenodo.23320089](https://doi.org/10.5281/zenodo.23320089), CC BY 4.0; `result.png` and `height.png` show frames of it. Notebook and GIFs: Newsha Javanmardi, [Kalinin Group repository](https://github.com/KalininGroup/2026_ML_for_Microscopy) (MIT).
- Creep law tried: [Tybell et al. 2002](https://arxiv.org/abs/cond-mat/0203381).
- Abstract only: wall motion depends on the local ferroelastic configuration, [Barakati et al. 2025](https://arxiv.org/abs/2505.24062).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
