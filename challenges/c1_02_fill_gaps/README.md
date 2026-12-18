Note of a microscopist of the team: This solution only includes SPM, but not STEM. This does not answer many of the problems to include accurate reconstruction of structural features.

**Answer:** there is now a STEM part on real atomic images, with the atom columns counted before and after filling. The answer is mostly negative: [STEM.md](STEM.md).

# 1.2 Fill the gaps, and choose the lines that the next scan of a living cell can skip

> **Filling the gaps:** our answer is a simple smooth fill. The network we trained is not better (round holes: error 4.2 against 12.9; missing lines: equal; a whole side missing: it leads, but every fill fails).
> **Lines of the next scan:** with a quarter of the lines, choosing them from the previous frames instead of evenly cuts the error by **26 %** on one recording of a slowly changing cell, and by **17 %** on another, **but there only without one broken-off scan; with it the error is 27 % higher**.
> **No sure gain** where the view jumps, where many cells move fast, or on the scans of 2022. In a STEM, skipping whole lines does not pay.

| | |
|---|---|
| Status | partly solved: filling, confidence and next frame done for cells; for STEM a tested, mostly negative answer. No microscope has skipped a line for us: the lines were removed from full scans |
| Data | real: 590 images of living cells by scanning ion conductance microscopy (SICM), [Zenodo 24306933](https://zenodo.org/records/24306933), CC BY-SA 4.0; 76 STEM images of [STEM-Bank-26](https://arxiv.org/abs/2610.36086), CC BY 4.0 |
| Please check first | are the file numbers 001-093, 002-052 (2) and 02-33 really three recordings in time order, and how long is it between two frames? |

![Filled cells](fill.png)
*Examples chosen by rule, not by eye. Row 1: the frame with the median gain of files 001-093. Row 2: the frame where planning does worst in files 02-33: the view had just jumped, and a bright object came in at the top left, where few lines were planned. Rows 3 and 4: of 16 scans with holes, the one with the median ratio of the two errors, and the one where the network is worst. The network paints dark patches; in the last row our smooth fill loses the cell too.*

## The problem
A glass pipette scans a living cell line by line. The challenge asks to fill the gaps, to say how sure each pixel is, and to **predict which lines the next frame can skip**, because the cell moves.

## What we did
1. The first frame is measured on even lines and filled. After that the method sees only its own filled frames, never a full one.
2. For every possible gap it takes the error that straight interpolation would have made there in the last frame, plus a small price for long gaps.
3. It finds the set of lines with the lowest total, measures them, fills the rest, and repeats.

**Our fill:** for skipped lines, straight interpolation plus a little detail (30 %) of the previous frame; for holes, the smoothest surface through the measured pixels (*biharmonic*).

## Results: the next frame
Error of planned lines divided by error of even lines, same number of lines. **Below 1 planning helps.** In brackets the 95 % range.

| Recording, not used for tuning | Frames | 25 % of the lines | 40 % | Frames better (25 %) |
|---|---|---|---|---|
| One cell, June 16-17, 2020, broken-off scan left out | 55 | **0.83** (0.76-0.87) | **0.68** (0.58-0.74) | 96 % |
| One cell, files 001-093 | 79 | **0.74** (0.63-0.85) | 0.77 (0.53-1.02) | 96 % |
| One cell, two jumps, files 02-33 | 26 | 0.87 (0.72-1.15) | 0.97 (0.72-1.30) | 85 % |
| Many cells, fast, files 002-052 (2) | 45 | 0.97 (0.89-1.04) | 0.93 (0.84-1.04) | 60 % |
| 2022, 7 days, faulty images left out | 22 | 1.02 (0.95-1.04) | 1.04 (0.95-1.08) | 55 % |

![Gain](gain.png)
*June 16-17: without the broken-off scan. Diamonds: the typical frame gains more than the average, because a few frames go badly wrong.*

- **Fixed before the ranges of the numbered files were computed** (their averages were known): a gain counts only if the whole range is below 1. So the gain is clear on two of four long recordings at 25 % (June 16-17 and files 001-093), and on one at 40 % (June 16-17). At 50 % of the lines the plan is worse than even lines on files 02-33 (1.14).
- **In lines:** on files 001-093, even spacing needs 33 % of the lines to match the plan with 25 %. On the crowded files 26 %: almost nothing is saved.
- **When it fails:** one frame after a jump has 2.5 times the error of even lines. On the broken-off scan of June 17 it has 2.2 times the error, and this one frame turns the gain of the night into a loss (1.27 at 25 %, 1.46 at 40 %).

## Results: filling one image
Mean squared error x 0.001 on the missing pixels, 16 scans of three days that the network never saw. Lower is better.

| Missing | Straight lines | Smoothest surface | Our network |
|---|---|---|---|
| Random lines, 75 % | 1.9 | **1.8** | 1.9 |
| Five round holes, 11 % | 27.5 | **4.2** | 12.9 |
| Bottom quarter cut off | 53 | 43 | **34** (still useless) |

For holes the smooth surface beats the network in 14 of 16 scans. **Confidence:** the 90 % interval of the network holds 91 % of the true values, but only 72 % when it also sees the previous frame. The smooth fill has no confidence map. All patterns and amounts: [SICM.md](SICM.md).

## Results: STEM
With 12.5 % of the electrons, a faster scan of every line (computed from full scans) finds the atom columns better than skipped lines with our best fill (F1 0.915 against 0.896; 1 is perfect). That fill beat interpolation in a first test (0.896 against 0.807), **not on 20 new sessions** (0.735 against 0.774), and it hides half of the weakened columns without warning. The next frame was not planned for STEM. [STEM.md](STEM.md)

## Why we believe it
- The planning rule uses no network. Its few numbers were tuned on June 4-5 and June 9-11, 2020 only, then frozen. The numbered files were used to train the **network**, so they are new for the rule, not for the network.
- **The numbers are the time order:** in each recording the most similar image is at most 2 numbers away for 98-100 % of the images (by chance 4-12 %). No image repeats one used for tuning.
- The ranges come from redrawn blocks of 6 neighbouring frames (2022: whole days), because neighbours are alike. They do not speak for other cells.

## Limits and open doubts
1. **Two clear gains are few.** We do not know whether the recordings show different cells, or whether the numbered files come from the same experiments as the tuning. *To look at:* the laboratory notes.
2. **The broken-off scan** is left out by a rule that does not look at the error: more than half of its lines are empty (95 %; in every other scan at most 12 %), so there is no true image to compare with. But we made this rule, and the cut of point 4, after a first look at the June and 2022 results.
3. **No safety stop:** after a jump or a broken-off scan the next one should return to even lines. Not built.
4. Three lines are cut at the top and bottom of each scan, because the first often looks faulty. Without the cut the crowded files (0.70 at 25 %) and files 001-093 at 40 % (0.64) pass our rule too, but the gain may come from those lines: we do not claim it.
5. **Lines, not seconds:** uneven jumps may cost time. No SICM expert has judged the filled surfaces.

## How to run it
Images in `data/1.2/Images/`, [kit](https://github.com/KalininGroup/2026_ML_for_Microscopy) in `ext/2026_ML_for_Microscopy`. Python 3: NumPy, SciPy, Pillow, Matplotlib; PyTorch and scikit-image for the holes.
```bash
cd challenges/c1_02_fill_gaps
python next_frame_undated.py > results/next_frame_undated.txt   # numbered files; 3 min, one core
python holes.py > results/holes.txt                             # 16 scans with holes; 30 s
python figure_fill.py > results/figure_fill.txt                 # both figures
```
These three were run for this page; the rest is in [SICM.md](SICM.md).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
SICM images: Z. Ayar, M. Penedo, J. Shi, B. Drake, G. Fantner (the figures contain them, CC BY-SA 4.0). Challenge and kit: Zahra Ayar Dulabi. STEM images: G. G. Hollyer and E. A. Stach.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
