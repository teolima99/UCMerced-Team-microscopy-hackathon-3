# 1.12 Is this silicon image good, and is the tip still sharp?

> **In one sentence:** our proposal is **one grade from 0 to 100 as the reward, on raw images only**, and beside it **one sharpness number as the tip alarm**: the grade ranks crisp real scans (79-81) above smeared ones (61-67), but it does not see a blunter tip; sharpness does (tip 20 nm rounder: 15 of 15 scans, from 3 runs, wear simulated).
>
> **Two limits to know first.** (1) **Smoothing fools the grade:** smoothed along the line, all 24 smeared scans get a better grade (Bob 65 to 77), so it must never compare images with different filters. (2) **It notices a slow feedback only because of how its formula aligns the forward and backward images:** it then falls in 40 of 40 scans, but with exact alignment it would rise at first, like plain correlation. It has not been tried in a real tuning loop.

![Crisp and smeared real scans with their grades, and the same scan with three simulated faults](grades.png)

*Data: Nanosurf. Top: the real scans with the highest and the lowest grade of the 40, not picked by eye. Top right: all 40 real scans with the feedback slowed in software. Bottom: three faults simulated on the crisp scan (83 and -2.31 before). Bottom right is the failure of the grade: the tip is blunter and it stays at 83. Heights are levelled line by line.*

| | |
|---|---|
| Status | Partly solved. The grade is checked on saved real scans; **as a reward it is a proposal: no real tuning was tested**; tip wear exists only in simulation |
| Data | 40 real silicon scans from Nanosurf in 5 runs (forward and backward image each); faults added by us |
| Please check first | Would you rank these runs as the grade does: Diana (80), Clara (74), Bob (65-66), Albert (63)? Nobody has graded them by hand |

## The problem
Flat silicon is almost as smooth as the instrument is noisy, so a sharp-looking image may be pure noise. An AFM that tunes itself needs a number saying "this scan is good", and a warning when the tip is worn.

## What we did
1. **A colleague** built the first solution (folder `first_version/`, unchanged): the file reader, the 0-100 score from forward and backward scans, and a network that recognises artificial defects. We reproduced all 40 scores.
2. **Two repairs, same formula.** *Level each line:* line jumps and drift counted as surface, and inside each run the score followed them (rank correlation 0.79 to 1.00). *Use nanometres:* a small constant in the formula acted like 0.1 nm of noise.
3. **Sharpness (log2)**: the power that both directions share in fine detail (8-14 nm) against coarse detail (25-100 nm), read across the scan lines, where the feedback delay does not act. Alarm: a fall of more than 0.43 below the first three scans of the run.
4. Two numbers say *why* a grade is low: **noise** (nm, the height the two directions do not share) and **delay** (nm, the distance between them).
5. We changed real scans in known ways and watched which number moves.

## Results
**Real runs** (means of 8 scans). The grain of the silicon is the picture's own measure of smear; no number uses it.

| | Diana | Clara | Bob 1 / 2 | Albert |
|---|---|---|---|---|
| Grain along / across the line (nm) | 7.9 / 6.4 | 9.4 / 7.1 | 11.0 / 6.5, 10.6 / 6.2 | 12.4 / 6.7 |
| **Grade (0-100)** | **80** | 74 | 65 / 66 | 63 |
| Forward-backward correlation (simple rival) | **0.94** | 0.89 | 0.91 / 0.91 | 0.86 |
| Noise (nm) | 0.053 | 0.065 | **0.041 / 0.041** | 0.062 |
| Delay (nm) | **2.6** | 3.1 | 5.0 / 4.8 | 6.0 |

**Do not use noise as the reward:** it prefers the smeared Bob to the crisp Diana, and it "improves" in 40 of 40 scans when the feedback is slowed.

**As a reward, against the simple rival.** How many of the 40 real scans are judged *better* after the change; the right answer is 0.

| Change | Grade | Correlation | Noise |
|---|---|---|---|
| Feedback slower by 1 or 2 nm | **0** (70 to 68 and 64) | 40 (0.901 to 0.905 and 0.904) | 40 |
| Feedback slower by 4 nm | **0** (to 44) | 0 (to 0.891) | 40 |
| Image smoothed afterwards, 2 nm along the line | 26 | 40 | 40 |

The 26 are not random: they are all 24 scans of the smeared runs (Bob 65 to 77, Albert 63 to 69) and 2 of Clara; the grade of Diana falls (80 to 72). After smoothing, Bob stands above Diana (`smooth_check.py`).

Averaging two scans should raise the grade: it does in 20 of 20 comparisons, and so does the correlation.

**As a tip alarm, against the simple rival.** Change divided by the normal scan-to-scan spread; in brackets, alarms in 15 scans.

| Fault (simulated) | Grade | **Sharpness** | Same ratio from one image |
|---|---|---|---|
| Tip 10 nm rounder | 0.0 | -2.5 (0) | -2.8 (2) |
| Tip 20 nm rounder | -0.2 | **-7.1 (15)** | -8.0 (15) |
| Flat end, radius 5 nm | -4.1 | **-31.8 (15)** | -31.3 (15) |
| Noise x 1.5 / x 3 | -10.9 / -32.0 | 0.0 / -0.1 | +1.6 / +7.1 |
| No fault, false alarms | | 0 of 15 | 0 of 15 |

Using both directions does not find wear better than one image does. What it adds is that noise does not move the number; with one image, noise raises it and could hide wear. Other faults: [NOTES.md](NOTES.md).

## Why we believe it
- **We know why the grade reacts to a slow feedback.** It aligns the two directions by phase correlation, which removes a plain shift (11 nm: grade 69.7 to 69.6) but not a delay that differs from detail to detail; what is left counts against the image. With a better alignment the grade loses this: it prefers Bob to Clara and rises at 1 nm, like the correlation. So keep this alignment. It is a property of the formula, not a direct measure of smear: watch the delay as well.
- **The texture is silicon, not noise:** it returns in the next scan of the same place (correlation 0.944, predicted 0.955 from single scans, 16 pairs; in 5 more pairs, with the first scan of a run and strong drift, 0.87-0.95). See [c112_quality.png](c112_quality.png).
- The tip alarm does not depend on the two runs that set its limit: all 10 choices of two runs find the 20 nm rounder tip in 15 of 15 without a false alarm (`grade_test.py`, part 4).

## Limits and open doubts
- **The scale was set by hand** (weights and curves of the formula). The grade ranks scans; 80 has no absolute meaning, and below about 35 it no longer tells bad from worse.
- **No real tuning was tested:** gain, speed and force were never varied on purpose, and the runs differ in probe calibration and setpoint. The slower feedback is a simple filter. Needed: one place at several gains.
- **Grade raw images only, with the filter settings fixed:** a tuning loop that may also change a filter could learn to smooth. Sharpness does not notice smoothing along the line.
- **No worn tip in the data.** We cannot give a radius in nm or a replacement limit. A microscopist of the team expects a tip rounded by use; on smooth samples the literature also reports flat ends ([Vorselen 2016](https://doi.org/10.1038/srep36972), whose own tips are silicon nitride in contact mode, not ours). Both shapes trigger the alarm; a 2 nm flat end is at its limit.
- **A double tip escapes sharpness;** the grade falls (-5.1 spreads). A smoother sample looks like a blunter tip.
- **The delay grows** by 0.016-0.025 nm per scan in four of five runs, unexplained.

## How to run it
Python with numpy, scipy, scikit-image, h5py, matplotlib, scikit-learn, torch. Download the 40 `.nhf` files from the [challenge Drive folder](https://drive.google.com/drive/folders/1ALy8IA1uBxepjo69RjkSTxgJgrN24MXO) (public, 861 MB). From the repository root:

`bash challenges/c1_12_afm_quality/run.sh "FOLDER WITH .nhf FILES" [network weights .pt]`

About 10 minutes; tables go to `outputs/1.12/`, those quoted here are in `results/`. For one pair of images: `quality(level(f), level(b))['score']`, heights in nm (`first_version/afm_quality.py`, `core.py`).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- First solution, score and network: a colleague of our team. Data: Héctor Corte-León and Hans Gunstheimer, Nanosurf. Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.
- Forward-backward agreement as a reward: [Liu et al. 2024](https://arxiv.org/abs/2408.04055); rewards kept separate: [Liu and Kalinin 2025](https://arxiv.org/abs/2504.06525).
- Following the tip from the roughness spectrum of the images themselves is the idea of [Gujrati, Khanal, Jacobs](https://par.nsf.gov/servlets/purl/10065486), who checked it on three tips by electron microscopy; our sharpness follows it.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
