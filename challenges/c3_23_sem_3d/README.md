# 3.23 Height maps of rough samples, and 3-D models from tilted views, with an SEM

> **In one sentence:** can a program measure shape with an SEM? In simulation, for six of eight tasks: under the organisers' final rules our 3-D models score **0.93** on silica spheres, **0.85** on pollen-like particles, **0.83** on a fracture surface and **0.69** on cubes (1 is perfect), and heights of tin balls **0.66** and **0.68**. **The two silk paper tasks fail (0.01 and 0.02): heights are wrong by 4 to 7 µm.** The heights of the balls come from their outline, not from focus, and for the round samples we assume perfect spheres, as the simulator builds them. **Cubes and fracture surface are clouds of points, not closed surfaces.**

| | |
|---|---|
| Status | partly solved: all eight tasks run through the organisers' unchanged script, paper is not solved |
| Data | simulated only, three new samples per task |
| Please check first | on a real microscope, how well is the stage position of each tilted view known? 20 nm of error ruin the spheres |

## The problem
**S2, height map:** one image sharp everywhere, and the height of every pixel. One frame is sharp only over 2-36 µm of height, less than the relief. Score: share in focus × 1 / (1 + height error / 100 nm) × 1 / (1 + time / 600 s).

**S3, 3-D model** from tilted views. F balances "points that are right" (within 15 nm for spheres, 20 pollen, 80 fracture, 150 cubes) and "surface that was found". Score: F × 1 / (1 + time / 1800 s).

## What we did
- **Spheres, pollen (`rounds.py`).** A sphere is a circle of the same size from every side: nine images vote for centres and radii, and the outlines give both by least squares. The ground is taken as flat.
- **Fracture surface, cubes (`stereo.py`).** Five quick frames tell where the surface lies. 35 views follow, in seven groups of neighbours 8° apart. Small patches are matched inside a group; the known stage angles turn shifts into positions; the groups check each other. No shape is assumed, only flat ground under the cubes. The result is a **cloud of points, without a surface between them**; the kit allows it. Spheres and pollen are triangle meshes.
- **Tin balls.** With a depth of field of 2-4 µm focus cannot give 100 nm. The outline can: a ball of radius r on flat ground has its top at 2r. The task speaks of height from focus; the score does not check this.
- **Paper.** Pieces between bright outlines, one plane per piece from focus. This fails.

The program reads no truth. For S2-b it centres the stigmators with a control that the 3.23 text does not list (`AP_STIG_ALIGN_X/Y`). The organisers allow it in challenge 3.24; for this one our question is not answered yet.

## Results
Samples 401 to 403, never used before; program fixed first; a new simulator for every sample. Height error: root mean square.

| Task | F, or height error | Time | **Score, mean** (single) | Simple rival |
|---|---|---|---|---|
| S2-a balls, 15 kV | 46 nm | 20 s | **0.66** (0.70, 0.56, 0.71) | 0.11 |
| S2-b balls, 5 kV | 40 nm | 45 s | **0.68** (0.73, 0.56, 0.73) | 0.06 |
| S2-c paper, 15 kV | 7.1 µm | 46 s | **0.01** (0.01, 0.01, 0.01) | - |
| S2-d paper, 5 kV | 5.3 µm | 72 s | **0.02** (0.01, 0.01, 0.02) | - |
| S3-a spheres | 0.95 | 39 s | **0.93** (0.95, 0.92, 0.94) | 0.71 |
| S3-b cubes | 0.74 | 144 s | **0.69** (0.70, 0.67, 0.70) | 0.43 |
| S3-c fracture | 0.90 | 150 s | **0.83** (0.80, 0.85, 0.84) | 0.62 |
| S3-d pollen | 0.87 | 38 s | **0.85** (0.81, 0.87, 0.87) | 0.29 |

Mean of the four S2 tasks (the organisers' S2 score): **0.34**, halved by paper. Mean of the four S3 tasks: **0.83**.

**Simple rival** (ours too, same recording and scoring). S2: height from focus without shapes; on S2-b it does not correct the astigmatism, but perfectly sharp it would still reach only 0.10. Spheres and pollen: the view from above only. Cubes and fracture surface: one group of five views, for the cubes without our flat ground. A dash: not run.

**The clock** counts scan time and our computing between images, not the time the simulator needs to draw. Cubes and fracture surface are matched while the next views are scanned.

![Models of four samples](models.png)

*Earlier samples, same method. Bright in the last column: wrong. Grey: not found.*

![Heights of balls and paper](heights.png)

*Earlier samples, fast simulator. **This paper is better than typical:** 3.8 µm of error, against 5.3 µm on average in the final samples (S2-d). The worse task, S2-c, is below.*

![Silk paper, S2-c](paper.png)

*Practice sample 101, fast simulator; of four, the one closest to the final mean (6.2 µm; final 7.1, worst practice sample 8.6). Last picture: red is too high, blue too low.*

**Why paper fails**, measured on eight practice samples with known truth (`check_paper.py`, `paper_error.txt`). S2-c is like the final samples (5.0 to 8.6 µm, final 7.0 to 7.2); S2-d may not be: two of three final ones (5.5 and 6.6 µm) are worse than every practice one (3.4 to 4.6).
- **Borders in the wrong place: 39 to 87 % of the squared error, from 1 to 4 % of the pixels.** Our border runs beside the true one, and the rim of a fibre gets the height of what lies below, often more than 10 µm lower. Counted are pixels more than 3 µm wrong, at most 12 pixels from our border, where our map holds a height at least twice as close within 16 pixels. Other widths (8 to 20) and distances (8 to 24) change little; asking for five times as close leaves 32 to 83 %.
- **The floor seen through the pores: 1 to 35 %.** We fit it as one level; it is right within 3 µm in five samples and wrong by 7, 8 and 15 µm in the others.
- **Round fibres drawn flat** matter less: away from the borders, the best possible plane for each piece would leave 0.6 to 2.2 µm. The rest (8 to 18 %) is fibres at a wrong level.

Not corrected: even 1.5 µm of error would score only about 0.06.

## Why we believe it
- **Rules fixed first:** samples, rival and reasons for a repeat. A run was repeated if the computer was too busy (load above 20 of 24 cores), not for a bad score. The table takes the last run within the limit, with one exception. Two fracture samples never stayed within it.
- **The exception, sample 402 of S2-b.** Six runs gave height errors of 44, 42, 67, 46, 42 and 42 nm (scores 0.56 to 0.66). In the worst, one ball of 6 µm, cut by the image border, was fitted a few pixels wrong: one large ball can decide a score. The last three were made after the result was known and are not used: the table keeps the third, the lowest, although its load just passed the limit (20.1). All other repeats agree within 0.005 (`results.txt`).
- Three samples per task do not show rare failures.

## Limits and open doubts
- **Stage position.** The simulated stage is exact. Random errors of 20 nm per view lower F on spheres from 0.95 to 0.37 (10 nm: 0.82; one practice sample), by 0.13 on the fracture surface and 0.04 on the cubes. A real stage is off by micrometres: the views would first have to be aligned on the image. Not done.
- **Shape.** A colleague's answer: spheres are a close estimate for real silica, tin and pollen-like particles. Are they round within our tolerance of 15-20 nm? Sunk, flattened or joined particles would get wrong heights. *Please look at real ones at 60-70° of tilt.*
- **The scorer can stop at a wrong shift.** On practice sample 3 of the cubes our model has F 0.73 where it stands, but the scorer lowers it by 0.29 µm and finds 0.46. *Question for the organisers: should its search also start from zero shift?* In the final samples it stopped within 0.03 µm.
- **Bright rim.** We take the steepest fall of brightness as the edge, corrected by 5-14 nm. Is a real rim like this?
- **Smooth places** cannot be matched: 28 % of the cubes' surface is missing.

## How to run it
Linux, Python 3.12, from the repository root. Cubes and fracture surface need a CUDA card (1 GB; ours: RTX 5080).

```
git clone https://github.com/christophys/MLM3_Challenges ext/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ext/EDMORE
python -m venv .venv && . .venv/bin/activate && pip install -r challenges/c3_23_sem_3d/requirements.txt
bash challenges/c3_23_sem_3d/run.sh                                # the whole table, several hours
SEEDS=401 TASKS=S3-a bash challenges/c3_23_sem_3d/run.sh           # one sample, a few minutes
```

`run.sh` was tried on all tasks in a fresh installation. Real time per sample: 1.5 to 16 minutes (limit 90). No language model, trained weights or data to download.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Simulators and scorer: [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges) 2286959 (Koch, Kumar, Zhao), [EDMORE](https://github.com/ben-mengz/EDMORE) aaf8d5f, both Apache 2.0.
- Tondare, Villarrubia, Vladár 2017, stereo programs on simulated SEM images: [10.1017/S1431927617012521](https://doi.org/10.1017/S1431927617012521) ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8168440)).
- Closest existing work, not used: [NFH-SEM](https://arxiv.org/abs/2508.04728).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
