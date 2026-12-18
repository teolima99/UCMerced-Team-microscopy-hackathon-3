# 3.11 Find a nanoparticle, tilt it to its zone axis and take an HRTEM image, without a person

> **In one sentence:** on a simulated microscope the program finds a particle, tilts it onto a crystal axis and saves its centred lattice image in
> **59 of 63** test runs on seven of the eight specimens; mean score over all eight **0.53** of 1 (nanotubes not attempted, counted as 0). The four failures are all Fe oxide.

| | |
|---|---|
| Status | partly solved: six specimens work in every run, Fe oxide in 5 of 9, nanotubes not attempted |
| Data | simulated only: the organisers' TEM twin (Titan, 300 kV), 9 runs per specimen |
| Please check first | the twin's patterns are two-beam patterns of perfect particles. With multiple scattering the tilt error grows from below 0.7 mrad to about 1-2 mrad, and 2 of 10 gold particles end 5 and 33 mrad off |

![Final images, whole frames, and last diffraction patterns](result.png)
*The final image of a run, whole frame; the red cross is its centre, where the particle should be. Below it, the last diffraction pattern: on the axis, the spots
lie evenly around the centre. For each specimen we show the run in the middle by score. Last picture: the lowest score of all runs that took an image.
The first cube is also badly centred: it has the largest error of all 59 images. The lattice is visible when enlarged: [lattice.png](lattice.png)
shows the middle 14 nm of each image. For the first cube, which is off centre, that part holds only film and vacuum.*

## The problem
Atoms are visible only when the beam runs along a crystal direction (a *zone axis*). The operator must tilt the particle there while it
walks out of the picture, because the specimen is not at the height of the tilt axis (*eucentric* height). The focused beam can damage the camera.

## What we did
1. **Height.** The picture moves by 2 x beam tilt x defocus between two beam tilts; stage Z removes the defocus.
2. **Search.** Under focus, cubes are found by their four edges (a carbon strand has two), needles as long rods, the others as dark spots.
3. **Right object?** A beam of 18 nm radius gives a diffraction pattern. Without spots, or with a match to the crystal below 0.75 (limit set on
   practice runs), the object is left and the next one tried.
4. **Orientation.** The pattern is compared with all directions of the crystal (idea: Ophus et al. 2022), then refined with a two-beam model
   of the spot intensities. If one pattern is ambiguous, the stage tilts a little and all patterns are fitted together.
5. **Tilt** to the nearest zone axis (indices up to 3), new pattern, until about 1 mrad is left.
6. **HRTEM** at Scherzer defocus (-61 nm), measured with beam tilts, at 660 kx.
7. **Centre, then take the image again.** The stage drifts while the twin computes the first image, for up to 3 minutes, so that image is off centre.
   The program centres the particle and takes a second image with the same beam. This is the final image; the first one is kept beside it.

Before each pattern the dose rate is read on the fluorescent screen: current / area of the central disc.

## Results
The organisers' test (`mlm3.zone_axis`), program frozen, seeds 601-609, a new twin for every run, every run counted.

| Specimen (9 runs each) | Score, mean (range) | Images taken | Angle left (mrad) | Minutes |
|---|---|---|---|---|
| MgO, small cubes | **0.66** (0.55-0.77) | 9 | 0.6-1.9 | 4-9 |
| MgO cubes on carbon strands | **0.60** (0.35-0.73) | 9 | 0.4-3.1 | 5-20 |
| MgO cubes in a mixed powder | **0.68** (0.55-0.76) | 9 | 0.1-1.5 | 5-13 |
| Au | **0.69** (0.58-0.76) | 9 | 0.6-1.5 | 5-16 |
| Ag prisms | **0.64** (0.57-0.79) | 9 | 0.4-1.5 | 4-11 |
| Fe oxide, core-shell | **0.34** (0-0.76) | **5** | 0.2-1.5 | 4-26 |
| ZnO needles | **0.65** (0.41-0.75) | 9 | 0.2-1.8 | 4-23 |
| Nanotubes | 0 | not attempted | | |
| **Mean over eight** | **0.53** | 59 of 63 | | |

Score = centred x image x (1 - angle / 10 mrad) x (1 - focus error / 100 nm) x camera / (1 + time / 30 min); "centred" means within a quarter of the frame.
No frame was over-exposed. The organisers' skeleton scores 0.

**What the second image changes.** Over the 59 images the particle is off centre by 14 % of the frame in the first image (median; worst 52 %, ten above a quarter) and by
3 % in the second (worst 20 %, none above a quarter; in 2 runs it is worse than the first). The same runs stopped after the first image would score 0.40 ([scores.png](scores.png)).

**The score reads the stage, not the picture.** The kit looks at the stage after the run and never opens the saved image. Centring alone, without a new image,
would score 0.54, but the saved picture would stay off centre. A program that did that scored 0.60 in 35 earlier runs; we do not use that number.

**Fe oxide.** In 4 of 9 runs the program tried 17 to 24 particles and aligned none. We do not know why.

## Why we believe it, and how far
- Practice used seeds 5, 7, 11, 23 and 31-35; the truth was read there, never by the program. Seeds 601-605 had also tested the program without the second image;
  606-609 were new: 0.58, against 0.50 on 601-605, when the computer was slower. A seed changes the column and the start, **not the specimen**, so runs can end on a particle seen before.
- **Multislice check** (`check_dynamical.csv`, 10 particles each, orientation only, at most 8 patterns). Median error 1.3 mrad for small MgO cubes (worst 6.0) and
  2.2 mrad for gold (worst 4.9 and 33); two-beam patterns: at most 0.7. The program can stop 2-3 mrad off and believe 0.2-0.5.
- **Spot brightness or spot positions?** Our last step uses the brightness. For real gold of 10-20 nm the microscopist of our team also advises
  brightness (an opinion, not a test). Ophus et al. found the opposite in simulations of Cu, Ag and Au up to 100 nm thick, seen along zone axes: positions matter more.
  Our particles are thinner and we refine in steps, but our gold errors above fit their warning. Only real patterns can settle it.
  A shadow-image method on real crystals usually gets below 0.5 mrad (Wei et al.).

## Not sure, please check: limits and open doubts
- **Perfect particles.** The fit uses weak spots far from the Laue circle, sharp in the twin. *Check:* are they visible on a real 10 nm gold particle?
- **What the program is told:** crystal, shape and size range of each specimen, that cubes rest on a face and needles lie flat. In the powder it looks only for MgO.
- **Core-shell.** The twin's code gives the FeO shell the axes of the Fe2O3 core. An operator would not know this, so
  the program fits the core only. *Check:* which relation do real particles have?
- **Nanotubes.** The kit gives a tube the axes of a flat graphite crystal. *Check:* what is a zone axis of a tube?
- **A constant set for the twin.** On a real column spherical aberration moves the picture of a tilted beam like 21 nm of defocus; the twin leaves it out
  and so do we (`CS_SHIFT = 0`). With the real value (`CS_SHIFT = 1`) the focus is about 20 nm further off and a run scores 0.54 instead of 0.68 (11 runs
  against the same 11, without the second image). Scaled by this, the mean over eight would be about 0.42 instead of 0.53.
- **The angle between camera and tilt axes** is the twin's. Objective astigmatism is not corrected.

## How to run it
Kit (c1c12eb) and EDMORE (82263a1) from the links below. Start `TEM_TWIN_LEAN=1 python -m tem_twin3 --headless --port 7611`, then here, with the kit on `PYTHONPATH`:
```
python -m mlm3.zone_axis solution.py --samples Au_on_holey_carbon --seed 601 --port 7611   # one test run, 4-26 min
TWIN_PORT=7611 python dev_run.py Au_on_holey_carbon 31    # practice, with the truth (MLM3 = kit folder)
python check_dynamical.py 10                              # multislice check, 25 min
python figure.py RUNS_FOLDER                              # the three pictures, from the saved runs
```
Run again from a clean copy with the first command: Au, seed 601: 0.62 (0.60 in the test); Fe oxide, seed 609: 0.78 (0.76). Drift and computing time differ between
runs of one seed. The last line it prints is divided by the eight specimens. The multislice check was not run again.
All 63 runs: `results/recentre_runs.csv`, made with `test_again.py` (one run, scored after each image) and `table.py`. `results/test_runs.csv`, `results/clean_runs.csv`
and `check_dose.py` belong to earlier versions.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
Kit: github.com/christophys/MLM3_Challenges (C. Koch, M. Kumar, M. Zhao); twin: github.com/ben-mengz/EDMORE. Ophus et al. 2022,
[10.1017/S1431927622000101](https://doi.org/10.1017/S1431927622000101). Wei et al. 2024, [arXiv:2406.00948](https://arxiv.org/abs/2406.00948).
Scattering factors (`scattering.py`): coefficients printed in Lobato et al. 2026, [arXiv:2608.14934](https://arxiv.org/abs/2608.14934), CC BY 4.0.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
