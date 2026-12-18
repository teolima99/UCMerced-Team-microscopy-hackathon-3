Note of a microscopist of the team: This solution does not provide a suitable answer to the problem. TO access the molecules, bond angels, sterics, and stereo electronics must be considered. To predict the molecules, we need to focus on the -R group and observe how it is oriented in relation to the base structure. Then, the structure can be predicted based on the observed bond angles and well as electronic effects from a few atoms away.
# 1.4 Which molecule, which side group? Ranking candidate structures against AFM images

> **In one sentence:** we tried to name unknown molecules by comparing AFM images with simulated candidates, and **it does not work yet**: on 15 real series of meteorite molecules the method refuses 12,
> and the 3 names it gives are explained equally well by the blurred outline of the molecule alone.

| | |
|---|---|
| Status | does not work on unknown molecules; partly works in simulation and on a known molecule with a written short list |
| Data | measured: 15 series of Murchison meteorite molecules on Cu(111), PTCDA on Ag(111), TOAT-Cl-2Br on Au(111); simulated: 360 series with known answer |
| Please check first | the meteorite pictures below: which structures would you draw? Without a list of candidates from a chemist this method cannot go further |

**What we found, the bad news first**
1. **No meteorite molecule is identified.** 12 of 15 refused, 3 named without support.
2. **The first step, finding the aromatic core, fails on a known molecule.** For PTCDA it prefers tetracene (0.820) to the true core, perylene (0.799), and refuses. With all 15 images together perylene comes first, but with a low score (0.695).
3. **We see no gain from the height series.** In simulation the right side group is found in 61 % of cases; the closest image alone gives 62 % (chance 10 %). The difference is -1 point, 95 % interval -10 to +8: a small gain cannot be excluded.
4. **Two things the task asks for are missing.** The tunnelling-current maps were not used to choose a structure (only to find the centre of the known molecule TOAT-Cl-2Br), and side groups that stand out of the plane are not simulated: all candidates are flat.

We found no mistake of ours that explains this (see "Is it a bug?").

## The problem
An AFM with a CO molecule on its tip shows the rings of a single flat molecule. Small side groups (-CH3, -OH, -NH2...) stay unclear, and a specialist assigns them by eye. The challenge asks for candidate structures, with attention to the side groups, and a confidence for each.

## What we did
1. **Simulate candidates** as flat molecules, with the program ppafm, at 21 tip heights.
2. **Compare with the measured series.** Rotation, mirror image, shift and tip height are fitted; the score is the mean correlation over the images (1 = identical).
3. **Two steps:** the aromatic core among 14, then the side group among 10 (H, CH3, OH, NH2, F, Cl, Br, CN, CHO, OCH3).
4. **Confidence and refusal.** One scale and one limit ("none of these") are set on 6 cores (120 simulated series), tested on 8 others (160).
5. **Meteorite:** same cores, score and limits, nothing retuned. We pointed at each molecule by hand and kept the best run of 4-6 neighbouring heights, which favours the method.

## Results on the meteorite
The refusal limit is 0.905. "Outline" is the score of the same core after blurring its rings away: if it is as good, the rings were not recognised.

| Series | Best core: score (outline) | Answer |
|---|---|---|
| 12 other series | 0.43-0.90 (0.46-0.91) | refused; detail in [NOTES.md](NOTES.md) |
| 02 | tetracene 0.919 (0.916) | core named, group refused: **not supported** |
| 11-c | tetracene 0.931 (0.944) | core named, group refused: **not supported** |
| 04 | perylene 0.970 (0.979), group OCH3 | fully named: **not supported** |

Eight more series have only 1 or 2 heights and were not run.

![Meteorite](meteorite.png)
*For each molecule: a clear image, the first image of the best-matching run, the best simulated core. For 02 and 04 the best match is with the farthest images, where any molecule of that size is a dark blob.*

**Not supported does not mean wrong.** The outline test is severe: the true structure of PTCDA does not beat its own outline either (0.913 against 0.918). In simulation the rings do beat the outline, in 23 cases of 24.

**Later answer of a microscopist of the team,** asked which cores he would draw for the clearest molecules of this picture: "Tetracene and perylene appear correct." This agrees with the cores we name, but the picture already showed our names, so it is not an independent check, and our score still cannot tell these rings from a blurred outline.
For the side groups he would consider hydrogen, methyl, -OH, halogens, -CN, formyl, methoxy and carbonyls. For -OH, -CHO and -OCH3 on copper he expects one orientation only: typically the more electronegative atom is bound to the metal, for carbonyls the carbon. Our simulation does not contain this orientation yet.

## Results in simulation
Cores never used to set anything; the simulated microscope varies in tip, height, tilt, drift and noise.

| | Chance | Closest image only (baseline) | Height series, 6 images |
|---|---|---|---|
| Right side group (higher is better) | 10 % | **62 %** (54-69) | 61 % (53-68) |
| Gap between stated confidence and real success (lower is better) | - | 0.27 | **0.09** |
| Right core among 14, group unknown | 7 % | not tried | 75 % |

The series makes the confidence more honest. Errors are look-alikes: CH3 with Br, H with F, CN with Cl, OH with CHO.

![Results](result.png)
*A-C: simulation. D, E: known measured molecules, next to our best simulation and the agreement of each candidate.*

**Known molecules, with a short list written by us.** PTCDA: the true anhydride ties with the imide (both 0.823), the other six are lower. TOAT-Cl-2Br: three-halogen candidates (0.709-0.715) are above those with a hydrogen corner (0.632-0.698); which halogen sits where is not resolved.

## Is it a bug?
We checked the contrast sign, the image size, the tip range and the structures (table in [NOTES.md](NOTES.md)). None explains the failure. With its full true structure, the simulated PTCDA scores 0.913 on the first six images, above all 14 bare cores (best 0.820): the simulation is usable when the right structure is in the list. But the core step itself is weak: on simulated PTCDA perylene was found in 5 cases of 8, tetracene in 3.

So the main fault is the design: bare cores with one side group cannot stand for PTCDA, whose two anhydride ends change the outline, and even less for the meteorite.
The authors of the data draw chains and aromatic parts joined by flexible links; our list has neither.

**One open point:** PTCDA fits best when its images are shrunk by about 15 % (0.943 against 0.913), TOAT at its own size. Calibration, tip or molecule?

## Why we believe it
- The test cores were not used for calibration; the limits were fixed before we opened the meteorite images.
- With a tip far from the assumed one, success in simulation falls to 24 % while the stated confidence stays at 61 %: the method is overconfident outside its range.
- The refusal is weak: if the true core is missing, only 28 % of the simulated series are refused (11 % when it is there).

## Not sure, please check
1. **No answer key for the meteorite.** The authors call their drawn structures "potential" and do not say which folder is which picture. For each series, 5-10 structures that a chemist finds possible would allow a real test.
2. **TOAT-Cl-2Br.** We found no paper on this exact molecule. The tribromo version has its halogens where we put them and loses bromine at about 180 °C on Au(111) ([Galeotti et al.](https://arxiv.org/abs/2307.03433)). Was the sample kept below that?
3. **Bright spots at two ends of PTCDA** are not in our simulation. Bent ends, neighbours, or the tip?
4. **Real tip:** we assumed a lateral stiffness of 0.16-0.40 N/m and an oscillation of about 1 Å. **Flat molecules:** bending on the metal is not simulated either. Crude-oil and H2Pc images were not analysed.

## How to run it
Measured data: the [BNL box](https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr) of the challenge; set `DATA_104` to the folder `HRAFM-exp-images`. Needs ppafm, pyopencl (CPU, pocl), rdkit, netCDF4, scipy, matplotlib, pillow.
```bash
./run.sh      # simulations, scores, meteorite, figures, bug checks; about half an hour on 4 CPU cores, no GPU
```
Every step was run again from a clean copy without saved results: all numbers came out the same.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Measured data: Eric Altman (Yale) and Percy Zahl (BNL). Their paper: [Frye-Jones et al. 2026](https://doi.org/10.3847/PSJ/ae9a8d) (AFM sections read).
- Simulator: [ppafm](https://github.com/Probe-Particle/ppafm), MIT licence.
- Networks for a related task (percentages not comparable with ours): [Carracedo-Cosme and Pérez 2024](https://doi.org/10.1038/s41524-023-01179-1), [González Lastre et al. 2024](https://arxiv.org/abs/2405.04321).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
