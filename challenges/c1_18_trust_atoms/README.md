# 1.18 Can we trust the atoms in a cleaned image?

> **In one sentence:** after cleaning, trust the positions of the atomic columns, but do not read a missing faint column as a missing atom. On 10 real images the position error falls from 0.41 to 0.20 pixels, but the same finder misses 48 of 702 columns instead of 25.
> **Why:** cleaning dims the faint columns, and a finder with a fixed brightness limit then drops them. All 48 are still faint spots in the cleaned image.

| | |
|---|---|
| Status | partly solved: one cleaning network (ours) and a simple smoothing were compared; the alarm for bad results is hardly tested |
| Data | [ParticleLocSeg](https://zenodo.org/records/10887716) (CC BY 4.0): 252 synthetic test images with known columns, 10 real images with reference columns |
| Checked by a microscopist of the team | the faint columns at the edge of the particle are atoms, near the lower limit of detection at these scan parameters |

## The problem
Strain and defects are read from the positions of atomic columns in an electron microscope (STEM) image. A cleaned image looks better, but cleaning may add, remove or move a column.

## What we did
1. Drew our own random scenes: a crystal with a particle on top, round columns, counting noise.
2. Trained one small network on them. It gives a cleaned image and its own list of columns, with a confidence.
3. Measured every image in four ways: the organisers' fixed finder on the **raw**, **smoothed** and **cleaned** image, and the network's own list (**direct**).
4. Scored all four with the organisers' code (choices fixed on their validation images), then looked for the lost columns with a lower brightness limit.

## Results
![Lost columns](figure_lost.png)
*Top: the real image with most columns missed after cleaning. Empty rings are missed columns; they come back with a lower limit. Bottom left: every lost column is dimmer than the limit. Bottom right, the failure: on a noisy raw image the lower limit invents columns everywhere (first unused scene, not picked).*

### The four ways, with the finder as given
F1 combines missed and invented columns (**1 is perfect**). The second number is the mean position error in pixels (**lower is better**).

| Images | Raw | Smoothed | Cleaned | Direct |
|---|---|---|---|---|
| Synthetic, 252 images, 12 noise levels | 0.843; 0.73 | 0.969; 0.45 | 0.988; 0.28 | **0.992; 0.24** |
| of these, the noisiest level | 0.500; 1.07 | 0.901; 0.82 | 0.962; 0.48 | **0.965; 0.44** |
| Real, 10 images | 0.944; 0.41 | 0.927; 0.26 | 0.928; 0.20 | **0.984; 0.16** |

![Results](figure.png)
*A, B: cleaning helps more as noise grows. C: on the real images green (cleaned) is mostly below grey (raw). Bottom: the real image with the lowest F1 after cleaning.*

With much noise, cleaning helps in both ways. The real images have little noise: positions improve, but F1 is lower after cleaning in 8 of 10.

### Are the lost columns really lost? No
The finder ignores every peak below 25 % of the brightness range. We changed only this limit, to 1/16 (about 6 %).

| Real images, limit 25 % / 6 % | Missed | Extra | Extra, without the outer 3 pixels | F1 | Error, px |
|---|---|---|---|---|---|
| Raw | 25 / 4 | 56 / 65 | 2 / 8 | 0.944 / 0.953 | 0.41 / 0.42 |
| Smoothed | 51 / 3 | 51 / 55 | 0 / 1 | 0.927 / 0.960 | 0.26 / 0.27 |
| Cleaned | 48 / 3 | 54 / 59 | 0 / 2 | 0.928 / 0.958 | 0.20 / 0.22 |
| Direct (no such limit) | 0 | 23 | 7 | 0.984 | 0.16 |

- **All 48 lost columns still have a peak** within 2 pixels in the cleaned image (a random place away from columns: 6 %). The lower limit finds 45 of them, and the positions stay better: 0.22 pixels against 0.42 in the raw image, on the same 696 columns. Smoothing has the same loss.
- **Cleaning dims faint columns.** For the 158 faintest (3x3 mean under 0.4 of the range) the brightest pixel falls from 0.36 to 0.30, partly because noise is removed; the 3x3 mean, less sensitive to noise, from 0.29 to 0.27 (`results/lost_columns.csv`).
- **Nothing is invented inside the real images** with the limit as given: the 54 extra columns all lie at the frame, where the reference does not list spots that are cut.
- **Are they atoms?** Yes, says a microscopist of the team: atoms near the lower limit of detection at these scan parameters. It agrees with the data: the reference lists them, and 46 of the 48 are found in the raw image too with the lower limit.

**This explains the loss; it is not a better setting.** We chose the lower limit after seeing these 10 images. Then, with the limit fixed, 200 synthetic scenes never used before (2400 images) gave worse results:

| New synthetic scenes, F1 at 25 % / 6 % | Raw | Cleaned |
|---|---|---|
| Least noise (level 0) | 0.984 / 0.989 | 0.979 / 0.990 |
| Level 5 | 0.948 / 0.457 | 0.988 / 0.984 |
| Most noise (level 11) | 0.501 / 0.348 | 0.956 / 0.894 |
| All levels | 0.832 / 0.456 | 0.982 / 0.969 |

With the least noise we see the same as on the real images: after cleaning more columns are missed (489 against 383), and the lower limit brings many back (193 missed). With more noise it invents columns: very many in the raw image, some in the cleaned one, mostly at the frame.

**In practice:** with a fixed limit, do not count atoms after cleaning. List the peaks under the limit as "uncertain" and look at them.

### Error against the retained images
Only the images with the highest confidence of the network are kept. Error in pixels, F1 in brackets, limit 25 %. More shares: `results/retained_*.csv`.

| Kept | Synthetic raw | Synthetic cleaned | Synthetic direct | Real raw | Real cleaned | Real direct |
|---|---|---|---|---|---|---|
| 25 % (3 real images) | 0.45 (0.990) | 0.18 (0.996) | 0.12 (0.996) | 0.37 (0.953) | 0.17 (0.939) | 0.11 (0.988) |
| 75 % (8 real images) | 0.66 (0.941) | 0.24 (0.993) | 0.19 (0.995) | 0.38 (0.944) | 0.20 (0.928) | 0.16 (0.984) |
| 100 % | 0.73 (0.843) | 0.28 (0.988) | 0.24 (0.992) | 0.41 (0.944) | 0.20 (0.928) | 0.16 (0.984) |

**This does not show that the confidence finds bad images.** The confident images may simply be the less noisy ones. On the cleaned images only 1 synthetic image in 252 fails (F1 under 0.8), and no real one: too few to test an alarm.

## Limits and open doubts
1. **One cleaning network, ours.** Published networks (Eliasson and Erni, Lobato et al., AtomSegNet) should go through the same test.
2. **"Direct" also changes the finder,** so only raw against cleaned is a fair test of cleaning. More than half of its lead on the real images comes from the frame: without the outer 3 pixels F1 is 0.979 raw, 0.963 cleaned, 0.995 direct, and 0.996 cleaned with the lower limit.
3. **Not fully blind.** The 10 real images were looked at once, with their references, before our scenes were written. They were not used for training.
4. **The truth in a real image** is the reference of the data set. Its error is unknown to us.
5. Ten real images, one training run. The optional benchmark of Wei et al. (94 real images) was not done.

## How to run it
Clone the [kit](https://github.com/DL4EM/michack3-trustworthy-atoms) into `ext/michack3-trustworthy-atoms`. With its `download` and `prepare` commands make, in `data/1.18/prepared/`, the folders `experimental`, `ladder-30` (`--max-scenes 30`) and `ladder-500` (all scenes). Create `outputs/1.18/`. Python with PyTorch, SciPy, Matplotlib. In this folder:
```bash
python train.py 12000 8           # steps, loading processes; about 40 minutes
python evaluate.py test           # also: ours, validation, experimental
python figure.py                  # figure.png, seconds
python limit.py experimental      # both limits, real images, seconds
python limit.py unused            # both limits, 200 new scenes, 17 minutes
python figure_lost.py             # figure_lost.png, seconds
```
`notebook.ipynb` is executed and gives the same tables. Training was not repeated. The trained network (3 MB) is not in the repository.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Challenge and kit: Bashir Kazimi (Forschungszentrum Jülich), MIT licence.
- Data, and the same recipe for the direct finder: [Eliasson and Erni 2024](https://doi.org/10.1038/s41524-024-01360-0). Their scores are not comparable with ours.
- A cleaning network that invents surface columns: [Vincent et al. 2021](https://arxiv.org/abs/2101.07770).
- General cleaning network: [Lobato et al. 2024](https://doi.org/10.1038/s41524-023-01188-0) (partly read). AtomSegNet: [Lin et al. 2021](https://doi.org/10.1038/s41598-021-84499-w) (abstract only read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
