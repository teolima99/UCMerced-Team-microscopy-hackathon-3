# 1.23 Displacement and strain maps during the test

> **In one sentence:** can a network give the maps of digital image correlation (DIC) while the test is still running? On simulated pairs yes, but only with a graphics card: the accuracy of a well-tuned DIC
> (0.112 px against 0.115), in 0.08 s on the card; on four processor threads the network takes 6.1 s and the DIC runs we timed 3.7 to 21.5 s. Beside the real open crack it is wrong, and the fastest
> DIC programs, which may be as quick, were not compared.

| | |
|---|---|
| Status | partly solved: comparable accuracy on simulated pairs, short time only on a graphics card; no live display, no image series, no automatic return to DIC where the network is unsure |
| Data | 2 real SEM pairs from the proposers (1000x and 2500x, same specimen area); synthetic pairs with known displacement |
| Please check first | the strain around the crack in the first figure: a microscopist of our team reads all its features as strain of the specimen; our measurements agree for the features at the crack; for the faint bands far from it we suspect the scan in part (see "Specimen or scan?") |

## The problem
A specimen is loaded under a microscope. DIC follows small windows of the surface from the first image to the next, and so measures how far each point moved
(displacement) and how much the material stretched (strain). It is accurate but slow: the maps come too late to stop at the first crack.
The proposers' goal is "a significantly shorter computation time per image with comparable accuracy".

## What we did
1. **Made pairs with known truth.** A real texture or a drawn speckle pattern is moved by a known field, with fractions of a pixel, strain up to a few percent and sometimes an
   opening crack. Blur, brightness and noise are added to each image. The real pairs have no known truth.
2. **Trained a small network** (1.7 million parameters): it finds the large motion on reduced images, then refines it on the full image. It also states its expected error at every point.
3. **Kept textures apart.** Training: the 1000x image without the area that the 2500x images show, and one kind of speckle. Test: the 2500x image and another kind of speckle.
4. **Compared with conventional DIC**: [Pyvale](https://github.com/Computer-Aided-Validation-Laboratory/pyvale), a free compiled program, and our own version of the same algorithm.

## Results
Median displacement error in pixels; lower is better. Unseen SEM texture, four pairs per line, all methods at the same points. The number after "DIC" is the window size in pixels.

| Synthetic pairs | Fast optical flow | DIC 41 | DIC 61 | DIC 81 | DIC 101 | Network |
|---|---|---|---|---|---|---|
| motion 1 px, low noise | 0.194 | 0.051 | 0.035 | 0.029 | 0.027 | 0.028 |
| motion 5 px, strong noise | 0.602 | 0.207 | 0.133 | 0.115 | 0.120 | 0.112 |
| motion 15 px, strong noise | 0.628 | 0.228 | 0.144 | 0.118 | 0.103 | 0.101 |
| with a crack, away from it | 0.481 | 0.154 | 0.095 | 0.074 | 0.065 | 0.071 |
| with a crack, within 30 px | 0.497 | 0.292 | 0.322 | 0.414 | 0.530 | 0.110 |

- **Comparable accuracy: reached away from cracks**, against DIC with its best, large window. Four pairs per line are too few to rank them. The strain errors are level too: 1128 against 1115 µm/m (DIC 81) in the second line.
- **Near a simulated crack it is better**: a large window mixes the two sides. These cracks follow the same formula as in training; the real one below is a different story.
- On unseen speckle: network 0.010, 0.028, 0.036, 0.029 px; best DIC window for each line 0.007, 0.026, 0.040, 0.027 px.
- With 15 px of motion the network is wrong by more than 1 px at 1.2 % of the points (DIC 61: 0.2 %, DIC 101: 2.0 %).

| Time for one 2048 x 1536 pair | Points measured | 4 processor threads | Graphics card (RTX 5080) |
|---|---|---|---|
| Network | every 4 px | 6.1 s | 0.08 s |
| Pyvale, window 41 | every 16 px | 3.7 s | - |
| Pyvale, window 41 | every 8 px | 10.1 s | - |
| Pyvale, window 61 | every 8 px | 16.3 s | - |
| Our DIC, window 61 | every 8 px | 21.5 s | 8.3 s (not optimised) |

**Shorter time: reached on the graphics card only.** On four threads the network gains little or nothing. The DIC that equals the network (window 81) was not timed; it takes longer than window 61 on the same grid. The computer was busy with other work; when busier still, the network took 0.21 s.

**The gain may come from the card, not from learning.** Pyvale's authors report 48 s for a 32,000 x 32,000 pixel pair on 64 threads. By area, ours would take about 0.15 s on a 15 px grid (our estimate, not measured).
DIC programs written for graphics cards, such as [OpenCorr](https://github.com/vincentjzy/OpenCorr), were not run: this is the test that could change our answer.

![Displacement and strain of the real 2500x pair](real_pair.png)

*Real 2500x pair, never used in training; only the vertical maps are shown, the program also gives horizontal displacement, horizontal strain and shear. Right edge: both methods see the crack open. The yellow patch under it (top right map) and the blue one in the strain are errors of the network.*

![Error against time](time_error.png)

*Each dot is one test condition; left and down is better. DIC is drawn with window 61; larger windows bring it level with the network on SEM texture but take longer.*

On this real pair network and DIC differ by 0.13 px (median), and the moved-back image agrees equally well with the first one (correlation 0.94 for both).

## Why we believe it
- **Fields never used in training.** Rigid shift: error 0.06 px (DIC 61: 0.12). Shear band: 0.09 (0.14), but inside the band 0.27, no better than DIC 41 (0.26). Waves that shorten from 400 to 40 px: 0.19 (0.18). Larger windows were not tried here.
- **Is DIC well tuned?** On a separate strip of the 1000x image (SEM texture), window 61 was best at low noise and 81, the largest tried there, at strong noise. So the fair comparison is the DIC 81 column in the noisy lines.
- **Is our DIC sound?** It agrees with Pyvale within 0.005 px (median) on the real 1000x pair and 0.06 px on the noisier 2500x pair. On the synthetic pairs their errors are nearly equal.
- **Does the expected error mean something?** Over all test pairs together, in five classes from most to least certain, the true error is 0.012, 0.028, 0.035, 0.069, 0.119 px.

## Limits and open doubts
- **Real crack edge, the main failure.** Just below the open crack the network is off by more than 10 px. It marks all these points among its 2 % least certain, so a mask can remove them.
  DIC is no safe replacement there: in a band of about 50 px Pyvale loses or misplaces many points and our DIC blurs the step.
- **Noise in the 2500x pair.** At this noise all methods make errors of about 1000 µm/m in strain (window 65 px). Elastic strains cannot be read from a single pair.
- **Specimen or scan?** A microscopist of our team looked at the first figure: all features appear to come from the specimen (strain). We had written that the horizontal bands may come from the scan, so we measured (`bands.py`).
  - *At the crack we agree.* The strong red wedge (up to 4 % and more) and the thinner band above it lie in the right part of the image only, grow towards the open crack, and both methods show them. A scan error would cross the whole image.
  - *For the faint bands far from the crack we agree only in part.* In this 2500x pair they are mostly short (about 60 px), but about a fifth of their variance (17 to 21 %) is the same along whole rows, and the left and right halves of the image repeat each other (correlation 0.43 to 0.45). Noise or strain can explain the short ones; whole rows are a hint of the scan.
  - *In the 1000x pair (not shown to the microscopist) the scan is the likely cause of the faint bands.* Straight stripes cross the whole image: 74 to 80 % of the variance of the vertical strain is the same along whole rows, 92 to 94 % of the horizontal strain along whole columns. They are weak (0.1 to 0.2 % strain) and follow the edges of the image within about 0.1 degrees, while the grid pattern of the alloy runs diagonally.
  - *This is not a proof.* A feature of the specimen that happens to lie exactly along the scan would give the same numbers. Two images of the unloaded specimen, or one taken with the scan turned, would settle it, and also why the median vertical strain of the 2500x pair is -0.75 % although a crack opens. Scan distortion is neither simulated nor corrected here.
- **Same simulator for training and test:** real errors may be larger.
- **Not an independent specimen.** The test texture is the same alloy area at another magnification. We assume that the grid pattern is the natural structure of the alloy.
- **One training run.** We do not know how much the result changes with another start. Motion above about 20 px was not trained.
- Not tested: loss of pattern, strong defocus, published networks for DIC.

## How to run it
Put the proposers' [example images](https://cloud.hiz-saarland.de/s/3F67NqaZit7ErjP) in a folder. Python 3.12 with `torch numpy scipy opencv-python numba matplotlib pillow`; Pyvale 2026.10.2 in its own Python 3.11 environment.
```
export C123_DATA=/path/to/AI_DIC C123_OUT=out C123_PYVALE=/path/to/pyvale_env/bin/python
python evaluate.py cpu                # test pairs, DIC, Pyvale (about 25 min)
python evaluate.py gpu weights.pt     # network, times, results.json (3 min)
python windows.py weights.pt          # first table, windows.json (about 15 min)
python stress_test.py weights.pt; python figure.py
python bands.py                       # do the bands of the strain maps cross the whole image? (seconds)
```
`train.sh` trains again (84 minutes on the graphics card). `tune_dic.py` chooses the DIC settings (output: `tune_dic.txt`).

Run again from a copy of the folder, with the saved test pairs: the network evaluation (same errors), the window comparison, the stress test, the DIC tuning and the figures. Not run again: making the pairs, Pyvale and the training.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Images and task: J. Niegisch, F. Schäfer, C. Motz, J. Luksch, Saarland University. No licence is stated.
- [Pyvale, Hirst et al. 2026](https://doi.org/10.1007/s11340-026-01383-2), MIT licence.
- Earlier network for the same task: [StrainNet, Boukhtache et al. 2021](https://arxiv.org/abs/2009.03993). Not run here.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
