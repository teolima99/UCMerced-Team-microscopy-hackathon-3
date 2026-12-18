# 1.5 Predicting light emission below the diffraction limit from AFM

> **In one sentence:** can surface maps made with a fine needle (AFM) show the light a solar-cell film gives off (photoluminescence, PL) in finer detail than a light microscope? **Not shown with these data, so the main promise of the task is not met.**
> The AFM maps do predict the light on areas left out of the fit, with 15 % less error than a map made without AFM (95 % interval 0.5 to 27 %), but our map holds only detail from about 1.4 µm up, coarser than the optics (about 0.6 µm).

| | |
|---|---|
| Status | partly solved: registration, map and tested uncertainty yes; detail below the optical limit not proven; lifetime undecided |
| Data | real, one region of one film, [Zenodo 24968106](https://doi.org/10.5281/zenodo.24968106) (CC BY 4.0) |
| Please check first | which decay file belongs to which of the six sites? The labels in the release do not fit the paper |

![Results](result.png)
*Top: measured PL on the AFM map; our answer; its 90 % band, about ±108 counts everywhere, with the unseen pixels where it failed (×). Bottom: the sharp version, whose fine texture the data cannot confirm; the error when fine AFM detail is removed; one line of unseen pixels, chosen because it crosses the failure (left). The two predicted maps are fitted to all PL pixels inside the AFM map, so their likeness to the measured one is not a test; the crosses, the errors and the line come from fits that did not see those pixels.*

## The problem
PL shows where a solar-cell film loses charge, but optics blurs it to about half a micrometre. AFM is sharper, but measures other things. If it could predict the PL, losses could be seen at the scale of the film's texture. There is no sharp PL image to compare with.

Data: AFM height, time-resolved electrostatic force (EFM) and surface potential on 64 x 128 points, 156 nm apart; PL on 22 x 40 pixels of 0.5 µm; PL decay at six points.

## What we did
1. Shift and rotate the PL image onto the AFM height.
2. Describe the PL as a weighted sum of height, smoothed height, fine height and slope ("topography" model); larger models add the electrical maps.
3. Smooth these maps by 1.4 µm (1.5 µm in total with the assumed optical blur of 0.6), then fit the weights to the PL pixels.
4. Test on pixels left out of both the alignment and the fit.

Steps 1, 2, 4 and the sharp version are the method of a colleague (`first_version/`, unchanged). The band starts from his formula (second row of the band table). Added: the smoothing, stronger baselines, more tests and the wider band. Against nearby PL pixels the first version's gain is 42 %; with the model chosen without the test pixels it is 31 %, and against a smooth trend, a stronger baseline, 15 %.

## Results
Error on unseen pixels, in PL counts (**lower is better**; 80 % of the PL lies between 1550 and 1820):

| Model | 4 strips | 8 blocks | Border, not used as a test before |
|---|---|---|---|
| Constant (mean) | 110 | 104 | 98 |
| Nearby PL pixels | 110 | 91 | 79 |
| Smooth trend in x and y | 89 | 88 | 76 |
| Height alone | 77 | 74 | 66 |
| Topography, sharp AFM | 63 | 60 | 63 |
| **Topography, smoothed AFM (our map)** | **62** * | **57** * | **57** |
| The same, width chosen without the test pixels | 70 | 57 | - |
| Best of three sharp models, chosen without the test pixels | 76 | 58 | - |

\* The width of 1.5 µm was picked on these same pixels, so only the border tests our map cleanly.

- **The 15 % belongs to the last row**, on the strips: 76 against 89 counts, sharp AFM, model chosen without the test pixels. It depends on the cut: 9 % (-13 to 28) with a wider gap around the strips, 34 % (22 to 44) on the blocks, 23 % (13 to 32) on two halves.
- **On the border the smooth map beats the sharp one** (194 pixels, model and width fixed before) by 5.8 counts (2.3 to 9.4), and the smooth trend by 25 % (0.4 to 46). These pixels lie right beside the fitted area, so this is an easier test than the strips. On the strips the difference, 1.3 counts, is within chance, and with the width chosen without the test pixels the smooth map is worse there (70 against 63).
- **Where the support ends: about 1 µm.** Detail finer than 0.9 µm, as the sharp model draws it, has weight -0.1 in the measured PL (-0.9 to 0.6; 1 = there as drawn, 0 = absent). Finer than 1.2 µm: 0.4 (0.0 to 0.8). Finer than 1.5 µm: 0.6 (0.3 to 0.9). So our map may lose a little real detail, which the sharp one draws too strong. (This test takes one width at a time; all six widths in one fit cannot be told apart.)
- The electrical and time-resolved maps do not help reliably.

**Uncertainty, tested on unseen pixels.** A 90 % band should hold 90 % of them. For each test the width comes only from the pixels used for the fit (the last row leaves out parts of those in turn), never from the pixels counted here:

| Band | Strips | Blocks | Border |
|---|---|---|---|
| Spread between refits only (±18 counts) | 40 % | 42 % | 40 % |
| The formula of the first version: spread + error on the fitted pixels (±90) | 84 % | 88 % | 91 % |
| **Published: spread + error on left-out pixels (±108)** | **91 %** | **93 %** | **95 %** |

The 95 % intervals are 85 to 96 % on the strips and 90 to 99 % on the border. We took the wider band because the one above it held less than 85 % on the strips. On average it is right, but **it is too narrow on the flat film at the left: 75 %** there, 95 to 98 % on the other three strips. It is nearly the same everywhere and does not tell where the errors are. It is tested for 0.5 µm optical pixels, not for finer detail.

**Lifetime: undecided.** With the released labels no AFM map predicts the PL lifetime better than a constant (6.24 against 6.15 ns). But the labels look wrong. The six files give 94.9 to 114.5 ns, the values of Fig. S2b of the [paper](https://arxiv.org/abs/2412.04423), yet the 99.8 ns decay, called `peak3` and placed on a bright spot, is a dark spot in its Fig. 1e, 5 to 6 µm away.
**Question for the dataset's authors:** which file and which position belong to each site?

## Why we believe it
- **Wrong pairs fail.** With the AFM map flipped, or paired with another place of the PL image (59 cases), the sharp model explains at most 4 % of the variance; on the true pair 58 %.
- **The test could have found fine detail.** In 80 simulated PL images that follow the sharp AFM, each tested on strips and blocks, smoothing never helped as much as on the real data.
- The width, the border test and the rule for choosing the band were fixed before the run; the width because it did well on strips and blocks. On the border 2.2 µm does better still (53); we kept 1.5.
- The intervals resample 2 x 2 µm blocks. They do not include the variation between films.

## Limits and open doubts
1. **Why does smoothing help?** Charges that move before they emit, optics worse than assumed, or PL that follows the whole wrinkle. If it is the optics, finer detail may exist and we cannot see it. A measured optical blur would tell.
2. **Is the alignment right?** It assumes that high means bright and moves the PL by about 0.9 µm. A mark visible in both images would settle it.
3. **Flat film is darker than wrinkled film of the same height.** No map explains it: thickness, composition, strain, light extraction?
4. **One film only.** In another film valleys are brighter than hills ([Kim et al. 2021](https://doi.org/10.1038/s41467-021-21803-2)).

## How to run it
In this folder:
```bash
pip install -r first_version/requirements.txt
python first_version/fetch_data.py --data data            # small files from Zenodo, checksums verified
cp first_version/cache/temporal_features.* data/          # summary of the 1.3 GB EFM array
python first_version/run_pipeline.py --data data --out repro --full-temporal
python verify.py --data data --out results        # 5 minutes, one core: baselines, smoothing, wrong pairs
python support.py --data data --out results       # 1-2 minutes: border, scale, band, maps
python site_labels.py --data data --out results   # seconds
python power.py --data data --out results         # 6 minutes: simulations
python figure.py results
```
`support.py` and `figure.py` were run last; the other steps were run before and have not changed. The EFM summary was not recomputed from the original array. The maps are in `results/smooth_map.npz`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: R. Giridharagopal, M. Breshears, D. Ginger (University of Washington); [Breshears et al. 2025](https://doi.org/10.1021/acsnano.5c05425).
- Method, alignment and maps: a colleague of our team.
- In another wrinkled perovskite the ridges are richer in iodide, brighter, and collect charge: [Datta et al. 2025](https://doi.org/10.1038/s41467-025-57010-6). Not tested here.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
