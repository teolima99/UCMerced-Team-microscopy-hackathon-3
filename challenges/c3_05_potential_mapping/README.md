# 3.5 Tip-sample energy from few AFM measurements

> **In one sentence:** can an AFM rebuild the energy map between tip and sample in a short time? **The total energy, which is what was asked, is not solved:** with our fit its map is little better than a flat one after 16 s and after 5 minutes, its level is about 95 of 340 meV off, and after 5 minutes the 95 % error bars hold the truth only 47 % of the time (apex 34 %). The short-range part of the tip apex does come out, in about one minute, with evenly spread points as well as with our adaptive choice.
>
> A fit that lets the long-range part vary ten times less across the image does recover the *shape* of the total energy in simulation (error 6 meV, flat map 17). Chosen after the first results, it held on 24 new surfaces. It needs a nearly even long-range part, as ours is; level and error bars stay wrong.

| | |
|---|---|
| Status | **Not solved** for the total energy and the error bars. The map of the apex part works on simulated surfaces, up to a constant |
| Data | The organisers' simulator TipVoxel on random surfaces of ours with known energy; the published map of one CoPc molecule on gold (frequency only) |
| Checked by a microscopist of the team | Splitting "apex" from "bulk" only by how fast the energy decays is fine |
| Please check first | How much can the bulk-tip energy vary across a 2 nm image? |

## The problem
An AFM measures the shift of the cantilever's resonant frequency. From it one computes the energy between tip and sample: where a molecule attracts or repels. The whole tip contributes, not only its last atom. The challenge asks for the energy in the shortest time, with high confidence, and the two parts separated.

## What we did
The method is **a colleague's** (folder `first_version/`, unchanged):
1. Correct each frequency reading for the delay of the feedback.
2. Write the energy as short-range terms ("apex", decay 0.5-1.2 Å) plus long-range terms ("bulk", 4-9 Å).
3. Fit them with a Bayesian linear model, which also gives an uncertainty.
4. Choose the next point where the uncertainty is largest ("adaptive"), or spend most points close to the surface ("focused").

We then measured the error against time, from 8 to 300 s, next to the simple method: evenly spread points, same fit. (The classical dense grid of force curves with direct inversion was not run.) With more data the fit gets finer (6, 9 or 12 functions per axis, chosen on 10 other surfaces).

## Results
![True and rebuilt energy](energy_map.png)
*Energy at the closest height, same colours in each row. The two surfaces are the median ones of their family (error of the total energy after 300 s).*

**Total energy:** broad slopes appear that do not exist, so one cannot tell which side or which spot is lower. **Apex:** the spots are in the right place, with roughly the right depth.

![Error against time](energy_time.png)

Mean error in meV of the lateral contrast (mean of each height removed) on 30 new surfaces, half with the model's own formula, half with Morse bonds and a van der Waals tail. Low is good. "Good maps": error below half that of a flat map, a limit fixed before this test.

| Measuring time | 8.2 s | 16.5 s | 30 s | 60 s | 120 s | 300 s | Flat map |
|---|---|---|---|---|---|---|---|
| **Total**, evenly spread | 15.9 | 14.4 | 13.9 | 14.3 | 14.0 | 14.6 | 16.7 |
| **Total**, adaptive | 16.7 | 14.5 | 13.1 | 12.7 | 12.0 | 13.0 | 16.7 |
| Good maps of 30 (evenly / adaptive) | 3 / 3 | 6 / 4 | 6 / 7 | 6 / 6 | 5 / 6 | 2 / 7 | |
| **Apex**, evenly spread | 7.3 | 5.2 | 3.9 | 2.9 | 2.9 | 2.8 | 10.6 |
| **Apex**, adaptive | 6.0 | 4.8 | 4.0 | 3.3 | 2.9 | 2.8 | 10.6 |
| Good maps of 30 (evenly / adaptive) | 0 / 9 | 17 / 18 | 26 / 24 | 29 / 27 | 28 / 28 | 27 / 28 | |
| 95 % bars hold the truth, total / apex (evenly) | 97 / 99 % | 93 / 97 % | 80 / 98 % | 74 / 83 % | 60 / 56 % | 47 / 34 % | |

- **The gain over a flat map is small:** after 300 s -2.2 meV [-4.4, 0.2] for evenly spread points (worse than flat on 11 of 30 surfaces), -3.7 [-6.2, -1.1] for adaptive (10 of 30). In brackets, 95 % intervals.
- **Choosing the points** lowers the apex error by 19 % [13, 24] in 8 s and 8 % [3, 12] in 16.5 s. At 60 s it is 12 % worse, later equal.
- **Best total of four strategies:** the adaptive plan visited from far to near, 11.0 meV in 120 s, still only 5 good maps of 30.

**Where the error sits.** Mostly in broad slopes and bends. The bulk part hardly moves the frequency: 10 meV that decay over 9 Å are 0.016 Hz, while one reading scatters by 0.09 Hz. Our fit also lets the bulk part vary by 0.1-0.2 eV across the image, ten times more than on our surfaces. With a plane subtracted from every map, the error is 5.3 meV after 120 s and 6.7 after 300 s, flat map 10.3. On five surfaces, with this fit, neither perfect readings (8.1 meV) nor true decay lengths (11.9) were enough alone (11.0 without, 1.5 with both).

## Extra: a stiffer bulk part
![Same readings, two fits](energy_slope.png)
*Same surfaces, same 300 s of evenly spread readings. Only the slopes and bends allowed to the bulk part change.*

Chosen on the 30 surfaces above, after the results; then tested unchanged, by a rule written before, on 24 new ones (12 of each family) in the full simulator. Error in meV [95 % interval].

| Total energy, evenly spread, 24 new surfaces | 16.5 s | 60 s | 120 s | 300 s | Flat map |
|---|---|---|---|---|---|
| Fit as above | 12.7 | 12.4 | 13.2 | 12.5 [10.6, 14.6] | 16.9 |
| **Bulk part ten times stiffer** | 10.6 | 7.0 | 6.3 | **6.0** [5.0, 7.1] | 16.9 |
| Good maps of 24 (as above / stiffer) | 3 / 5 | 5 / 20 | 3 / 22 | 6 / 23 | |

- **It relies on a bulk part that varies little.** Ours has slopes up to 10 %. Stiffer minus old fit on 10 surfaces after 300 s: -3.9 [-6.5, -0.8] with slopes twice as steep, no clear gain at four times (-1.4 [-4.6, 2.0]). After 60 s: no clear gain at twice, a loss at four times (4.1 [1.0, 6.4]).
- **Stiffness chosen from the readings alone:** 7.0 meV after 300 s (18 good maps), but 10.4 after 60 s (5).
- **Weaker with a van der Waals tail:** 7.7 meV (4.2 without). **Not repaired:** level (99 meV off), error bars (hold the truth 30 % of the time).

## Extra: the frequency map of a real molecule
![Strategies and CoPc map](c305.png)
*Top: 40 other surfaces, 6 functions. Bottom: CoPc, real map and three reconstructions at the closest height.*

This checks the frequency, not the energy. Focused sampling has the lowest error in 8 of 8 orientations: 0.40 Hz against 0.50 for evenly spread points in 16.5 s, 0.50 against 0.80 in 8.2 s. A flat map has 0.72. The 95 % bars of focused sampling hold the truth only 59 % of the time (16.5 s).

The numbers of the first version were reproduced. Its 50 % gain of focused over adaptive holds at equal time (49-60 %); against evenly spread points it is 20-37 %.

## Why we believe it
- The frequency shift of our surfaces agrees with a direct numerical integral of the force.
- For the main table, settings and the limit for a good map were fixed before the 30 surfaces were used. One noise seed.
- A second program, written separately, gives the same errors for evenly spread points.

## Limits and open doubts
- **Absolute values are wrong too.** After 120 s the total is off by about 95 meV of 337 (145 with a van der Waals tail), the apex by 8 of 15.
- **The split is an assumption.** A microscopist of the team finds it acceptable. The numbers still depend on it: other plausible decay lengths move the mean apex energy by 15-50 meV and the frequencies hardly notice ([Sweetman and Stannard 2014](https://doi.org/10.3762/bjnano.5.45)). The proposers instead measure curves on clean substrate at the corners of the image; we do not. It may fix the level.
- **No energy is known for a real sample:** all energy results are simulation only.
- **Real time will be longer:** lateral moves cost nothing in the simulator.
- **To ask:** the noise of a 14 ms reading (we use 0.12 Hz and allow 0.28 for model error); in the CoPc file, is z the centre or the lowest point of the oscillation (we assume the centre)?
- The depths of our surfaces (0.1 eV wells, 0.3-0.8 eV bulk, slopes up to 10 %) are our guesses.

## How to run it
At the repository root: TipVoxel in `ext/TipVoxel`, the CoPc file in `data/3.5/`, a Python environment (numpy, scipy, h5py, matplotlib) in `venvs/c3_05`. In this folder: `python check.py` (under a minute), then the `time_` commands at the end of `run.sh` (about 100 minutes). Everything: `bash reproduce_first_version.sh; bash run.sh`. Tables are in `results/`. Run for this page: `check.py` and the `time_` scripts; the CoPc and 40-surface runs are older.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Simulator: [TipVoxel](https://github.com/yunusedogan/TipVoxel) (PolyForm Noncommercial, not copied here). CoPc data: Y. E. Dogan, P. Zahl, E. I. Altman, U. D. Schwarz, "Three-Dimensional Scanning Tunneling Current and Frequency-Shift Dataset of CoPc on Au(111)", [doi:10.5281/zenodo.25105350](https://doi.org/10.5281/zenodo.25105350), CC BY-NC 4.0. `c305.png` shows this data: non-commercial use only, not covered by the MIT licence of our code.
- The proposers' dense-grid method: [Wang et al., ACS Nano 2024](https://par.nsf.gov/biblio/10543782).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
