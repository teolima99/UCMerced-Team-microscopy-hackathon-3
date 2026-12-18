# 1.2, details of the probe-microscope part: filling a live-cell scan and planning the lines of the next frame

The overview and the STEM part are in [README.md](README.md).

> **In one sentence:** which lines can the next scan skip? With 25 % of the lines measured, planning them from the previous frames cuts the error of the filled image by 17 % (June 16-17, 2020; only without one broken-off scan, with it the error is 27 % higher) and 26 % (files 001-093) on two recordings of slowly changing cells,
> against the same number of evenly spaced lines. On two other recordings the gain is small and not sure, and on the 2022 scans there is none once images that look faulty are set aside.

| | |
|---|---|
| Status | filling, uncertainty and next-frame planning done; gain shown on two of four long recordings not used for tuning with 25 % of the lines, on one with 40 % |
| Data | real: live cells by scanning ion conductance microscopy (SICM), 590 images, [Zenodo 24306933](https://zenodo.org/records/24306933), CC BY-SA 4.0 |
| Please check first | several 2022 files seem to show two scans in one image ("Limits", point 1): are they faulty? |

## The problem
In SICM a glass pipette scans a living cell line by line, without touching it. The cell moves meanwhile, so it pays to measure only some lines and compute the others.
The challenge asks to fill the gaps, to say how sure each pixel is, and to **predict, from the previous frames and their uncertainty, which lines the next frame can skip**.

## What we did
**Next frame.** No frame is ever seen complete: the first is measured on even lines, then the rule sees only its own filled frames.
1. For every possible gap, take the error that straight interpolation would have made there in the last filled frame.
2. Add a small part of the average error of a gap of that length: our uncertainty about what was never measured. Smooth over neighbouring lines, because the cell moves.
3. Find the set of lines with the lowest total (exactly, by dynamic programming). Measure them, fill the rest, repeat.

**Filling.** A network (U-Net, two copies) gives each missing pixel a value and an expected error, with or without the previous frame. On the same masks, made with the organisers' tool, we compare it
with straight interpolation and with *biharmonic* fill (the smoothest surface through the measured pixels).

**Data kept apart.** The rule was tuned on two recordings (June 4-5 and June 9-11, 2020) and frozen. The filling is tested on three days of 2022 that the network never saw.

## Results: the next frame
Mean squared error x 0.001 on the skipped lines (image scaled to 0-1; **lower is better**). Each column has the same number of measured lines.

| June 16-17, 2020: one cell, 55 frames | 15 % | 25 % | 40 % | 50 % |
|---|---|---|---|---|
| Copy the last frame, measure nothing | 0.880 | 0.880 | 0.880 | 0.880 |
| Random lines | 0.407 | 0.197 | 0.129 | 0.111 |
| Even lines, always the same | 0.173 | 0.116 | 0.088 | 0.081 |
| Even lines, shifted every other frame | 0.159 | 0.115 | 0.090 | 0.082 |
| **Planned from the previous frames** | **0.143** | **0.097** | **0.060** | **0.051** |
| Limit: planned on the frame itself | 0.107 | 0.069 | 0.045 | 0.036 |

**How far does this go?** The unit that counts is the recording, not the frame. Error of the plan divided by that of even lines (below 1 is a gain):

| Recording | Frames | 25 % | 40 % |
|---|---|---|---|
| June 4-5, 2020 (used for tuning) | 62 | 0.59 | 0.46 |
| June 9-11, 2020 (used for tuning) | 269 | 0.82 | 0.72 |
| **June 16-17, 2020 (independent)** | 55 | **0.83** | **0.68** |
| **Files 001-093, no date (new for the rule)** | 79 | **0.74** | 0.77 |
| Files 02-33, no date (new for the rule) | 26 | 0.87 | 0.97 |
| Files 002-052 (2), no date (new for the rule) | 45 | 0.97 | 0.93 |
| 2022, 8 days, all images | 29 | 0.96 | 0.88 |
| 2022 without images made of two scans | 22 | 1.02 | 1.04 |

Four recordings are too few to give a range for other cells. Inside June 16-17 the 95 % range is 0.76-0.87 (25 %) and 0.58-0.74 (40 %), from redrawn blocks of 50 minutes.

**The three recordings without a date** (153 files, 150 planned frames) carry only a number. The number is the time order: the most similar image is at most 2 numbers away for 98-100 % of the images. Files 001-093 and 02-33 each follow one cell; in 02-33 the view
jumps twice (correlation of neighbours 0.06 and 0.44). Files 002-052 (2) show many cells that change fast (images 5 numbers apart: correlation 0.28, against 0.93 in 001-093). Before the ranges were computed, but with the averages already known, we fixed that a gain counts only if the whole 95 % range (blocks of 6 frames) is below 1:

| Planned / even | 15 % | 25 % | 40 % | 50 % | Gain shown (25 %, 40 %) |
|---|---|---|---|---|---|
| Files 001-093 | 0.68 (0.60-0.78) | 0.74 (0.63-0.85) | 0.77 (0.53-1.02) | 0.79 (0.46-1.10) | yes, no |
| Files 02-33 | 0.94 (0.73-1.21) | 0.87 (0.72-1.15) | 0.97 (0.72-1.30) | 1.14 (0.76-1.49) | no, no |
| Files 002-052 (2) | 0.94 (0.91-0.99) | 0.97 (0.89-1.04) | 0.93 (0.84-1.04) | 0.98 (0.89-1.09) | no, no |

With no line cut the ratios at 25 % and 40 % are 0.71 and 0.64, 0.79 and 0.98, 0.70 and 0.65; by the same limit 001-093 and 002-052 (2) would then pass at both. We keep the cut as the main result, because in 002-052 (2) the first line is off by more than 0.1 of the full range in 65 % of the frames, and a fault that stays at the same place favours the plan. In 001-093 it is off in 11 % only, so there the cut may be too strict.
In files 001-093 at 40 % one frame (036) carries a third of the error of the plan; the typical frame has half the error of even lines (median 0.52).
These files trained the filling network, but the rule uses no network. **So we claim a gain for slowly changing cells with a quarter of the lines, shown on two recordings (perhaps of one cell, see "Limits", point 6), and not in general.**

![Next frame](next_frame.png)
*A: the lines crowd where the cell is steep. D: below the dotted line the plan wins.*

## Results: filling one image
Three days of 2022, 16 frames, mean squared error x 0.001. Ranges go over four amounts of missing pixels.

| Damage | Linear | Biharmonic | Network | Network + previous frame (11 frames) |
|---|---|---|---|---|
| Random lines, 10-75 % | 0.7 - 1.9 | 0.7 - 1.8 | 0.7 - 1.9 | 0.6 - 2.9 |
| Regular lines, 10-75 % | 0.7 - 1.4 | 0.7 - 1.6 | 0.8 - 1.2 | 0.6 - 1.1 |
| Pixel runs, 10-73 % | 0.7 - 26 | **0.6 - 2.2** | 0.7 - 6.0 | 0.6 - 20 |
| Round holes, 5-38 % | 9.5 - 36 | **4.2 - 11** | 6.6 - 23 | 23 - 34 |
| Bottom cut off, 25-90 % | 50 - 77 | 43 - 73 | 34 - 54 | 37 - 63 |

**For missing lines, straight interpolation is as good as the network.** The network has the lowest mean error only when a large block is missing, and nobody fills that well. Over all cases, biharmonic against network:
PSNR 27.3 and 26.1, SSIM 0.87 and 0.85, correlation 0.85 and 0.83 (higher is better).

**The previous frame helps only if it looks like the new one.** On the same frames it raises the network's error in 2022 (from 11 to 18). On June 17, 2020 it lowers it (from 5.8 to 0.3), but that night also
served to choose the saved version of the network, so this is not an independent test.

**Is the stated error honest?** The 90 % interval of the network holds 91 % of the true values in 2022, but only 72 % when it uses the previous frame: too sure of itself.

**Choosing lines during the scan** (half even, the rest where the network is least sure) gives 0.39 against 0.51-0.56 for even lines at 40 %, but these are 7 frames and only 4 improve (all 7 if no line is cut): not proven. The microscope must also go back.

![Filling](summary.png)

## Why we believe it, and what we corrected
- **A leak was removed.** An earlier version tested on June 11, 2020, which continues without a pause a recording used for training. We compared every test image with all training images, also shifted and mirrored: none is repeated.
- **Scans saved twice.** Three 2022 files repeat the scan before them, so the "previous frame" was the answer. They are out.
- On June 16-17, one fixed plan for all frames, or a plan never renewed, is about as good as even lines: the renewal matters. Using only every 6th frame (50 minutes apart) keeps the gain (0.71-0.83).

**Two choices were made after a first look at the test.** Ratio at 25 % and 40 % with and without them:

| | June 16-17, 2020 | 2022 |
|---|---|---|
| As above: 3 lines cut at top and bottom, one stopped scan left out | 0.83, 0.68 | 0.96, 0.88 |
| No line cut | 0.79, 0.67 | 0.54, 0.48 |
| Stopped scan kept | **1.27, 1.46** | 0.96, 0.88 |
| Neither choice | 0.69, 0.74 | 0.54, 0.48 |

The line cut lowers our gain. The stopped scan matters more: it broke off after a few lines (95 % of its lines are empty; in every other scan at most 12 %), and the plan does so badly on this one frame that the average of the night is lost, although 95 % of the frames still improve.
For the filling of the 2022 images neither choice changes the conclusions: without the cut, all cases together give 17.2 for linear, 14.8 for biharmonic, 13.7 for the network (17.7, 13.7 and 13.0 with it).

## Limits and open doubts
1. **Images made of two scans.** All files of 2022-04-20, and some of 04-19 and 04-22, have a sharp step at one line, as if a stopped scan were shown over an older one. The plan gains there because the step hardly moves. *To look at:* raw files.
2. **First scan line.** In two thirds of the 2022 scans it differs from the second by more than 0.1 of the full range; in June 2020 it does not. If it is real, cutting it is wrong. *To look at:* approach of the pipette.
3. **No safety stop.** If the new lines disagree with the last frame, the scan should go back to even lines. This is not built; the stopped scan shows that it is needed.
4. **Uncertainty helps little.** The error expected on each filled line got weight zero in tuning; only the average error of a gap stayed. The network's own error did no better on June 16-17.
5. **Lines, not seconds:** uneven jumps may cost time or disturb the cell. Each image is scaled with its own full range, unknown in a real scan.
6. **Same cell?** The files do not say whether the recordings show different cells, or when the numbered ones were made. The images differ: no numbered file repeats a tuning image (highest correlation 0.87, two cells of similar outline; neighbours in time reach 0.98).
7. No SICM expert has judged the filled surfaces.

## How to run it
Unpack the images in `data/1.2/Images/`; clone the [kit](https://github.com/KalininGroup/2026_ML_for_Microscopy) in `ext/2026_ML_for_Microscopy`. Python 3 with NumPy, SciPy, Pillow, Matplotlib; PyTorch and scikit-image for the network.
```bash
cd challenges/c1_02_fill_gaps
python next_frame.py test > results/next_frame_test.txt      # no network; NPROC=32: 2 min
python next_frame_undated.py > results/next_frame_undated.txt # the three recordings without a date; 3 min on one core
python next_frame_net.py 32 > results/filling.txt            # trained networks in weights/; 23 min on 32 cores
python next_frame_net.py 32 all > results/filling_uncut.txt  # no line cut, stopped scan kept; 16 min
python first_line_check.py > results/first_line_check.txt
python figure_next_frame.py && python figure_summary.py
```
These steps were run again from a clean folder. Not run again: the tuning (`python next_frame.py tune`, 30 min on 10 cores) and the training (`bash challenges/c1_02_fill_gaps/run_train.sh` from the repository root, 26 min on a large GPU).

## Sources
- Images: Z. Ayar, M. Penedo, J. Shi, B. Drake, G. Fantner (EPFL), CC BY-SA 4.0; the figures here contain them. Kit and challenge: Zahra Ayar Dulabi.
- Skipping points in SICM: [a compressed-sensing study](https://doi.org/10.1063/1.5048656) (abstract read) also prefers evenly spread points to random ones. It does not use previous frames.
- Choosing points during the scan with a network, on a real X-ray microscope: FAST, [Kandel et al. 2023](https://doi.org/10.1038/s41467-023-40339-1), under 25 % of the points were enough.
- Simple fills: [Reddy and Kalinin 2026](https://arxiv.org/abs/2609.10638) find that once the true mask is given, classical methods are "competitive or better" than their own. We see the same for missing lines.
- We found no published method that plans the lines of the next SICM frame; our search was short.
