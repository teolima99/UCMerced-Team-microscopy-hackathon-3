# 1.2, details of the STEM part: is the crystal kept when lines are skipped?

The overview and the part on living cells are in [README.md](README.md).

> **In one sentence:** in a STEM, do not skip whole lines: with the same electrons, **a faster scan of every line keeps the atom columns better** (F1 0.915 against 0.896 for skipped lines with our best fill, and 0.938 if the fast scan is cleaned by the same method).
> If 12.5 % of the lines is all you have, uneven lines and a fill that learns the crystal gained +0.09 over even lines and interpolation (0.896 against 0.807) in a first test, **but not on 20 sessions never used before** (0.735 against 0.774).
> **That fill can also hide defects:** it showed 50 % of the weakened columns, interpolation 75 %, and its uncertainty map gives no warning.

| | |
|---|---|
| Status | tested, no general gain from skipping lines. No scan was really made sparse |
| Data | real full scans: 76 images of [STEM-Bank-26](https://arxiv.org/abs/2610.36086), CC BY 4.0 according to its paper |
| **Computed, not recorded** | the skipped lines, the fast scans and the weak columns |
| Please check first | the same area scanned both slowly and fast, and images with known vacancies, would replace what we had to compute |

**A microscopist of the team on the weak columns in the lower row of the figure:** "There seems to be a lot of error within these weak columns. Trust them loosely." For real data he pointed to [this publication](https://www.nature.com/articles/s41598-021-99914-5); we have not used it yet.

## Is the structure kept?
Lines were removed from full scans. One column finder reads both images. **F1** joins missed and invented columns (1 is perfect). **Error** is the typical shift of a column; the full scan itself is uncertain by about 6 pm.
Before removing lines we dimmed 6 % of the columns by half, like a half vacancy: **seen** is the share recognised as weak, **false** the share of intact columns called weak.

The **Gaussian process** (our fill) treats the image as a random pattern whose frequencies (the crystal) are unknown and learns them from the measured lines of that image alone. A **hopping beam** jumps between neighbouring rows while it moves along the line.

| 12.5 % of the electrons | F1, first test | Error, pm | Seen | False | **F1, new sessions** |
|---|---|---|---|---|---|
| Even lines, interpolated | 0.807 | 20.5 | 0.75 | 0.18 | **0.774** |
| Uneven lines, Fourier fill (simple, classical) | 0.877 | 16.1 | 0.08 | 0.04 | 0.636 |
| Uneven lines, Gaussian process | 0.896 | 14.6 | 0.50 | 0.06 | **0.735** |
| Hopping beam, smoothest surface (simple) | 0.893 | 12.3 | 0.79 | 0.08 | 0.836 |
| Hopping beam, Gaussian process | 0.932 | 9.5 | 0.67 | 0.05 | 0.871 |
| **Every line, 8 times faster, no fill** | 0.915 | 10.2 | 0.81 | 0.06 | 0.833 |
| **Every line, 8 times faster, Gaussian process** | 0.938 | 8.4 | 0.70 | 0.04 | 0.863 |

*First test: 22 images, 16 sessions. New sessions: 26 images, 20 sessions. Only images in which the finder is repeatable.*

![STEM](stem.png)
*Red squares: dimmed columns that the picture hides. B to D: first test. E: the same methods on new sessions; our fill (orange) falls below interpolation (blue).*

- **The gain did not survive.** First test: +0.09 (95 % range 0.02 to 0.17, sessions redrawn, not images), but four images of MoS2 and hBN with coarse pixels give most of it (+0.37 on average, +0.03 on the other 18). New sessions, all settings frozen: **-0.04** (-0.07 to -0.01). Five images of CoPt particles give most of this loss (-0.16 on average); on the other 21 the two are equal (-0.01). At 25 % ours is also behind (-0.03); only at 6.25 % it leads (+0.07, 0.02 to 0.12), where the structure is lost anyway (F1 0.62). At the same distance between lines as in the first test (100-170 pm) the difference is +0.02 (-0.04 to 0.08). The new images are harder (finer pixels, small particles, some blurred) and were taken by a fixed rule, not by eye. A clear gain was seen only on large flat crystals with coarse pixels.
- **At equal dose whole lines lose** at 6 to 25 % of the electrons, in both tests. The hopping beam draws level with the fast scan when both are cleaned by our method; with a simple fill it is 0.04 lower. [Van den Broek 2019](https://arxiv.org/abs/1801.02388) explains it: with counting noise alone, skipping adds no information. [Nicholls 2021](https://arxiv.org/abs/2112.11955) found the sparse scan better on a microscope; it may pay if the detector adds noise or the scan cannot go faster.
- **Crystal fills hide defects.** A nearly perfect lattice is what the method assumes, so half of the weak columns look normal at 12.5 % in the first test; the simple Fourier fill hides 92 % of them. Ours raises fewer false alarms than interpolation, but over all limits it separates weak from intact columns no better (AUC 0.83 and 0.85; fast scan 0.94). On the new sessions weak columns are hard to see for every method (seen: 0.46 interpolation, 0.41 ours, 0.50 fast scan).
- **The uncertainty does not warn.** The usual map hardly points at wrong columns (AUC 0.56; 0.5 is chance) and gives no usable alarm for hidden defects. The average size of the position error is right (18.9 pm, real 19.1).
- **How close must lines be?** (first test) Even lines keep the structure (F1 above 0.95, limit fixed beforehand) with 33 % of them. F1 is 0.97 up to 40 pm apart, 0.94 at 40-60 pm, 0.80 at 100-130 pm, 0.41 above 170 pm. At 25 % of the lines no fill gains more than 0.01 over interpolation (0.935).
- **Single heavy atoms** are not helped: at 25 %, F1 is 0.78 for interpolation, 0.65 for ours, 0.86 for the fast scan (3 images only).

## Limits and open doubts
1. **The sparse and fast scans are computed from full ones.** A real fast scan adds line-return time, detector lag and distortion; a real sparse one has less drift. *To look at:* the same area scanned both ways.
2. **We drew the weak columns.** *To look at:* images with known vacancies.
3. **The first test was not fully blind:** the solver of our fill was repaired, and all cases run again, after part of it had been seen (settings unchanged). This is why the new sessions were added; they were filled once.
4. **The truth is a noisy full scan** and shares electrons with the input. With truth from other electrons the order stays (12.5 %: 0.77 even, 0.87 uneven, 0.89 fast).
5. Only our fill, the dictionary and the Fourier fill have settings; each was tuned on the same 14 tuning images (6 to 13 settings each). The Fourier fill was added after the first test. Cubic, smoothest-surface and dictionary fills of lines gain at most 0.01 over interpolation.
6. FSHNet, a published network for sparse STEM, was not run (it expects scattered points).

## How to run it
```bash
cd challenges/c1_02_fill_gaps/stem          # Python 3: NumPy, SciPy, PyTorch, scikit-image, Matplotlib, rosettasciio
python images.py ../../../data/1.02_stem/cand                # about 500 MB
python run.py fresh results/fresh.jsonl 4                    # new sessions, about 80 min on 4 cores; skips cases saved in results/
for p in test dose split hidden fourier; do python run.py $p results/$p.jsonl 60; done      # first test, 1 h on 64 cores
python summary.py > results/summary.txt; python figure.py
```
From a clean copy we ran the download, `fresh`, `fourier`, the summary and the figure. Of the other parts only four cases were run again, on a second machine, with the same numbers.

## Sources
- STEM images: G. G. Hollyer and E. A. Stach, CC BY 4.0; cropped, rescaled, changed as described.
- Hopping beam: [Kovarik 2016](https://www.osti.gov/biblio/1332608) (abstract read). Skipping lines on existing scan units: [Peters 2022](https://arxiv.org/abs/2211.06954) (read in part).
