# 3.20 When can an electron hologram be trusted?

> **In one sentence:** repeated frames tell us when random noise is small enough, but not when the reference is wrong. On a real magnetite cube our rule accepted 39 of 42 places, typically ±0.023 rad, although the same measurement in the two empty corners gave -0.10 and -0.20 rad, where nearly zero is expected. With a check on empty areas it accepts none. **This is an example, not a test:** we knew the slope before we added the check. The check also costs good data: where the truth is zero it refused 168 of 882 accepted results (19 %, about 10 % expected).

| | |
|---|---|
| Status | solved for random noise (simulated scenes); on the one real specimen the answer is "do not trust yet": the cause of the slope is open |
| Data | simulated with the starter kit (truth known); real: 30 object and 30 reference frames of a magnetite cube, and 38 pairs of vacuum |
| Checked by a microscopist of the team | a constant error of the reference of around 0.2 rad is typical, and a vacuum region is not always in the field of view to check it. Our reading: our values in the empty corners (-0.10 and -0.20 rad) are of that order, but they differ by 0.10 rad, so they are not one constant error, and the cause of the slope stays open. Where no empty area is in view, our check cannot be made |
| Please check first | the slope in figure 1b: a wrong reference, charging, or a real long-range field? |

## The problem
A hologram is a pattern of fringes. Their shift gives the phase of the electron wave, and from it electric and magnetic fields. A second hologram without specimen, the reference, removes the distortions of the microscope. The task: measure the phase difference between two rectangles within 0.03 rad, give an error bar, and after 4, 8 or 16 pairs decide to **accept**, **acquire more** or declare the measurement **invalid**.

## What we did
1. **Noise.** In the Fourier transform the fringes form a spot. The ring around it holds only noise, so 4 pairs are enough to know it. We carry it to the final number and to each pixel of the phase and gradient maps. The kit uses the spread of 4 to 16 repeated results instead.
2. **Repeats** are used to ask whether something moved between frames.
3. **Forecast.** If far more than 16 pairs are needed, stop.
4. **Empty area.** Where the image has an area without specimen, the same difference should be nearly zero there. If it is not zero within its own bar: invalid. Strictly, the phase can change in vacuum too, because electric and magnetic fields reach out of the specimen. So an alarm means "wrong reference **or** long-range field", not "wrong reference".

## Results on the real specimen
![Real specimen](real.png)
*Figure 1. a: raw frame. b: the colour changes steadily across an even film. c, d: each square is one measurement (right minus left, 37 nm apart). All 42 places of a fixed grid are shown.*

| Accepted | Our rule, no check | **With the check** | Kit's rule |
|---|---|---|---|
| Plain film, 30 places | 30 | **0** | 30 |
| Cube or film edge, 12 places | 9 | **0** | 7 |
| Reference against reference (truth is zero), 882 cases | 882 | **714** | not run |

- **Repeating does not help.** On plain film, 4 pairs and 14 later pairs agree (13 mrad rms). But the film shows -0.155 rad on average, and the phase published by the data authors +0.007.
- **The two maps differ by one constant slope.** Our value minus the published one is -0.162 rad on average over the 30 film places, with a scatter of 0.010, and -0.18 and -0.17 in the corners. This is 0.3 % of the horizontal fringe frequency.
- **The cube's own magnetic field is too small to explain the corners.** A cube of about 60 nm, fully magnetised in the worst direction, gives at most 0.012 rad there (0.02 for 70 nm): 5 to 17 times less than we see. Near the cube its field is not negligible (up to 0.09 rad at 116 nm). Charging, or magnets outside the image, are not excluded.
- **We do not subtract the slope:** the corners disagree by 0.10 rad in our map and by 0.11 in the published one, three times the tolerance. No single slope makes both flat.
- **The check has a price.** Between groups of reference frames it refused 4 of 21 comparisons, where about 2 were expected; all 4 share the first group. It would also refuse a correct measurement of a real long-range field.
- **Moving edges are a second failure.** 6 of the 9 places accepted at the cube or film edge differ from later frames by 36 to 300 mrad. The specimen moves and we stop before it shows.

## Results on simulated scenes
1200 test scenes, half with the kit's six conditions, half with random dose and contrast. Errors are over the accepted scenes (low is good); fixed numbers of frames accept everything, also hopeless scenes.

| | Fixed 4 pairs | Fixed 16 pairs | Kit's rule | **Ours** |
|---|---|---|---|---|
| Scenes accepted | 100 % | 100 % | 22.9 % | **33.8 %** |
| Wrong by over 0.03 rad | 54 % | 35 % | 1.8 % | **2.5 %** |
| Error bar holds (promised 95 %) | 98.0 % | 98.4 % | 95.3 % | **93.6 %** |
| Error bar, median (± mrad) | 204 | 65 | 24 | **26** |
| Error of the phase map, rms (mrad) | 641 | 323 | 23 | **28** |
| Error of the gradient map, rms (mrad per pixel) | 228 | 114 | 4.5 | **5.6** |
| Frames, object + reference | 8 | 32 | 24.6 | **12.3** |

Our accepted maps are about 25 % less precise than the kit's: we stop earlier and accept harder scenes. On the scenes that we accept, fixed 16 pairs are also more precise (21 against 28 mrad), with 32 frames.

**Fair comparison.** Our bar is less strict than the kit's. On 3600 other scenes, with a forecast for both rules and bars that hold equally often (95 %), we accept **34 %, the kit 27 %**. At the kit's own level the gain disappears (22 against 23 %).

![Simulated scenes](result.png)
*Figure 2. a: same frames, two error bars. b: every strictness of both rules, higher is better. c: phase map with its confidence (fringes weakened on purpose in one corner). d: real vacuum, measured against predicted error.*

## Why we believe it
- **Real vacuum:** 95.6 % of 2280 places lie within the predicted 95 % bar.
- **Wrong reference, simulated** (100 scenes per case): a slope of 0.06 rad is accepted wrongly in 98-99 % of the scenes without the check and in **24-36 %** with it; 0.12 rad in 99-100 % and 0-1 %. The check refuses 5 to 7 % of good scenes.

## Limits and open doubts
1. **What makes the slope?** Fringes that changed between object and reference, charging or a long-range field would look the same; if it is a field, our value may be right and the refusal wrong. We do not know if the data authors removed a plane. Their map is not flat in the empty corners either (+0.08 and -0.03 rad), so neither is proven right. *For a holographer: how flat should the corners be here?* A microscopist of the team says that a constant error of the reference of around 0.2 rad is typical: our corners (-0.10, -0.20 rad) and our difference to the published map (-0.16 rad on average) are of that order, so a wrong reference is a plausible cause. But the corners differ by 0.10 rad, so this is not one constant error, and the answer does not tell a wrong reference from charging or a field (our reading, not proven). A vacuum region is not always in the field of view: then step 4 cannot be made, and our rule cannot see such an error.
2. **One specimen**, and no independent test of the check on a real one.
3. **The check needs an empty area**, and misses errors smaller than its own bar (±0.023 rad here).
4. **Slow drift:** in simulation about one drifting scene in ten is accepted wrongly. Frames were not aligned.
5. **The gain in simulation comes from knowing the noise level.** Plain shot noise does as well there, because the simulator has exactly that noise; on real detectors it must be measured.
6. **Not claimed as new.** Noise carried from detector to phase: [Röder et al. 2014](https://doi.org/10.1016/j.ultramic.2014.04.002) (only the record seen).
7. The gradient is not a field: that needs thickness and the separation of electric and magnetic parts.

## How to run it
Python 3 with numpy, scipy, pandas, matplotlib, pillow; rosettasciio for the magnetite files. From the main folder:
```bash
git clone https://github.com/DL4EM/michack3-trustworthy-holography data/3.20/kit
mkdir -p data/3.20/vacuum && cd data/3.20/vacuum && PYTHONPATH=../kit/src python3 -m holo_challenge.download && cd ../../..
# for figure 1: the files of Zenodo 21108532 (3.4 GB) into data/3.20/magnetite
bash challenges/c3_20_trust_the_field/run.sh        # about 25 minutes, no GPU
```
The part for the real specimen was run again from the raw files on a second computer, with the same results. `notebook.ipynb` replays simulated acquisitions with confidence overlays.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Kit: [michack3-trustworthy-holography](https://github.com/DL4EM/michack3-trustworthy-holography), Bashir Kazimi and contributors, MIT.
- Magnetite: [A. Clausen, M. Khelfallah](https://zenodo.org/records/21108532), CC BY 4.0. Vacuum: [HoloDenoiser](https://zenodo.org/records/22226804), CC BY 4.0.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
