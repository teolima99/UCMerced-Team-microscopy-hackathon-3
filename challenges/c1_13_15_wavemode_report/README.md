# 1.13 + 1.14 + 1.15 From a raw WaveMode file to a checked report

> **In one sentence:** one command turns a raw `.nhf` file into maps of stiffness and adhesion, regions, numbers with uncertainty and a list of what the file does **not** support, in 1-2 minutes; on two maps from Nanosurf's probe WM0.8PTD the rule for the regions, fixed before on other maps, separates two materials and the two scans agree (ARI 0.90 and 0.88); the contact point is given on 96 % of the curves at 10 kHz, but **on only 40 % at 18 kHz, where 80 % of the soft curves are refused**.

| | |
|---|---|
| Status | partly solved: regions, slope, adhesion and energy loss work on the new probe (unit and sign of the stored delay confirmed by Nanosurf); the contact point is given at 10 kHz and on the slow lever (accuracy on real curves unknown), not on soft areas at 18 kHz |
| Data | real. **Test:** 2 maps of an SBS-PS blend (soft rubber-like / hard polymer), probe WM0.8PTD, 10 and 18 kHz. **Development:** 7 recordings of one place of a "PS-LDPE" blend, slow lever, 4.9 kHz. Also 1 SBS-PS map from Nanosurf's Python package |
| Please check first | the depth after first touch on soft areas at 10 kHz: 24 nm, where simple contact theory gives about 7 (below the table). A pulled-up neck, or a first touch marked too early? |
| Confirmed by Nanosurf | the stored delay is in seconds and moves the free wave earlier, as the code does; two phases are expected in the SBS-PS maps, sometimes a second SBS phase; either definition of the contact point is fine if it is stated |

## What it cannot do
- **Contact point on soft areas at 18 kHz:** 80 % of the curves are refused, so the report gives no number there. On the curves it keeps, how far it is from the truth is unknown: these maps have no reference ([1.15](../c1_15_joint_contact_point/README.md)).
- **No elastic modulus**, and no independent truth: nobody has labelled these maps, except for the discs we, the authors of the method, marked by eye.
- **No count above two:** the report says "at least two"; regions are listed apart. In these SBS-PS maps two phases are expected, PS and SBS, and sometimes a second SBS phase (confirmed by Nanosurf; Gunstheimer et al. show two soft phases). We looked for it by a rule fixed beforehand and do **not resolve** it (below).
- **Small discs in the SBS-PS maps:** at 10 kHz it outlines 14 of 54 discs counted by eye, at 18 kHz none (PS-LDPE test maps: 219 of 268, [1.13](../c1_13_force_segmentation/README.md)). What only the threshold sees is shown as "other stiff spots". If these are more than the outlined discs, the report gives **no number of discs** and says that the two rules disagree: so it does at 10 kHz. At 18 kHz it shows neither discs nor fibres.

## The problem
Every pixel of a WaveMode image holds a force curve. Three questions: which materials are where ([1.13](../c1_13_force_segmentation/README.md)), how many points per curve are needed ([1.14](../c1_14_force_reconstruction/README.md)), where the tip first touches ([1.15](../c1_15_joint_contact_point/README.md)).

**In-contact slope**: bending of the cantilever per nanometre of travel in contact; 1 = rigid, lower = softer. **Adhesion**: largest pulling force. **ARI**: agreement of two segmentations, 1 = identical, 0 = chance.

## What we did
1. **Height calibration**, from the best source: a map on a hard sample, the values in the file, other maps of the probe, or the stiffest pixels, with a warning.
2. **Split** by a threshold on the slope, then tests: two populations, same in the backward scan, not scan bands, different adhesion. If one fails, the report says "one material, or a second one not resolved".
3. **Regions**, by comparing each spot with the matrix beside it: large stiff areas, discs, fibres, matrix.
4. **Contact point** on 48 x 48 pixels with the joint network of [1.15](../c1_15_joint_contact_point/README.md), trained on simulated curves that contain the noise and the free waves of these files. **Our contact point is first touch**, where the gap closes on the approach: indentation and modulus are counted from it (a microscopist of the team agreed). The lowest point of the dip is given beside it. It refuses a curve when it is not sure. If more than half of the curves of a region are refused, the region gets no number.
5. **Uncertainty** for each number; unsupported claims come first.

![Report of the 10 kHz map: topography, slope, adhesion, regions, histogram, force curves, contact point](example_report.png)

*The 10 kHz map. Data: Nanosurf. Last two panels: how far the tip goes down after first touch, 24 nm on soft and 2 nm on stiff areas, and typical curves (those nearest to the median of their group, not picked) with the point we mark. **Open doubt:** simple contact theory gives only about 7 nm on the soft areas, see below the table.*

![The same report for the 18 kHz map](example_report_18khz.png)

*The 18 kHz map (data: Nanosurf), where the contact point is the weak part: 60 % of the pixels are refused (orange): 80 % of the soft ones, 40 % of the stiff ones. The dip is only 0.5 nm deep there.*

## Results on the new probe
All settings are those chosen on the PS-LDPE maps.

| | 10 kHz, 300 points | 18 kHz, 166 points |
|---|---|---|
| Stiff share (range) | 49 % (46-55) | 49 % (45-60) |
| Slope, soft / stiff | 0.73 / 1.00 | 0.60 / 0.91 |
| Adhesion, soft / stiff (nN) | 3.1 +- 0.1 / 2.7 +- 0.2 | 1.55 +- 0.10 / 1.14 +- 0.06 |
| Energy lost per cycle, soft / stiff (aJ) | 131 / 32 | 37 / 6 |
| Two scans agree (ARI): threshold / clustering of each scan | 0.90 / 0.92 | 0.88 / 0.94 |
| Points needed per curve, with a low-pass filter first (slow lever: 1 in 8) | 75 (1 in 4) | 42 (1 in 4) |
| Error of the rebuilt curve then, median (slow lever: 0.20-0.21 nm) | 0.06 nm | 0.05 nm |
| Our calibration / the one stored by Nanosurf | 0.795 / 0.787 (+1 %) | 0.835 / 0.883 (-5 %) |
| The same for the phase (degrees) | 3.2 / 2.9 | 4.2 / 4.0 |
| Contact point refused, soft / stiff | 7 % / 0 % | **80 % / 40 %** |
| Depth after first touch, soft / stiff | 24 / 2.0 nm | not given / 1.0 nm |

**On these maps our threshold is not better than usual clustering** (Gaussian mixture, `cluster_check.py`). Clustering fell to 0.39 at 10 kHz only when the model of one scan was carried over to the other. The threshold helps where one material is rare ([1.13](../c1_13_force_segmentation/README.md)).

**Two phases, as expected; a second soft phase is not resolved.** The rule was written before the result was seen (`third_phase.py`): inside the soft part, more than 5 pixels from a stiff area, a second cut must pass the same four tests as the first, and the histogram of the slope must have two peaks. It fails on both maps: one peak; the two halves are 2.2 and 2.4 widths apart (limit 3) and agree between the two scans by ARI 0.05 and 0.20 (limit 0.5). At 18 kHz the soft part has a texture a few pixels wide (one pixel is 3.9 nm) that partly returns in the backward scan (correlation of the slope 0.59; 0.39 at 10 kHz), but it is one population, not two. So the slope does not show a second SBS phase here; that does not prove there is none. The paper separates its two soft phases by the modulus, which we do not give. [Picture of the test](third_phase.png) (data: Nanosurf).

**Depth after first touch** is not the indentation of a simple contact law: it includes the stretch where the surface still pulls the tip in. For a ball on a soft solid, 2.7 N/m and 13 nN (push plus adhesion) would give only about 7 nm of the 24. Is the rest a pulled-up neck, or is our first touch too early? Only a sample of known modulus can tell.

Range: threshold moved by a quarter of the gap each way. With another fit window the regions agree by 0.80-0.93 at 10 kHz and 0.52-0.88 at 18 kHz (ARI).

![Error with fewer points, and our calibration against the stored one](new_probe.png)

*Left, centre: error with fewer points; dashed: the change between two scans. Right: our height factor against the stored one. Data: Nanosurf.*

**A check with an outside value.** Our estimate never reads the stored value, but shares its principle: a rigid surface gives slope 1 and no gap between approach and way back. It is 1 % high at 10 kHz and 5 % low at 18 kHz, where the stiffest pixels may yield a little. We assume the stored values come from a hard surface.

**The stored delay** is in **seconds** and moves the free wave **earlier** (confirmed by Nanosurf). It is 2.9 and 4.0 degrees of the period, like the values in the paper's table. The code already read it so, and no number changed.
- Our stiffest pixels give 3.2 and 4.2 degrees without reading it.
- With this sign the gap between approach and way back closes on the stiffest pixels (+0.1 and -0.2 nN, against +3.6 and +2.0 with the other sign), and they lose 30 and 5 aJ per cycle instead of 78 and 17 (`sign_check.py`).
- The paper gives no sign in words: on a hard surface it aligns the lowest point of the free wave with the force peak, so that the gap vanishes.

## PS-LDPE maps (development)
Two materials in all 7 recordings. The slope of the soft matrix follows the number in the file names, back and forth: 0.32-0.39 at "105-106", 0.52-0.64 at "95-96", so wear alone cannot explain it.

![The same place in four recordings, and the slope of the matrix in all seven](robustness.png)

*Data: Nanosurf.*

**Hypothesis:** the number is a temperature and polyethylene melts. No field of the files says so. **Question:** what is "deg", and which film is it?

## Limits and open doubts
- **Soft contact stiffness:** 2.7 N/m at 10 kHz, 1.4 at 18 kHz; force and place differ too.
- The limits of the tests were set by hand on the PS-LDPE maps; there 13 % of the crops without stiff pixels are called "two".
- `measure.py`, for a real instrument, ran only on our simulator.

## How to run it
Python 3.10-3.12, `pip install -r requirements.txt`; keep the folders `c1_13*`, `c1_14*`, `c1_15*` side by side.
- `python report.py FILE_OR_FOLDER --out reports`; optional `--reference HARD_SAMPLE.nhf`.
- Only the contact point, for every pixel if wanted: `python ../c1_15_joint_contact_point/predict.py --curves FILE.nhf --out OUT.npz`.
- `python sign_check.py FILES`, `python new_probe.py FILES` (about 10 minutes per map; its contact part tests our [older fit](../c1_15_contact_point/README.md), which fails on this probe), `python cluster_check.py FILES`, `python third_phase.py FILES`: the tables above, saved in `results/`.
- `python robustness.py` (after 1.13) and `python measure.py --out dry_run`.

Run again in a fresh installation: the report on the two new maps and one PS-LDPE map, and the dry run of `measure.py`. The contact point on these maps is the same as in the study of 1.15, curve by curve (within 0.15 of 612 samples, the same curves refused). Data: [challenge Drive folder](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs); the new maps are `2026-10-20_13-55-19_WMNMA_WM0.8PTD_SBS-PS_10kHz.nhf` and `2026-10-13_11-47-28_WMNMA_WM0.8PTD_SBS-PS_SP0.06.nhf` (18 kHz).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Gunstheimer et al., *Small* 2025, [doi 10.1002/smll.202507640](https://doi.org/10.1002/smll.202507640): method, force, calibration.
- [`nanosurf`](https://pypi.org/project/nanosurf/) 2.0.7 (MIT). Data: Héctor Corte-León and Hans Gunstheimer (Nanosurf). Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
