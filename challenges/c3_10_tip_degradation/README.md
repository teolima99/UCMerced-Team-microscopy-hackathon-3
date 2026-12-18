# 3.10 Noticing a damaged AFM tip while the scan is running

> **In one sentence:** how many scan lines pass before we notice that the tip has changed? On 50 simulated validation scans the alarm comes a median of 2 lines after the damage, but a mean of 81, because a few scans are missed, above all DNA
> (organisers' baseline: 184 and 283); the kind of damage is named with macro-F1 0.90 against 0.25.

| | |
|---|---|
| Status | partly solved. Alarm and kind of damage: good on most practice scans; **not reliable on DNA (7 of 14 damaged scans never noticed) and on some plain double tips**. Tip shape: only a radius, for blunting and fracture |
| Data | simulated, organisers' kit: 150 "train" and 50 "val" scans (1024 lines, trace and retrace, 1 or 5 nm per pixel, 5 classes). We trained on none of them |
| Please check first | the kit blunts the tip by 0.05 to 0.77 nm per line (median 0.17), at the median about 55 times faster than one published measurement (Novak 2024, rough silicon) and 400 to 3,200 times faster than another (Xu 2024, gold-coated silicon). **The simulated wear is strongly accelerated, so a delay counted in scan lines does not carry over to real wear** (doubt 1) |

## The problem
A tip that blunts, breaks, grows a second apex or picks up debris changes every later line, and the change can be read as sample structure. The detector gets one line at a time, never a later one. Score: lines between damage and alarm (a missed or early alarm costs the rest of the scan), with at most 5 % false alarms on clean scans; then the kind of damage and the tip radius.

## What we did
1. **Our own training scans** (`gen.py`). Surfaces: the analytic ones of the organisers' simulator, our drawings and 719 measured AFM images of a public set, without the laboratory from which the organisers took theirs (`real_surfaces.py`). Tip damage comes from the organisers' code.
2. **A network that cannot look ahead** (`net.py`, 1.8 M weights): convolutions over the current and 64 earlier lines, then a recurrent memory of the scan. Per line: damaged or not, which kind, tip radius.
3. **Network and alarm threshold chosen on the 150 "train" scans**: the network with the shortest delay there (76 lines; 119 for the average of two earlier networks), and the threshold at which none of the 30 clean ones alarms (0.976).

## Results
![One damaged scan that we find and two that we miss](c310_scans.png)
*Green: the line at which the tip changes. Top: a double tip, found after 2 lines. Middle: a missed double tip; from line 144 every ball is double, and we give no alarm. Bottom: a missed fracture; from line 805 the DNA threads are several times thicker, and the probability stays just below the alarm level. Chosen by rule: the first double tip of the validation set; of all damage we miss in the 200 practice scans, the one that changes the image most; the first scan missed in validation.*

50 validation scans (40 damaged, 10 clean), organisers' scorer. Baseline: their code and threshold rule.

| | Baseline | Ours |
|---|---|---|
| Lines lost, median / mean (low is good) | 184 / 283 | **2 / 81** |
| Alarms in time / too early / never, of 40 | 16 / 1 / 23 | **35 / 1 / 4** |
| Clean scans with a false alarm, of 10 | 1 | 1 |
| Kind of damage, macro-F1 (1 is perfect) | 0.25 | **0.90** |
| Radius error, blunting and fracture | 12.1 nm | **3.5 nm** |

![Delay per scan and probability line by line](c310_result.png)
*Left: each dot is one damaged validation scan (crosses: no alarm, or too early). Right: the answer line by line around the damage.*

- **The mean hides two groups.** 23 of 40 scans lose at most 2 lines, 31 at most 100; the worst five lose 219 to 698 and make 73 % of the total. With 40 scans the mean is uncertain: 35 to 138 (95 %, resampling).
- **Fracture and debris:** within 2 lines in 18 of 20 scans.
- **Blunting:** median 78 lines. Nanometres set the delay, not lines: on our own scans (`slow_blunting.py`, 40 per rate) the alarm comes after 12 nm of growth at 0.3 nm per line, 5 nm at 0.01. At 0.003, a measured rate, only 7 of 40 scans alarm.
- **Double tips:** 6 of 10 found in time, 1 alarm too early, 3 never noticed. In "train", 11 of 30 are found more than 100 lines late or never. In 7 of these 11 the second apex hardly touches the sample (it changes the image by 2.2 nm at most). **The other 4 are real misses:** there it changes the image by 11 to 36 nm, as in the middle row above.
- **DNA:** 14 damaged scans in "train" and validation: 4 found within 2 lines, 2 late (198 and 300 lines), 1 alarm too early, **7 never noticed**. All 7 are at 5 nm per pixel, where we notice none; at 1 nm per pixel every scan gives an alarm. One of the 7 changes nothing visible (below 0.1 nm).
- **Tip radius** (blunting and fracture only): at the last line it is off by a median of 1.5 nm on the 20 validation scans, at worst by 10 nm (14 instead of 24) and 9 nm (27 instead of 36). It does not reach the organisers: their file for the blind test has no column for it, and `predict_blind.sh` does not write it.
- **Surfaces that look real** (measured images or SimuScan drawings): mean 191 lines on only 6 damaged validation scans, against 62 on the 34 analytic ones. The false alarm is one of them.

## Why we believe it
- Network and threshold were fixed before this network was scored on validation. But validation is not untouched: we had seen the scores of the earlier networks on it.
- **Validation does not confirm our choice.** The older average does slightly better there: mean 78 under the same threshold rule, with no false alarm (68 against 74 under the organisers' rule). We did not switch, because that would be choosing on validation.
- It never sees the future: with all later lines replaced by a decoy, the answers do not change (`selftest.py`, organisers' audit).
- Two computers gave the same class and onset for all 50 scans, also with the sample type removed from the files as in the blind test; probabilities differ by 0.000002 at most.
- The wear rates disagree with the simulator, see doubt 1. The design agrees with Gordon et al., who read the tip state of an STM from a window of 20 lines and a recurrent network.

## Limits and open doubts
1. **Blunting rate.** Novak et al.: 4 to 20 nm after ten 512-line scans of hard rough silicon in the repulsive regime (0.003 nm per line on average), only 3 to 4 nm in the attractive one. Santos et al.: one scan at high amplitude can take the tip above 20 nm (line count not given: 0.03 to 0.07 nm per line if it had 256 to 512). Xu and Leng: on gold-coated silicon the tip diameter grew by 3.8 to 20 nm in 10 hours, 0.00005 to 0.0004 nm of radius per line (our division, one tip per setting). The kit's median of 0.17 is about 55 times faster than Novak and 400 to 3,200 times faster than Xu; only Santos comes close. A microscopist of the team says the range is massive: it depends strongly on the surface, the tip material and the roughness, and less than one scan line can ruin a tip while another lasts years of daily use on nice surfaces. So the kit's rate is neither confirmed nor excluded. Real wear can build up over several scans; our detector starts anew at each.
2. **False alarms** (limit: 5 %). On new clean scans (`far_test.py`): 2 of 200 simulated (1.0 %, 95 % range 0.1 to 3.6); 4 of 136 on real images (2.9 %, 0.8 to 7.4), all 4 at 1 nm per pixel: 4 of 68 there (5.9 %, 1.6 to 14.4).
   - **The 68 real images behind the 136 scans are not all new to the network.** They come from the test part of the public set, but 30 of them closely resemble a training image, often a second scan of the same place. These 30 gave 2 of the 4 alarms (2 of 60 scans), the other 38 gave the other 2 (2 of 76).
   - **Without look-alikes:** 3 of 156 scans (1.9 %, 0.4 to 5.5), on 118 images: those 38 at both scales and 80 smaller ones, too small for the training set, at one scale. The images and the simulated noise differ from the first test, so the lower rate is not an effect of removing look-alikes.
   - **How we measured it:** both images reduced to 12 x 12 pixels, all rotations and mirror images tried; correlation of 0.8 or more counts as a look-alike. The cut is rough. Of 12 such pairs opened by eye, 8 show the same place, 1 the same kind of lattice, 3 only a similar layout; just below the cut some pairs still show the same kind of sample.
   - Both upper ends are above 5 %: we cannot say the limit is met on real samples.
3. **Real images as "true surfaces"** already contain a tip's width, streaks, perhaps true tip changes. A microscopist should look at the early and false alarms.
4. **A double tip that touches nothing:** is it damage to report? The score counts it as missed.
5. **Same tip models in training and test**, one training run, never tried on a microscope. Damage before line 1 and debris that falls off are not covered.
   A retraining with more realistic surfaces failed the rule we had written before it, so the network here stays: on new scans the mean delay fell only from 78.8 to 75.1 lines, double tips did not clearly improve, and false alarms rose from 5 to 8 of 356 clean scans (upper end of the increase 2.8 points, our limit was 2).
6. **The perpendicular scan is not used.** The challenge offers a second scan at 90 degrees as a help; our detector reads one scan only. It is also weaker when the structures run along the scan line: on 20 new simulated samples (`angle_test.py`) it misses 1 of 15 damaged scans at 0 degrees and 4 of 15 at 90, among them all 3 gratings with horizontal bars. All practice scans are at 0 degrees. Is a grating scanned along its bars a case that matters in practice?
7. **Surface and tip shape:** the cleaned surface was not scored (the kit has no true surfaces); for double tips and debris no shape is rebuilt.

## How to run it
`PACKAGE` is the organisers' extracted folder (blind test or kit), `C` this folder. CPU only.
```bash
cd PACKAGE && sh setup_env.sh                                      # organisers' Python 3.12.16
sh setup_env.sh python -m pip install -r $C/requirements.txt       # adds CPU PyTorch 2.15.0
LIMIT=3 sh $C/predict_blind.sh . example.csv                       # example: first 3 scans
sh $C/predict_blind.sh . predictions.csv                           # all 50 scans, 1 to 3 minutes
sh $C/predict_blind.sh . val.csv data/gated/val                    # the same on the practice kit (there, give `data/gated/val` as third argument to every call: the default folder `data/blind_test` exists only in the blind package)
```
**If the heights look wrong, the program warns and stops** (exit code 5) without writing the file (`heights.py`): not in nm, inverted, mirrored, or trace and retrace swapped. If the scans are right all the same, put `CHECK=0` in front. The check reads the lines after the detector has answered and changes no prediction. On 100 new simulated scans (`heights_test.py`) it stopped no good one. Metres, micrometres and a mirrored or empty retrace are noticed in every scan; heights inverted, both channels mirrored or swapped only where steps are steep, in 28 of 100 scans, enough for a whole package written the same way but not for a single scan. Angstrom is noticed in 14 of 100 only.

A scan that cannot be read gets no row: it is named on screen and in `predictions.csv.failed.txt`. These steps were run from a clean copy, with a new environment, on validation scans without their labels.

Table: the kit's `score.py run` with `--detector detector:TipDetector` (folders `final_train`, `final_val`; baseline `base_*`), then `table.py`, `figure_scans.py` and `figure.py`. Training (GPU, 2.5 hours): `real_surfaces.py`, then `train.py`, starting from an earlier network that is not included. Training and the tests on new scans were run once.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Challenge, simulator, baseline, metrics: Mohtadin Hashemi (Auburn University), kit v1.0.
- Real surfaces: [afMLevel-data](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data), CC BY 4.0.
- Novak, Novak, Rumyantsev, Tech. Phys. Lett. 50 (8), 2024, doi 10.61011/TPL.2024.08.58910.19915; Santos et al., [arXiv 1506.03584](https://arxiv.org/abs/1506.03584), p. 17; Xu and Leng, Beilstein J. Nanotechnol. 15, 230 (2024), [doi 10.3762/bjnano.15.22](https://doi.org/10.3762/bjnano.15.22), figs. 11-13 (partly read); Gordon et al. 2019, [arXiv 1907.13401](https://arxiv.org/abs/1907.13401) (partly read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
