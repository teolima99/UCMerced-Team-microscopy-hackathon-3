# 1.17 Grain sizes in HfO2, HZO and ZrO2 films from AFM and dielectric images

> **In one sentence:** we outline the grains from the AFM height with a watershed and **detect no difference in grain size** between the three films. This is weak evidence: up to 7 nm is not excluded, and the method hardly notices a change of size (images enlarged by 20 %: measured size +3 %).
> The size itself is uncertain: about 33 nm with our filter, 43 or 53 nm with wider ones. We could not prove that the dielectric images improve the outlines.

| | |
|---|---|
| Status | partly solved: grains outlined, films compared, channels tested. Our trained network fails: a quarter of its outlines are hollows. No outlined grains exist for these films to check against |
| Data | real: 3 films x 3 fields of 500 nm, without labels; 7 labelled AFM images of another material; simulated films with known grains |
| Please check first | the outlines in the figure: is each bump one grain, and are the dark gaps between bumps really not grains? |

## The problem
Grain size influences which crystal phase these films take, and so whether they are ferroelectric. AFM leaves the film intact, but its blunt tip blurs the grooves between grains.

*Scanning dielectric microscopy* (SDM) records, with the height, an electrical signal (amplitude and phase) that depends on the local dielectric properties.

One pixel is 1.95 nm. **Missing from the files:** the error signal (we only simulated it) and the processing conditions (not compared).

## What we did
1. **Outlines: watershed** on the height. It grows a region from the top of each bump and draws a border where two regions meet.
2. **Tried, not better: a network** (two small U-Nets) that accepts any subset of channels. It learned only from simulated films with known boundaries, blunt tip, noise and leakage of height into SDM.
3. **Tests:** simulated films, and 7 real AFM pictures of perovskite films outlined by others (GrainBot, height only). Both methods were tuned on other simulated images.
4. **Size check:** we enlarged our real images by 10 and 20 % and asked whether the measured size follows.

We trained the networks twice; "a-b" gives both results. Sizes without hollows, hollow shares and the enlargement test are from one training.

## Results
![Grains and sizes](grains.png)
*Top: height. Middle: the same areas with the watershed outlines (centre of the third field of each film, a fixed position, not picked). Some bumps are cut in two, and the dark gaps are shared among the neighbours.
Bottom: the network outlines hollows as grains (red: centre lower than rim); share of grains below each size; measured growth when the image is enlarged.*

| Grain diameter, nm (+- standard error of 3 fields) | HfO2 | HZO | ZrO2 |
|---|---|---|---|
| **Watershed**, mean | 33.1 +- 0.7 | 32.9 +- 0.3 | 33.5 +- 0.5 |
| Watershed, 10 / 50 / 90 % of the grains below | 23 / 33 / 45 | 23 / 33 / 44 | 23 / 33 / 44 |
| Network without hollows, mean | 32.6 +- 1.3 | 30.8 +- 0.5 | 30.6 +- 0.4 |
| Network without hollows, 10 / 50 / 90 % | 25 / 32 / 41 | 24 / 30 / 39 | 23 / 30 / 39 |
| No outlines: radius where the height loses half its autocorrelation | 11.7 +- 0.4 | 11.1 +- 0.1 | 11.0 +- 0.6 |

**The watershed follows the bumps better but hardly sees a size change.** On images enlarged by 20 % its mean size grows by only 3 %, because its filter has a fixed width. Its equal sizes alone prove little.
The network follows (25 % for 20 %) and shows no clear difference either; nor does the autocorrelation, which needs no outlines. The 95 % intervals of the network reach 7 nm between HfO2 and the others, 2 nm between HZO and ZrO2.

**F1** is the share of grains recovered, counting missed and false ones (**1 is perfect**). A grain counts if its outline and the true one share more than half of their joint area.

| Test images | Watershed, height | Network, height | Network, height + SDM |
|---|---|---|---|
| 7 real images, 1/2 size (closest to our films if our grains are 33 nm) | **0.66** | 0.56-0.57 | - |
| 7 real images, 3/4 size (closest if they are 43 nm) | 0.56 | 0.56 | - |
| 7 real images, full size | 0.44 | **0.51-0.53** | - |
| 200 simulated films, same generator | 0.23 | 0.62-0.63 | **0.66-0.67** |
| 200 simulated films, other generator | 0.18 | 0.48-0.49 | **0.54-0.55** |

**Why the network fails on real films.** On our films 26 % of its outlines are hollows (23 % with SDM; watershed 0.1 %). Of the grains outlined by people on the 7 real images only 1-4 % are hollows, and there the network's hollows are right half as often as its other outlines (19-23 against 40-43 %).
The likely cause is our simulation, where 15-30 % of the true grains are hollows; the simulated scores then favour the network. On the labelled images (1/2 size) it also draws 1.5 to 2 times too many grains.

**Which channels help** (network; mostly simulation)

![Channels](channels.png)
*Top: SDM amplitude with the outlines from the height. Bottom: F1 for each set of channels, and on the 7 labelled images (dots).*

- **Height** is clearly the best single channel. Amplitude (F1 0.40-0.42), phase (0.39) and error signal (0.31-0.36) follow.
- **SDM** adds about 0.05 to height. This rests on our guess of how boundaries look in SDM: under 0.01 if they leave no line, 0.08 if the line is strong.
- **Real SDM does see the grains.** Grains from SDM alone agree with those from height: F1 0.36 (HfO2), 0.37-0.38 (HZO), 0.25-0.26 (ZrO2); chance is about 0.1. In a copy that keeps only a linear echo of the height, agreement fell to 0.07-0.11.
- **But SDM made the real result less repeatable.** Odd and even scan lines see the same grains with separate noise. They agree with F1 0.73 (watershed), 0.59-0.62 (network, height), 0.43-0.46 (with SDM).
- **Error signal:** no gain over height (simulated only). **Potential:** no repeatable signal.

## Limits and open doubts
1. **The absolute size depends on a setting we kept by eye.** A watershed with a filter of 14 pixels instead of 3 gives 52-54 nm. It scores higher on the labelled images (F1 0.67, 0.73, 0.75 at 1/2, 3/4 and full size) and follows an enlargement better (14 % for 20 %). **It passed the rule we had fixed before the test** (F1 of at least 0.66 at 1/2 size). We still rejected it, after looking at our films: in many places it puts several clearly separate bumps in one outline.
   Our filter of 3 errs the other way and cuts some bumps in two. One of 6 pixels gives 42-43 nm, with fewer cuts and some joined bumps. By eye the size lies between 33 and 43 nm. With each of the three filters the films come out equal (with the widest, up to 11 nm is not excluded). *Needed:* some grains outlined by an expert on these films.
2. **Single grains?** A microscopist of the team judges that at the scale given the outlined bumps are single grains; this is an opinion, not a measurement. Published HZO means include 7-9 nm and 27 nm; grains of 7-9 nm cannot be resolved here. *Look at:* film thickness, a TEM or SEM image of the same film.
3. **Dark gaps.** We take them as gaps, not low grains. If they are grains, the network is less wrong than we say. *Look at:* the red areas in the figure.
4. **Is the SDM contrast dielectric?** In a groove the tip faces more surface, which may also raise the amplitude. *Look at:* amplitude against tip-sample distance.
5. **Are HZO grains slightly larger than ZrO2?** SDM alone says so, by 2.2-2.7 nm; height does not. It is one of many comparisons, so we do not claim it. *Needed:* more fields.
6. **Unknown tip radius** (we assumed 5-45 nm). If it changed between films, sizes are not comparable.

**To declare.** The labelled images were scored again after we corrected our reading of their masks and limited the tuning to simulated grains of 12 nm or more; nothing was tuned on them.

## How to run it
Clone the [challenge data](https://github.com/yunseokAFM/Machine-Learning-for-Microscopy-Hackathon-3) into `ext/` at the top of the repository, and GrainBot anywhere. Python with numpy, scipy, scikit-image, torch, matplotlib, pillow. Then, in this folder:
```
GRAINBOT=/path/to/GrainBot-V2 bash run.sh
```
About 15 minutes of GPU for the training, then over half an hour on 4 CPU threads. Results go to `outputs/c1_17`, the figures to this folder. `hollows.py` (3 minutes) and `figure.py` were run again on the saved networks and outlines.
The whole script has not yet been seen to finish as one call. Training stops after a fixed time, so networks never repeat exactly.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: Yunseok Kim group, Sungkyunkwan University (link above); no licence stated.
- Labelled images: [GrainBot-V2](https://github.com/yalan-z/GrainBot-V2), [Zhang et al. 2026](https://doi.org/10.1016/j.matt.2025.102626). No licence file, so none of its images are copied here.
- Published HZO grain sizes: [Kim et al. 2020](https://doi.org/10.1186/s11671-020-03301-4); [Lombardo et al. 2021](https://doi.org/10.1063/5.0057782) (abstract only).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
