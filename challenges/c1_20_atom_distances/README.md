# 1.20 Measuring distances between atomic columns, to a few picometres

> **In one sentence:** can deep learning measure the van der Waals gap of In2Se3 better than Atomap? On simulated images it is steadier, but not free of a systematic error: our network finds the gap 3.4 pm too narrow, almost the same in every image (spread 1.4 pm). Atomap finds it 8.6 pm too wide with its default fit window; with a small window it is right on average (+0.6 pm) but spreads by 5.7 pm.
> What we add is the training images, not a better network: we draw crystals that all differ. Trained on them, the organisers' U-Net and ours follow five gaps from 239 to 299 pm equally well (wrong by 2.4 and 2.8 pm rms, a tie). Trained on one crystal, both stay near 269 pm, the gap of that crystal.

| | |
|---|---|
| Status | works on simulated images; **no real image tried**; our gap is 1 to 3 pm too narrow for a reason we do not know |
| Data | 1000 simulated HAADF images of one In2Se3 crystal from the organisers (150 kept for the test), 10 pm per pixel, 10-50 nm thick; 50 simulated by us: the same crystal again and 4 new ones |
| Checked by a microscopist of the team | blur, noise and line jitter of these images are typical at this scan size (picometres), probably because the microscope is close to its resolution limit. Our note: all our numbers depend on it, and the amounts were not compared with a real image |

![New crystals](new_crystals.png)
*Left: the new crystals with the smallest and the largest gap (0.73 nm wide; the sixth of ten images in order of blur). The red crosses miss the outer Se next to the gap: they go where it sits in the training crystal. Right: both networks trained on varied crystals follow the true gap; worst case, 5 pm too narrow at 239.*

## The problem
In2Se3 is a stack of five-layer packets, Se-In-Se-In-Se, 269 pm apart. Doping and strain change this gap by a few picometres.
Atomap fits one round spot per column. In a blurred image the bright indium pulls the fitted outer selenium inwards, and the gap looks too wide.

## What we did
1. **Fit all columns together** (`fit.py`, no training), the principle of StatSTEM and mpfit. A version tied to a repeating cell hides small pushes (it reports 43 % of 15 pm) and is not used.
2. **Train two U-Nets,** ours and the organisers' with their own script, each on two sets: the organisers' 700 images of one crystal, and images we draw of crystals that all differ (`varied.py`).
3. **Test on other gaps** (`cells.py`: physical multislice simulation, not our drawn spots) and on columns **pushed on purpose**. All methods share the same matching (0.5 Å) and distance code.

## Results
**Five simulated crystals.** Measured gap in pm, mean of 10 images. 269 is the organisers' crystal simulated again; the other four are new, with the other layers moved too, and are in no training set. Their gaps, four from a list of eight in `cells.py`, were picked before any measurement. They lie inside the range of our training (95 %: 211 to 327 pm); nothing is tested outside.

| True gap | 239 | 259 | 269 | 279 | 299 | rms error |
|---|---|---|---|---|---|---|
| **Our network, varied crystals** | 234 | 257 | 272 | 277 | 300 | **2.8** |
| **Organisers' network, varied crystals** | 235 | 257 | 272 | 277 | 300 | **2.4** |
| Our fit (no training) | 234 | 257 | 272 | 280 | 307 | 4.0 |
| Atomap from our columns, default window | 243 | 263 | 280 | 287 | 311 | 8.5 |
| Atomap from our columns, small window | 237 | 258 | 275 | 283 | 304 | 3.9 |
| Our network, one crystal | 261 | 269 | 269 | 270 | 279 | 14.7 |
| Organisers' network, one crystal | 264 | 270 | 269 | 269 | 278 | 16.3 |

**What decides is the training images, not the network.** 2.4 against 2.8 is a tie: the simulation itself has a noise of about 3 pm per crystal (limit 2). The organisers' network misses 1 % of the columns, ours none.

**Atomap depends on its window,** the part of the image around a column that it fits (share of the distance to the next column). Gap error on the organisers' 150 test images, pm:

| Atomap 0.4 (default) | Atomap 0.3 | Atomap 0.2 | Our network, varied |
|---|---|---|---|
| +8.5 +- 7.0 | +3.9 +- 5.9 | +0.6 +- 5.7 | -3.4 +- 1.4 |

So most of Atomap's shift comes from its default window; without the truth one cannot see which window is right. The scatter stays: single images are off by 5.7 pm rms with 0.2, by 3.7 with our network. The large errors come from blurred images; in the median image Atomap with 0.2 is closer (1.9 against 3.2 pm). Averaged over 10 images, with its mean shift subtracted, default Atomap is about as good as our network on the five crystals (3.1 against 2.6 pm). Fitting and subtracting the In first made it worse.

**All distances on these 150 images** (one crystal). Errors in pm, mean +- spread over the images.

| | Columns missed | Position (rms per axis) | Gap | In-plane (345) | Outer Se to In (221) | In to middle Se (255) |
|---|---|---|---|---|---|---|
| Atomap alone, one setting | 32 % | 8.5 | +4.9 +- 7.7 | +0.3 +- 0.9 | -1.2 +- 2.4 | +1.2 +- 1.7 |
| Atomap, default, from our columns | 0.3 % | 4.9 | +8.6 +- 7.3 | +0.1 +- 0.3 | -2.5 +- 2.1 | +0.5 +- 0.6 |
| Our fit | 0.3 % | 3.2 | -1.8 +- 6.3 | +0.1 +- 0.2 | +0.4 +- 2.2 | +0.4 +- 0.8 |
| **Our network, varied crystals** | **0.01 %** | **2.4** | **-3.4 +- 1.4** | +0.0 +- 0.2 | +1.0 +- 0.5 | +0.2 +- 0.3 |
| Our network, one crystal | 0.01 % | 1.0 | +0.0 +- 0.3 | -0.0 +- 0.1 | +0.0 +- 0.1 | -0.0 +- 0.1 |
| Organisers' network, one crystal | 0.10 % | 1.2 | +0.1 +- 0.3 | +0.0 +- 0.2 | +0.0 +- 0.1 | -0.0 +- 0.2 |

The last two rows look best only because they were trained on this crystal.

![Gap against blur](gap_test.png)
*One point per test image. Atomap's error (default window) grows with blur: +2.5, +8.9, +14.3 pm in the three thirds. Our network: -3.2, -3.3, -3.6 pm.*

**Pushed columns.** Share of a push that is reported (median of 96 columns, 100 % is right):

| Push | Atomap | Our fit | Our network, varied | Our network, one crystal | Organisers' network, one crystal |
|---|---|---|---|---|---|
| 15 pm | 98 % | 92 % | 96 % | 25 % | 18 % |
| 30 pm | 99 % | 93 % | 97 % | 31 % | 22 % |
| 60 pm | 100 % | 97 % (8 lost) | 97 % | 60 % (43 lost) | 21 % |

## Limits and open doubts
1. **The offset.** 3.4 pm too narrow on the organisers' images; 1.3 to 1.8 (uncertainty 0.7) on their crystal simulated again with 160 snapshots of the thermal vibration. So do not quote an absolute gap to better than 3 pm. The outer Se sit 1.6 and 1.8 pm too far out ([layer by layer](layers.png)). On images drawn with our own spots it is only 0.4 pm: a hint that these spots are too simple.
2. **Few vibration snapshots.** The five crystals have 8 each. With 10, the same crystal reads anything from -5.8 to +3.6 pm (spread 2.7), as large as the errors of single crystals (up to 5 pm): do not read a trend in them.
3. **No real image, no Bi2Te3.** One material, one simulator, 10 images per crystal, each network trained once.
4. **The pushed columns are drawn with our own spot shape,** which favours our fit and our network.
5. **StatSTEM and mpfit were not run.** Atomap with a small window was not tried on the pushed columns.

## Note between colleagues
Note of a colleague: I think using the SrTiO₃ [001] U-Net example was not read and used for the development of this solution. May need to integrate, especially to increase any accuracy within this solution. The full instruction from the challenge instructions state as an input, "The SrTiO₃ [001] U-Net example is a starting point for applying the approach to quintuple-layer materials such as In₂Se₃."

Answer: you are right. We had opened only the first part of the example. We have now trained it, unchanged, once on the organisers' 700 images and once on our varied crystals (tables above; first scores in `results/organisers_example.txt`). On varied crystals it works as well as our network; it adds no accuracy and does not explain the offset.

## How to run it
Our networks are in `weights/`, the new crystals and all positions found in them in `results/`. In this folder, on a CPU, no download:
```bash
python compare.py table gap      # the first table
python figure_crystals.py        # the first figure
python compare.py nets gap varied=weights/unet_varied.pt learned=weights/unet.pt    # finds the columns again, 3 minutes
```
The other steps, from the [organisers' data](https://drive.google.com/drive/folders/1wsxEU55OP1QJIsK5rneBGxkC72Rs1HbX) on, are in `scripts/` (start with `learn.sh`).
Atomap's window: `atomap_settings.py` (needs hyperspy and atomap). Not run again for this page: the training of our networks, our fits, the simulation. The organisers' U-Net weights are not included.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data and U-Net example: Young-Min Kim's group (Sungkyunkwan University), challenge 1.20; licence not known to us.
- Fitting all columns together: StatSTEM, [De Backer et al. 2016](https://doi.org/10.1016/j.ultramic.2016.08.018) (only the record opened); mpfit, [Mukherjee et al. 2020](https://arxiv.org/abs/1910.11948) (partly read).
- Networks do poorly on images unlike their training: [Wei et al. 2022](https://doi.org/10.1093/micmic/ozac043) (partly read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
