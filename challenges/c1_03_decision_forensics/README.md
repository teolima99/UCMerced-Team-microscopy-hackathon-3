# 1.3 What is the language model looking for when it picks the next spot?

> **In one sentence:** in two GPT records of three "stay near an earlier pick" explains part of the choices, but most stay unexplained. A rule on one number guesses the next pick among 20 patches right in **33, 15 and 36 %** of the cases;
> our model with weights is no better (15, 18 and 38 %; pure chance: 5 %). Seen only after the fact, in one record: its picks sit on the domain walls of the sample.

| | |
|---|---|
| Status | partly solved: a simple preference found in two GPT records of three; the domain walls describe the first record and do not help to predict it |
| Data | one real AFM image (amplitude channel), 3 recorded GPT runs and 7 simulated runs with hidden goals, 100 steps each, from the organisers |
| Please check first | the blue lines of the first figure: are they domain walls (the phase flips by 180 degrees), and what are the fine stripes inside the domains? |

## The problem
At each step a chooser (GPT, or a simulated program) sees 20 small patches of an AFM image (20 x 20 pixels) and picks one as the next place to measure. We must find a readable rule for its choices, say what it means, and test it on choices it has not seen.

## What we did
1. Found where each patch sits in the image (all 20,000 matched exactly).
2. Described each patch by 12 numbers, compared only within the 20 patches of the step: its grey values (level, roughness = standard deviation, gradient, curvature), its relation to earlier picks (distance, likeness), its place in the list and in the image.
3. Fitted a *conditional logit* per run: each number gets a weight, and a higher weighted sum means a higher chance of being picked.
4. Measured the distance of the picks to the domain walls.

## Results
### What the picks look like on the sample
The header of the AFM file says "PFM Mode": a voltage on the tip shakes the surface. GPT saw the amplitude of this motion. Its phase has two levels 180 degrees apart, as in a ferroelectric with domains of opposite polarisation. Between them lies a domain wall, a dark line where the amplitude is about 3.5 times lower.

![Picks on the image](map.png)
*All 100 picks of each GPT record; blue: domain walls, from the phase. Yellow: forecast right by the one-number rule below. 1 px = 20 nm.*

| Mean distance to a wall (px) | Picked | Offered | Random choice among the offered, 95 % | Weight of the wall distance* |
|---|---|---|---|---|
| gpt0 | **2.9** | 8.9 | 7.4-10.5 | -1.4 (-1.8 to -1.0) |
| gpt1 | 11.5 | 8.9 | 7.3-10.6 | 0.2 (0.0 to 0.3) |
| gpt2 | **15.4** | 8.2 | 6.7-9.8 | 0.2 (0.1 to 0.4) |

*\* In one fit with the distance to earlier picks, roughness and gradient; 95 % interval.*

- **gpt0 goes to the walls:** 81 % of its picks lie within 5 px of one, 44 % of the offered patches do. It is so in the first 20 steps already (3.1 against 9.2 px) and in the 23 picks that open a new place, more than 20 px from every earlier one (4.1 against 9.8 px).
- **gpt2 goes inside the domains**, gpt1 a little; roughness and gradient explain most of this.
- **Seen after the fact, not blind.** We thought of the walls with all picks before us; only a new record can confirm it. The way of drawing the walls does not matter: with ten variants, six of them from a separate program (`walls_check.py`), gpt0 picks at 2.4 to 3.5 px, and 7.8 to 9.7 px are offered.
- **It does not help to forecast gpt0.** "Nearest to an earlier pick", fixed as the rule, is right in 38 % of steps 21-100; with the wall added 33 %, the wall alone 13 %: nearly half of the offered patches are beside a wall.
- *Possible reading:* gpt0 looks for boundaries, or simply for a dark line.

### Can the next pick be predicted?
**The test goes forward in time.** Before each step from 21 to 100 everything is learned again from the earlier steps only, then the next pick is predicted.

Share guessed right, 80 steps per run (**higher is better, chance 5 %**), with 95 % interval. "Single rule": take the patch with the largest (or smallest) value of one number, also learned from the past.

| Run | Our model | Best single rule | Main preference found |
|---|---|---|---|
| gpt0 | 15 % (8-24) | **33 % (22-44)** | close to an earlier pick |
| gpt1 | 18 % (9-28) | 15 % (8-24) | low gradient (smooth); weak |
| gpt2 | 38 % (28-49) | 36 % (26-48) | close to an earlier pick; low roughness |
| simulated 0 | 90 % | **99 %** | the highest level |
| simulated 1 | 90 % | **99 %** | the lowest level |
| simulated 2 | **94 %** | 83 % | the smoothest patch |
| simulated 3 | **40 %** | 20 % | rough, similar to earlier picks |
| simulated 4 | 41 % | 31 % | close and similar to earlier picks, high level and gradient |
| simulated 5 | 50 % | 46 % | close and similar to earlier picks, high curvature |
| simulated 6 | **46 %** | 26 % | close and similar to earlier picks, high curvature, low roughness |

Bold: better by more than the 95 % interval of the difference on the same steps.

**What it says**
- As a formula: reward = -`d_min` for gpt0; reward = -1.2 `d_min` - 1.7 `rough` + 1.1 `curv` + 0.3 `img_r` for gpt2 (in standard deviations within the step; the last term may be zero). gpt1: only a weak taste for smooth patches, not stable (rule 23 % in steps 21-60, 8 % in steps 61-100).
- **For GPT the weighted model is not worth its complexity:** for gpt0 it is clearly worse than the rule (by 17.5 points, interval 6 to 29), for gpt1 and gpt2 we see no difference. It does help in three simulated runs (2, 3 and 6).

![Results](figure.png)
*A: accuracy forward in time; the open diamonds also learn from later choices and are not our result. B: weights for the GPT runs, fitted on all 100 steps; right of zero means "prefers more of it". `d_prev`, `d_min`: distance to the last and to the nearest earlier pick; `sim_best`: likeness to the brightest earlier pick;
`list_idx`: place in the list. C-E: rank our model gave to the patch really picked; a tall bar at 1 is good.*

## Why we believe it
- The start of the test at step 21 was fixed before we saw any forward result.
- **Known truth.** We made four artificial choosers with goals we had written ourselves (`synth_check.py`). Three were recovered and predicted almost as well as by the true rule (60, 44, 95 % against 62, 46, 100 %); the fourth, a faint one, is too weak to be seen.
- **Position in the list** alone predicts nothing for the GPT runs (5-8 %).
- **Not checked:** the hidden goals of the simulated runs; we have no answer key.

## Limits and open doubts
1. **Few past choices.** Early predictions learn from only 20 steps, but the model does not improve later in the runs (15, 18 and 33 % in steps 61-100).
2. **The GPT runs do not agree with each other.** gpt0 and gpt1 saw the same 100 sets of patches and picked the same patch in 1 step of 100 (chance gives 5); gpt2 saw other sets. *Question for the organisers:* were the three prompts the same?
3. **Only what we listed can be found.** The walls were missing from our list at first; other goals may still be. Even the better of the two methods misses 62 to 82 % of the choices.
4. One image, 100 steps per run. The intervals treat the steps as independent.
5. **Roughness, gradient and curvature.** A microscopist of the team confirms that they are descriptors of the surface: high roughness means many relatively high and low areas, the gradient is the slope of the height, the curvature how the features change in angle. This is said of heights. Here they are computed on the piezoresponse amplitude, so they describe the domains and not the height.

## How to run it
`pip install numpy scipy matplotlib igor2 gdown`. Download the organisers' Drive folder (its address is in `llm_decision_making.ipynb` of the [kit](https://github.com/KalininGroup/2026_ML_for_Microscopy), folder "1.3_Decision-Making Forensics") into `data/1.3/raw/`. Then, in this folder:
```bash
python prep_image.py ../../data/1.3/raw/scan_main_0000.ibw ../../data/1.3/image.npy
python locate.py ../../data/1.3          # positions of the patches, 1 s
python run.py ../../data/1.3             # forward test, 6 to 8 minutes; writes results.json
python synth_check.py ../../data/1.3     # artificial choosers
python make_figure.py ../../data/1.3 figure.png
python walls.py ../../data/1.3           # distance to the walls, 10 s; writes walls.json and map.png
python walls_check.py ../../data/1.3     # the walls found in other ways, 10 s
```
Run again from a clean copy of this folder, except the first. Our `results.json` and `walls.json` are in this folder.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data and kit: Kamyar Barakati (University of Tennessee), challenge 1.3. The licence of the image, shown in the first figure, is not known to us.
- The same model of choice applied to language models: [Yamin et al. 2026](https://arxiv.org/abs/2605.08556) (method section read).
- Writing an expert's goals as explicit rewards in microscopy: [Barakati et al. 2025](https://arxiv.org/abs/2502.18522) (abstract only read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
