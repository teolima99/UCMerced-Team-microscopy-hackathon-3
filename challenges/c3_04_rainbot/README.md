# 3.4 RAINBOT: read the colour right, then match it in few trials

> **In one sentence:** can a phone camera guide a robot that mixes dyes to a target colour? Our light filter scores 5.6 against 8.0 for the organisers' starter (low is good; public photos, computer-made new light, colours not seen before). **But most of that gain is naming spoiled wells that a program painted; on the real photos, with a colour it has not seen, this alarm is nearly always false: 190 times wrong, 13 right.** The filter is not uploaded yet, so there is no official score. In our own simulation, data of past runs bring the search close to the best recipe in 1 or 2 trials, also with a plain Gaussian process (a standard smooth fit).

| | |
|---|---|
| Status | filter ready, **not uploaded**; planner tested on recorded readings and in our simulation, **not on the organisers' digital twin or robot** |
| Data | real: 435 public photos, three runs of 21 to 24 recipes, three 24-hour recordings ([organisers' repository](https://github.com/souhilsid/SDL-Filter-Challenge)) |
| Please check first | are the liquids clear dyes, or paint with particles that scatter light? The sources disagree, our data fit both. A microscopist of our team advises to assume clear dyes; a laser pointer through a well would settle it |

![Plates before and after the filter, and false alarms](plates.png)
*Real photos, network that never saw the colour. The trial photo is the one with the most false alarms (6). The wells below are clean or carry the text of the camera app; the bright arc is the lamp. Photos: organisers' repository.*

## The problem
A robot mixes red, yellow, blue and water in ten parts, at most five of each: 146 recipes. A phone photographs the plate and a program picks the next recipe. In the organisers' three runs the target recipe, made again, read 3.5 to 5 units away from the target (unit ΔE00, the standard colour difference: 1 is hardly visible, 3 is clear side by side).

## What we did
1. **Read the light on the white plastic between the wells.** The plastic also takes the colour of the wells around it, so we subtract 20 % of their mean colour.
2. **Divide by the light**, channel by channel, and remove a gentle slope across the plate.
3. **Name spoiled wells** (hand, glare, shadow, pipette tip) with a small network trained on spoils that we painted.
4. **Predict the colour of a recipe:** each part of dye removes a fixed fraction of the light (Beer-Lambert), then a 3x3 matrix mixes the bands as a camera does.
5. **Choose the next recipe** with eight such models that all fit the readings so far.

## Results
**Filter.** Organisers' scoring code on their public photos. **The new light and the spoils are not real:** their code adds them by computer (mean of five draws).

| | Match: same recipe made again | Stable: same liquid later | Spoiled wells found (F1, 1 is perfect) | **Score** |
|---|---|---|---|---|
| camera as it is | 6.5 | 11.4 | 0 | 14.2 |
| organisers' starter | 3.9 | 4.3 | 0 (names none) | 8.0 |
| **ours, colour never seen** | **3.1** | **4.3** | **0.84** | **5.6** (sd 0.7) |
| ours, the file to upload | 3.0 | 4.2 | 0.97 | 5.2 (sd 0.6) |

Low is good, except for F1. **The fair row is "colour never seen"**: the file to upload was built from these same photos. Of the 2.4 points gained on the starter, 1.7 come from naming spoiled wells and 0.7 from better colour. Stable does not improve. On the photos without new light: 5.9 against 7.2.

**The alarm on real photos** (`false_alarms.py`, all 435, untouched). Only 16 wells are really spoiled, all under the hand of one photo: 13 were found. Of the 190 false alarms, 47 are orange paint that had settled, which the organisers leave out too. Of the other 143 we looked at 48, drawn at random: 38 clean wells, 6 with the camera app's text, 3 with remains of paint, 1 beside the hand. In **5 of 69 trials the well just filled was called spoiled in every photo**. We kept the network, because the leaderboard adds spoils like the painted ones. The file to upload has seen these colours and is wrong only twice here (9 right); on a new colour expect the first numbers.

**Our score is not the leaderboard's**, which uses other photos of the same plates. There the organisers report 9.8 for their starter; we get 8.0 (7.1 to 8.8 over the five draws). So our 5.6 may also be higher there.

**Match rests on three wells**, one per colour: green 2.7 (1.9 to 3.4 over the draws; starter 4.4), orange 2.7 (2.0 to 3.8; 3.7), blue 4.0 (1.8 to 7.2; 3.5). **Blue does not improve.**

![Three panels](result.png)
*Left: thin lines are the spread over five light draws. Middle: how well each law predicts a run it has never seen. Right: dashed, with past runs.*

**Recipes, real readings.** From the colour of a recipe in one run we ranked the recipes of another run; the model had seen neither. The right one came first in 26 of 43 cases (13 different recipes), 16 of 43 without the mixing law. This is not a live search: we rank 21 to 24 finished recipes, not 146.

**Recipes, our simulation.** Median number of trials to come within 2 ΔE00 of the best recipe (72 searches, 24 trials each). Our planner assumes the first law, not the second.

| Search | Our law | Scattering dyes (Kubelka-Munk) | Same, drifting light |
|---|---|---|---|
| neighbours of the best so far (random: over 24) | 15 | 14 | 14 |
| organisers' published scheme, **our reconstruction** | 11 | 12 | 13 |
| Gaussian process on the colour | 8.5 | 10 | 10 |
| the same, started with our four recipes | 8 | 8 | 9 |
| **ours, nothing known** | **6** | **6** | **6** |
| Gaussian process on the colour, past runs | 1 | 2 | 2 |
| ours, past runs | 1 | 1 | 1 |

**Part of our lead is the start:** four chosen recipes (each dye with water, then all three), against six spread points. Given the same start, ours stays faster in 50 to 56 of the 72 searches and slower in 3 to 10 (`results/search_same_start.json`).

Ours succeeded in 97 to 100 % of the searches, the rebuilt scheme in 81 to 88 % (the original may do better).

## Physical meaning
- Adding red to blue makes the red channel *brighter*, which plain absorption cannot do. Either the camera mixes its bands (our matrix) or the red dye scatters light.
- **The data cannot tell these two apart.** Median error on a run never seen: 3.5 with the matrix, 3.7 with scattering, 5.4 to 7.8 with absorption alone.

## Why we believe it
- Filter: glow, plate pattern and network were made again without the tested colour. Our choice of the steps did see all photos.
- The upload file ran with the organisers' exact library versions, under 1 s per photo (limit 10 s).

## Limits and open doubts
1. **Digital twin not used.** It is not public. Our simulation starts from the same real readings, so it is not an independent test.
2. **Dye or paint?** The preprint says food colorants, the data page says paint that settles. A colleague advises to assume clear dyes. A laser pointer would tell.
3. **Match includes real changes:** fresh liquid settles, and the last blue well had been used before.
4. **Saturated red.** Orange reads 255 in the red channel, so different oranges look alike.
5. **False alarms** on new colours (first picture). `live.py` therefore asks for at most two photos of a well, then the person decides. A real spoil that the person misses would be used.

## How to run it
```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge && export RAINBOT_KIT=$PWD/SDL-Filter-Challenge
pip install numpy scipy pillow matplotlib torch
python calibrate.py && python train_flags.py 4 && bash build_zip.sh   # makes submission/rainbot_filter.zip
python evaluate_filter.py 4                                           # first table, about 15 minutes on 4 cores
python mixing.py && python search.py replay
python search.py simulate 4 && python search.py other_law 4 && python figure.py
python search.py same_start 4  # the Gaussian processes with our first four recipes
python false_alarms.py         # the alarm on the real photos, first picture, 2 minutes
python test_live.py            # offline test of the live program, after false_alarms.py
python live.py 90 170 11       # live run: proposes a recipe, you type the reading
```
`live.py` sends nothing to the robot; a person approves each recipe. It stops after 24 filled wells, spoiled ones included, or at the first reading within 2 ΔE00 of the target. After a wrong answer, start it again and repeat the answers: the proposals are the same. It was only tried offline: with typed readings, and with the real photos of the five trials above.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Photos, starter, scoring: organisers' repository, **no licence file**; not copied here, except the few shown in `plates.png`. `results/readings.json` holds 88 colours read from their photos.
- Robot and search scheme: [RAINBOT preprint, 2026](https://arxiv.org/abs/2607.20662).
- Modelling the colour and not the distance: [Astudillo and Frazier 2019](https://arxiv.org/abs/1906.01537).
- Beer's law in camera images: [Soda and Bakker 2019](https://doi.org/10.1021/acssensors.9b01802).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
