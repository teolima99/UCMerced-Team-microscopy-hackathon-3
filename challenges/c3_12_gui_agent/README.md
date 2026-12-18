# 3.12 A program that operates microscope GUIs from screenshots

> **In one sentence:** with screenshots, mouse and keyboard only, our program passes the kit's test on three simulated microscope GUIs with 0.86 at level 1 (docked panels) and 0.96 at level 2 (floating panels) on one new seed; a program that does nothing gets 0.07.

**Limits first.** (1) One seed, two layouts per GUI: 6 in all, not 12, because level 2 uses the same layouts with floating panels. On a layout of another seed one unread number cost four tasks. (2) The detector was trained on screens of these same simulators and the rules use their menus: it is **not** shown to work on any other software. (3) It does not learn the controls from the documentation, as the task asks: we wrote the panel names and the rules.

| | |
|---|---|
| Status | works on the kit's simulators; not tried on vendor software |
| Data | simulated: the kit's TEM 300 kV, TEM 200 kV and SEM; 468 practice screens made with the kit |
| Checked by a microscopist of the team | the TEM focus criterion: they would also take the weakest contrast of the carbon film as an estimate of zero defocus |
| Please check first | the SEM focus: we focus on the substrate, not on the balls (see "Not sure") |

## The problem
Many instruments have no other access than their screens. The kit mixes panels of vendor-like looks at random for every test. A solution must list the controls it sees (`parse_gui`: box, type, label) and carry out eight tasks, which the kit checks through the simulators' own interfaces. It may not use the page source, the DOM or a programming interface.

## What we did
A trained detector sees; written rules act. No language model is used.

1. **Seeing.** A Faster R-CNN (a standard object detector) finds the controls; OCR (text recognition) reads the labels.
2. **Reaching a panel.** The View menu opens it by name; its orange outline (docked) or title bar (floating) shows where it is.
3. **Using a control.** Numbers are typed where there is a field. Otherwise the program presses an arrow button once, reads what changed, and learns direction and step.
4. **Focus.** SEM: step the working distance, keep the sharpest image. TEM: step the defocus, take the centre of the valley where the film grain is weakest.
5. **Finding a feature.** It looks for tin balls or gold particles, moves the stage if there are none, and centres one.

## Results
**The kit's scored test**, seed 4242. A GUI's score is the mean over its tasks; 1 is perfect.

| | level 1 | level 2 |
|---|---|---|
| SEM | 0.93 | 0.93 |
| TEM 300 kV | 0.99 | 1.00 |
| TEM 200 kV | 0.66 | 0.94 |
| **Mean (the kit's score)** | **0.86** | **0.96** |
| Tasks passed, without `parse_gui` | 39 of 46 | 44 of 46 |
| `parse_gui` alone | 0.95 | 0.96 |
| Does nothing (seed 2026) | 0.07 | 0.07 |
| Our first version (seed 2027) | 0.68 | 0.42 (*) |

The last two rows ran on other seeds: not a paired comparison. (*) 0.36 as first run; its TEM 300 kV part had reached another simulator by mistake and was repeated.

![Parsed controls, focus loops, and the scored test per task](result.png)

*a) Controls found on a held-out screen. b), c) Focus loops of the scored test; dashed: focus chosen. d) Passed fraction per task.*

**Reading the screen**, practice layouts kept out of training (F1 of the boxes x (1 + type + label accuracy) / 3): 0.92 on 36 screens of level 1, 0.94 on 21 of level 2; OCR alone, every text called a button: 0.28 and 0.31. What is missing is mostly names: boxes 0.99 and types 1.00 at both levels, names 0.78 and 0.83. Windows are larger than the screen and cut some labels; on maximised screens 0.95 to 0.99 of the names are right. The level 1 screens were seen while improving the labels: 0.92 is slightly optimistic.

**What failed:** mainly TEM 200 kV at level 1, where a pop-up list covered the panels and blocked scrolling in one layout (five tasks); the other failures are in [NOTES.md](NOTES.md).

## How far to trust the numbers
- **The test was started twice.** The first start was stopped after 3.5 minutes for a fault in the folders; the second used the identical program ([NOTES.md](NOTES.md)).
- **The seed is used up.** After scoring we tried repairs on two of its layouts. They are not in this code; a repaired version needs a new seed.
- **One seed can vary a lot.** Failures come in groups: single layouts score 0.44 to 1.00 at level 1, 0.87 to 1.00 at level 2. The standard error is roughly 0.08 and 0.03: the difference between the levels is not established. On practice seed 2026 the same code gets only 0.74 on the SEM at level 1 (first version: 0.61): OCR missed the magnification in one layout and four tasks fell.
- **`find_feature` on the TEMs proves little.** A particle is in view from the start, so doing nothing passes. Our program passes 8 of 8, but centred a particle in only 5.
- **The TEM focus task can be passed without looking at the image, faster and closer than we do it.** The GUIs have a standard-focus button. Our first version only clicked it: in 9 of 12 tries the defocus went from 2003 to 3 nm, in 5 to 24 s; in the other 3 it did not find the button (logs in `runs/first_version`). The present loop takes 5 to 7 minutes and ends at 13 to 73 nm (7 of 8 tries; limit 300 nm). **Why we use the slower one:** the task asks to judge the contrast of the image. The button sets a stored value, which is right here only because the simulated sample lies 3 nm from it; on a real sample it need not be. The test does not tell the two apart.
- **The focus searches fit the test:** their first range just covers the offsets the kit publishes (2 µm TEM, 40 µm SEM); it widens if the best value is at its end.

## Not sure, please check
- **Page source read during development.** At run time the program gets only screenshots, and the instrument type and level that the kit passes to every solution. But its table of panel names comes from practice screens **and** the simulators' public layout file, which the kit does not mention (the same names stand in the View menu). Organisers: is it accepted?
- **TEM focus.** Minimum contrast needs a thin film and little astigmatism. It lies about 20 nm from true zero and is not the underfocus used for imaging. A microscopist of the team would use it too, as an estimate of zero defocus. Organisers: is zero defocus the focus you want?
- **SEM focus.** The balls are up to 8 µm high; the loop focuses on the substrate. Is this the right plane?
- **SEM "feature in view".** At the starting 5,000x the kit's check ignores clearly visible balls. Organisers: intended?
- **Safety.** Stage moves have no collision model; only the typed numbers are read again before "Go".

## How to run it
Linux, Python 3.11. Install the [kit](https://github.com/christophys/MLM3_Challenges) with EDMORE next to it as its README says, then `pip install torch torchvision opencv-python-headless rapidocr-onnxruntime` and `export MLM3=/path/to/MLM3_Challenges`.

- `sh run_scored.sh 1 2026`: the kit's test, level 1, seed 2026; results in `runs/`; 8 to 30 minutes per GUI. `GUIS=sem` in front runs one GUI; `do_nothing.py` as third argument runs the baseline.
- Weights (see Sources: to be decided before publication): `weights/detector_fp16.pt`, 83 MB, SHA-256 `3fea6ee7e102e2600fe5557048a4f43137b3e4ed7a8319b91311afcda8712914`.
- `collect.py` makes the practice screens, `detector.py` trains (39 minutes on a graphics card), `eval_parse.py` scores held-out screens, `figure.py` draws the figure: commands at the top of each file.

Run again from a clean copy in a new environment: the SEM at level 1 and the baseline, seed 2026 (`runs/practice_seed2026`). Not run again: seed 4242, training, held-out screens, figure. Kit 7043f1d, EDMORE 82263a1.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Kit and simulators: C. Koch, M. Kumar, M. Zhao and contributors, MLM3_Challenges and EDMORE (Apache-2.0).
- Related benchmark: [LabOSBench](https://arxiv.org/abs/2606.16802), Zou et al. 2026 ([NOTES.md](NOTES.md)). Minimum contrast: [globalsino.com/EM, page 4233](https://www.globalsino.com/EM/page4233.html).
- torchvision Faster R-CNN (code BSD-3-Clause), RapidOCR and Playwright (Apache-2.0). Starting weights of the detector: torchvision, trained on COCO (`DEFAULT`, `COCO_V1`).
- **Weights: to be decided before publication.** torchvision states no licence for its starting weights and leaves the check to the user. The [COCO terms](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm) put the annotations under CC BY 4.0, refer to Flickr's terms for the images, and say nothing about trained networks. So nothing read forbids or allows sharing `weights/detector_fp16.pt`. Without this file the program must be trained again: 468 screens (`collect.py`), then 39 minutes on a graphics card.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
