# 1.8 Which segmentation is best, when nobody has drawn the right answer?

> **In one sentence:** given three automatic segmentations of the same SEM image, can a program pick the best and point to the errors without the right answer? On 169 ion-milling images it picks the best one in 66 % of the cases; choosing the one that agrees most with the others gives 54 %.
> Always taking the program that was best on earlier images gives 62 %, so the real gain is in avoiding poor choices: 12 of 169, against 22 to 30 for the simple rules.
> The map of doubt finds 96 % of the wrong area in 2 % of the pixels, **but only if all images are put in one list**. With 2 % of *each* image it finds 76 %, and in the bad segmentations 36 %.

| | |
|---|---|
| Status | Partly solved: **one of the three data sets** (the 2D FIB-SEM images). The other two, cryo-ET vesicles and placenta CT, arrived late and are not analysed |
| Data | Real: 169 SEM images of lamella milling, 4 segmentations each, [Zenodo 24786597](https://zenodo.org/records/24786597) (CC BY 4.0) |
| Checked by a microscopist of the team | asked whether the "predicted chance of error" maps below mark the places to check first: yes, they match. This is an opinion on the figure; the measured shares are under "Where is it wrong?" |

## The problem
Checking a segmentation takes an expert much longer than making it. Each image of this data set has four candidates in shuffled order: three automatic ones and one *proofread*, that is, corrected by a person.
In real use nobody has corrected anything. So our main test ranks only the three automatic candidates, and the proofread one serves as the truth.

## What we did
1. For each candidate we measure 16 simple things, for example: does it agree with the others; do its borders lie on real edges of the image; does it have fragments or holes; does the grey level fit the class?
2. Boosted decision trees learn to predict the quality from these numbers. Quality is the overlap with the proofread version (IoU, 1 = identical).
3. The images come in seven batches. The trees learn on six and are tested on the seventh, seven times.
4. A second set of trees gives a **map of doubt**: a chance of error at every pixel, again without the proofread candidate in the evidence.

## Results
**Ranking the three automatic candidates**, batch left out. The proofread version is not shown to the method:

| Method | Best one first | Worst one last | Overlap of the chosen one, mean | ... in the worst 5 % of images |
|---|---|---|---|---|
| Chance (one random draw) | 37 % | 35 % | 0.939 | 0.786 |
| Mean agreement with the other two, no training | 54 % | **88 %** | 0.946 | 0.724 |
| Overlap with the majority vote, no training | 54 % | 66 % | 0.951 | 0.828 |
| Always the program that was best most often on the other batches | 62 % | 58 % | 0.944 | 0.712 |
| **Trees on all 16 measures** | **66 %** | 86 % | **0.963** | **0.864** |

- **Finding the best one more often is not proven:** 11 points more than agreement (95 % interval -2 to 25), 4 more than "always the same program" (-10 to 18). That rule must know which program made which candidate; here the names are hidden.
- **Fewer poor choices is the supported result.** A choice with overlap under 0.9 happens in 12 of 169 images; with the majority vote it is 22, with agreement 26, with the same program 30. The mean overlap is better by 0.012 to 0.020.
- **This gain comes from few images.** Against agreement its interval is 0.002 to 0.038, and without the three places that help most 0.003 is left. In one of our five splits by place it touches zero.
- On a new kind of image, start from agreement: it needs no training.

If a corrected version is among the candidates, an easier task, the trees put it first in 89 % of the cases ([NOTES.md](NOTES.md)).

**Where is it wrong?** Share of the wrong area found when the pixels of all 507 segmentations are put in **one list** and a person opens the most doubtful ones first:

| Order of looking | after 1 % of the area | 2 % | 5 % |
|---|---|---|---|
| Nearest to a border | 38 % | 51 % | 70 % |
| Where they disagree, then nearest to a border | 84 % | 94 % | 98 % |
| **Learned map** | **89 %** | **96 %** | **99 %** |

The simple rule in the second row needs no training and is almost as good. The map adds a usable number: where it says 43 %, 42 % of the pixels are really wrong.

![Maps of doubt](maps.png)
*Three test images, from typical to among the worst. The last two columns should match: our predicted chance of error (black 0, yellow 1) and the pixels that are really wrong.*

**How to use the map.** In one list the bad images get more attention than the good ones. The same share of every image works much worse:

| Wrong area found | 2 % of all, one list | 2 % of each image | 5 % of each image |
|---|---|---|---|
| All 507 segmentations | 96 % | 76 % | 91 % |
| The 17 with more than 2 % wrong | 97 % | 36 % | 74 % |
| A perfect map (all / the 17) | 100 / 100 % | 81 / 39 % | 93 / 78 % |

The last row shows why: an image with 10 % wrong cannot be covered by 2 %.

![Two ways to spend the same effort](budget.png)
*Not typical cases but the bad ones: above the middle one, below the worst of the 17. Red: really wrong. Yellow: what a person is told to open.*

**What to review first:** images in order of predicted quality; in each, every pixel above **one level of doubt, the same for all images** (here a chance of error of 1.3 %, the level that opens 2 % of the whole pile). Opening the worst fifth of the candidates by predicted quality finds 94 % of the poor ones (81 of 507); by agreement, 86 %.

**What this costs.** In a typical image a person looks at about 25,000 of 1.6 million pixels; in a bad one at 120,000 on average and up to 200,000 (13 %), of which two thirds are really wrong. In two of the 17 bad ones only 70 % of the wrong area is found. Setting the level needs no right answer; set on six batches and used on the seventh, it works the same (2.0 % opened, 97 % found).

## Why we believe it
- The tested batch was never used for learning. The numbers of the map and of the choices were counted a second time on other pixels (`second_check.py`): 97, 77 and 36 % instead of 96, 76 and 36 %.
- **Repeated places.** The batches are not independent: the 169 images show only 64 to 81 places (found by matching the surroundings), and three images in four show a place that is also in another batch. With whole places left out the result stands: best one first 65 to 69 %, 11 to 13 poor choices, map 95 to 96 % in one list and 75 % in each image. All intervals on this page count places, not images.
- File names, metadata and the related record that the authors forbid (Zenodo 21804785) were never used.

## Limits and open doubts
1. **The proofread version defines "right".** It scores 1 by construction. If the person started from one of the automatic candidates, that one looks better than it is (one program is the best in 62 % of the images). *Question for the authors:* which one was the starting point?
2. **In 16 % of the wrong area all three automatic versions make the same mistake.** Agreement can never show these; the learned map finds 95 % of them in 5 % of the area where all agree (nearest to a border: 88 %).
3. **It needs labelled batches of the same kind of image.** Another instrument or sample was not tried.
4. **Not done: the cryo-ET vesicles** ([24830753](https://zenodo.org/records/24830753), 47 volumes, 5 annotated) **and the placenta CT** ([24831145](https://zenodo.org/records/24831145), 20 volumes, 2 annotated). They arrived late; no tomogram was ranked. The 169 images the organisers keep for testing are not done either.

## How to run it
Download the files of the Zenodo record. Put `labels.csv` and `key.csv` in `data/1.8/`, unpack `data.zip` in `data/1.8/x/`, and create `outputs/1.8/`. Python with NumPy, SciPy, scikit-learn, OpenCV, tifffile, Matplotlib. In this folder (the number is how many processes to use):
```bash
python features.py 10     # the 16 measures
python rank.py            # ranking with the corrected version among the four; 1.5 to 3 minutes
python no_proofread.py 2  # ranking without a corrected version among the candidates; 2 to 4 minutes, the main table
python ablation.py        # groups of measures removed one at a time
python maps.py 10         # maps of doubt, table and figure (written to outputs/1.8/maps.png)
python budget.py 2        # one list against equal shares, repeated places, second figure; 5 minutes
python second_check.py    # the same numbers on other pixels, poor choices, cost; 20 minutes
```
Their output is in `results/`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: Michele Darrow, Mark Basham, Angus Kirkland (Rosalind Franklin Institute), challenge 1.8.
- Similar work (Qiu et al. 2025, Arbelle et al. 2019): [NOTES.md](NOTES.md).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
