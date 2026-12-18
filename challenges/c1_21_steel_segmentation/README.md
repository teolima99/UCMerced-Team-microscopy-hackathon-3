# 1.21 Can an AI agent improve the segmentation of dual-phase steel?

> **In one sentence:** only half of the comparison is done. An agent driven by a single large language model (B2) raised the score of a plain U-Net (B0) on two sets of validation images (mean IoU + 0.010 and + 0.021); the 7 test images neither confirm nor refute so small a gain (0.887 and 0.886). The researcher (B1) and the agent that chooses among models (B3) were not run, so **agent and researcher are not compared**.

| | |
|---|---|
| Status | Partly solved: baseline (B0) and single-model agent (B2) done; researcher-led branch (B1) and multi-model branch (B3) not run |
| Data | Real: 171 SEM images of DP800 steel with hand-made masks, [Zenodo 11224127](https://zenodo.org/records/11224127), CC BY 4.0 |
| Please check first | Who drew the two masks of the same field (training images 49/55, 24/28, 47/52): one person twice, or two people? They agree less with each other than with our model |
| Checked by a microscopist of the team | this field has some grey area, and two different people could draw it differently. This does not say who drew these masks |

## The problem
DP800 steel is a mixture of hard martensite and soft ferrite. The area fraction of martensite largely sets its strength, but in SEM images both phases are similar greys.
The challenge asks for phase maps and fractions, and whether an AI agent can do the model design. It compares a common baseline (B0), a researcher (B1), an agent with one language model (B2) and one that chooses among several (B3).

## What we did
1. **Split by field.** We searched for images that show the same area and kept them together. 144 images train, 20 validate, and the data authors' 7 images test.
2. **B0:** a plain U-Net, the common network for segmentation, trained from zero.
3. **B2:** a single large language model Claude Opus 5.5 read the literature, proposed changes, ran them and chose on the validation images. It wrote each reason and expected effect before the result: `agent_log.md`.
4. **Test images** were scored only after the final choice. Nothing was changed afterwards.

One change at a time (encoder pretrained on micrographs, Dice loss, stronger augmentation) gave at most + 0.002, inside the noise between training runs. Encoder and augmentation together, averaged over flips and turns, gave + 0.010: this is B2.
The plain U-Net with the same augmentation and averaging gained only + 0.002.

## Results
IoU is the overlap of predicted and labelled area: 1 is perfect. Mean IoU averages the two phases. Fraction error is the mean absolute error per image of the martensite fraction, in percentage points.

| Mean of single runs | Validation mean IoU | Test mean IoU | Test martensite IoU | Test fraction error |
|---|---|---|---|---|
| One grey threshold per image | 0.671 | 0.703 | 0.581 | 6.6 |
| B0: plain U-Net, 3 runs | 0.856 | 0.887 | 0.845 | 1.5 |
| **B2: agent's choice, 3 runs** | **0.866** | **0.886** | **0.842** | **1.3** |
| nnU-Net on our split, 1 run | 0.864 | 0.883 | 0.839 | 1.5 |
| nnU-Net of the data authors, their saved maps | - | 0.880 | 0.835 | 1.6 |

On the test, B2 minus B0 is - 0.001 (95 % interval over images: - 0.016 to + 0.009). The gain looked for, + 0.010, is smaller than the width of this interval: seven images can hardly show it, and they do not prove that it is absent. B2 is level with nnU-Net, the usual standard.

![Phase maps of three test images](figure.png)
*Worst, middle and best test image of B2. Last column: martensite added (red) or missed (blue). Most errors are thin lines along the boundaries; in image 25 whole regions differ.*

**The labels disagree more than the models.** Twelve pairs of training images show the same field, each with its own mask. We trained without these 23 images and compared on the same pixels:

| | Martensite IoU | Fraction differs by |
|---|---|---|
| Mask against mask | 0.74 | 3.1 points |
| B2 against one mask, the other | 0.80, 0.78 | 2.9, 3.4 points |
| B2 on one image against B2 on the other | 0.89 | 0.9 points |

**Physical meaning.** On one field the model repeats the fraction within about 1 point, two hand labellings within about 3. One image covers only 16 x 16 µm, and the labelled fraction of the 7 test fields runs from 17 to 47 %: the choice of field matters far more than the model.

**Cost of B2:** 1.5 GPU hours (RTX PRO 6000, nnU-Net included), about 65 calls to the language model, 60 000 tokens written, 2 h 15 min in all, no human design time. A coordinating agent, also a language model, gave three instructions, among them to stop the search.

## Why we believe it
- The validation gain holds on a second split with 20 other images (+ 0.021), so it is not luck of one split. But the choice was made on validation images, and only a larger test could confirm it.
- No overlap above about 5 % of an image was found between test and other images.
- Leftover misalignment does not explain the 0.74: B2 compared with itself across the same pairs reaches 0.89.
- The agent was wrong twice and corrected it in the log: it took the noise between runs as about ten times too small, and called the first plateau the limit of the labels.

## Limits and open doubts
- **Two masks of one field:** one person twice, or two people? Same state of the specimen? It decides what the 0.74 means. Look at images 49/55, 24/28, 47/52. A microscopist of the team says that there is some grey area in this field and that two different people could draw it differently. Our reading: two people are a possible explanation of the 0.74, but who drew the masks stays open.
- **Large smooth grey areas:** martensite or ferrite? Look at test image 25 and say whether the label or the model is right.
- **Bias:** on the held-out pairs B2 finds 1 to 3 points less martensite than the labels, on the test 1 point more. We do not know why.
- **Polishing particles** can look like martensite, as the data authors write. We did not count them.
- **Specimens:** the files do not say which image comes from which specimen. Training and validation may share some, so a new steel would probably score lower.
- **Pretraining:** we did not check whether the encoder had seen images like these.
- **Organisers' package:** it has 170 pairs, split 143/20/7. We did not have it, so our split differs and we do not know which pair they dropped. We ignore damage (0.4 % of the pixels) and assume that this is their "ignore" label.
- **nnU-Net** ran 100 epochs instead of the standard 1000, with one interruption.
- **B1 and B3 are missing.** They need the same split, metrics, papers and 1.5 GPU hours. B1: a researcher who has not read `agent_log.md`, logging the time spent. B3: the loop of B2 with a different model for reading, coding and judging images, logging tokens and time. A fair verdict needs new test images.

## How to run it
From `nnU_Net.zip` inside the Zenodo archive, copy `data/training` and `data/testing` to `data/1.21/pairs`, and `results/png_inference_results/nn_results_VSDBGAN` to `data/1.21/authors_nnunet`.
Install `torch`, `segmentation-models-pytorch`, `scikit-image`, `matplotlib`, `nnunetv2`. One training takes about 5 minutes with two or three at a time on the GPU above.
```
python make_split.py && python threshold.py val
bash job.sh B0:0 B0:1 B0:2 P4_both_tta:0 P4_both_tta:1 P4_both_tta:2 | python collect.py
python predict_test.py B0:0,1,2 P4_both_tta:0,1,2 > masks.txt && python report.py masks.txt B0 P4_both_tta
```
Out come `runs.jsonl`, `test_scores.json` and `figure.png`. nnU-Net: `job_nnunet.sh prepare`, `train`, `test`. Labels: `pair_test.py`, after the `_pairs` and `_split2` trainings.
The trained weights are not included: the commands train the networks again. Not run again from a clean copy.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data and nnU-Net reference: Medghalchi et al., Materials & Design 2024, [10.1016/j.matdes.2024.113031](https://doi.org/10.1016/j.matdes.2024.113031).
- Pretrained encoder (MIT licence): Stuckner et al., npj Computational Materials 2022, [10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5).
- Challenge: Heeju Ahn, SKKU.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
