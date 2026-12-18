# B2: log of the single-LLM agent

Agent: a single large language model Claude Opus 5.5. Proposals, reasons and expectations were written before the result was known.
Rules fixed before the first training: score = mean IoU pooled over the 20 validation images, mean of two seeds; a change is kept only if it
gains more than the spread between seeds of B0; the 7 test images are read once, after the final choice. Every run is in `runs.jsonl`.

## Read before proposing
- Medghalchi et al. 2024 (arXiv 2401.01147, read in full): the source of the data. nnU-Net, 131 + 33 images; CE + Dice, TopK + Dice and CE gave no clear difference;
  small islands were left out of the labels on purpose; they state that the labels are subjective.
- Stuckner et al. 2022 (npj Comput. Mater. 8:200; abstract to discussion and part of the methods read): encoders trained on 100 000 micrographs help most with 1-10 training images; with 10-18 images ImageNet is as good.

## Seen in the data
- The same area was found in 12 pairs of training images (`audit.py`). Their two masks agree only to martensite IoU 0.74, mean IoU 0.81 (`make_split.py`).
  Expectation: a model cannot be shown to be better than about this level with these labels.
- Contrast and brightness differ strongly between images: each image is normalised by its own mean and spread, in B0 too.

## Round 1 (one change each from B0)
| Proposal | Reason | Expected |
|---|---|---|
| P1 encoder trained on micrographs (SE-ResNeXt50, U-Net decoder) | Stuckner et al.: less labelled data needed | + 0.01-0.02, since 144 images are many for this effect |
| P2 cross entropy + Dice | chosen in the source paper | about 0; more martensite recall, so a shift of the fraction |
| P3 free rotation, zoom 0.7-1.4, contrast, shading, noise | nnU-Net defaults; contrast varies between images | + 0.01 |

Result of round 1 (validation, two seeds; `runs.jsonl`):
| | mean IoU | change | martensite fraction, mean abs. error | small islands found |
|---|---|---|---|---|
| B0 | 0.8552, 0.8547 | | 2.05, 2.03 points | 77 % |
| P1 micrograph encoder | 0.8572, 0.8573 | + 0.0023, kept | 1.26, 1.37 | 83 % |
| P2 + Dice | 0.8556, 0.8552 | + 0.0005, dropped | 1.87, 2.01 | 77 % |
| P3 augmentation | 0.8560, 0.8567 | + 0.0014, kept | 1.72, 1.68 | 82 % |

Reading: my expectations for P1 and P3 were too high by about a factor of five. All models stop at martensite IoU 0.78-0.79, whatever is changed, and the two masks of the same area
agree to 0.74. I read this as the limit of the labels, so more architecture search would fit label noise. P1 also overfits: training loss 0.058 against 0.13 for B0.
The changes are visible in the fraction and the small islands more than in the IoU.

## Round 2, the last one
| Proposal | Reason | Expected |
|---|---|---|
| P4 = P1 + P3, predictions averaged over 8 flips and turns | the two kept changes; augmentation acts against the overfitting of P1; the steel has no preferred image orientation that the labels depend on | + 0.003-0.005 over B0 |
| P5 = P3 with the same averaging, plain U-Net | fairness: how much of P4 comes from the encoder? | between P3 and P4 |
| B0 and P4 on a second split (other 20 validation images) | check of the likeliest error: a gain this small may belong to these 20 images | gain of the same sign |
| standard nnU-Net on the same split, 100 epochs | reference for existing practice, not a proposal | about equal to P4 |

Rule: P4 becomes the final model if it beats P1 on the first split; otherwise P1.

Added after round 1, before any result of round 2: the claim "the labels are the limit" compares different images (validation against the doubly labelled fields), so it could be wrong.
Test: hold out all 23 doubly labelled images, train B0 and P4 without them, and compare on the same pixels model-mask A, model-mask B and mask A-mask B (`pair_test.py`).

Result of round 2 (validation):
| | seeds | mean IoU | martensite IoU | fraction, mean abs. error | small islands found |
|---|---|---|---|---|---|
| B0 | 3 | 0.855, 0.855, 0.859 | 0.784, 0.783, 0.789 | 2.05, 2.03, 1.99 | 77 % |
| P4 | 3 | 0.863, 0.868, 0.867 | 0.797, 0.803, 0.803 | 1.63, 1.33, 1.26 | 88 % |
| P5 | 2 | 0.858, 0.858 | 0.788, 0.789 | 1.77, 1.72 | 83 % |
| B0, second split | 2 | 0.866, 0.865 | 0.811, 0.810 | 2.24, 2.32 | 72 % |
| P4, second split | 2 | 0.885, 0.888 | 0.839, 0.843 | 1.40, 1.33 | 84 % |

Reading, with two corrections of my round 1:
- The third seed of B0 moved by 0.004. The spread of two seeds (0.0005) was luck, so the gains of P1 (0.002) and P3 (0.001) were inside the noise when I "kept" them.
- "All models stop at 0.78-0.79, the limit of the labels" was too strong: P4 goes beyond it, on both splits (+ 0.010 and + 0.021). The encoder and the augmentation help together, not alone.
- P5 gains little (+ 0.002), so better training of the plain U-Net does not explain P4.

**Final choice, before reading the test images: P4**, by the rule above. Headline on the test: mean of the three single-seed scores, for B0 and P4 alike. The averaged probability of the
three seeds is used for the maps only. No further proposals: the search stops here.

Run failures: nnU-Net first stopped because its worker processes need more shared memory than the pod has (restarted without workers); I then cancelled it at epoch 42 of 100,
wrongly thinking that it was stuck, and resumed it from its checkpoint.

## After the final choice
| | mean IoU | martensite IoU | fraction, mean abs. error |
|---|---|---|---|
| nnU-Net on our split, validation, 1 seed | 0.864 | 0.799 | 2.05 |
| Test, B0, mean of 3 seeds | 0.887 | 0.845 | 1.54 |
| Test, B2 (P4), mean of 3 seeds | 0.886 | 0.842 | 1.32 |
| Test, nnU-Net on our split | 0.883 | 0.839 | 1.54 |

The expected gain over B0 did not appear on the test images: B2 - B0 = - 0.001, 95 % interval over images - 0.016 to + 0.009. Nothing was changed after this.
Doubly labelled fields, held out: mask-mask 0.744, B2-mask 0.798 and 0.782, B2 on one image against B2 on the other 0.893 (martensite IoU).
The last number was added after the first reading of `pair_test.py`, to check that leftover misalignment does not explain the 0.744. It does not.

## Cost
- 24 trainings of our models and one nnU-Net in 4 GPU jobs (one was cancelled after 103 s): 1.5 hours of one RTX PRO 6000.
- About 65 LLM calls and 105 tool calls; 60 000 tokens written, 0.95 million new and 11 million re-read tokens of context (from the session record, before the README).
  This includes data inspection, code and writing, not only the proposals. No price was computed.
- 2 h 15 min from start to last result, waiting included.
- Human time on the design: none. A coordinating agent (also an LLM) sent three instructions: use the cluster, add the nnU-Net reference, stop searching for architectures.
