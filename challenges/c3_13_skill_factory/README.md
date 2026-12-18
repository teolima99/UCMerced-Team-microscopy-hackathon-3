# 3.13 A factory that writes microscope procedures alone

> **In one sentence:** a language model, left alone with a simulated microscope, wrote working procedures for four of five tasks at the first start, for $0.22 to
> $1.34 each, but **failed at finding particles** (48 calls, $7.41). So it scores **0.768** on 30 new cases per task, **less than simple references, 0.943**, and
> than our earlier hand-guided skills, 0.919. On the four solved tasks all three are level.
>
> **Where it fails:** particles in 2 of 5 starts. A later particle skill that passed also failed in the two cases tried on another specimen (lacey carbon). Everything is simulated.

| | |
|---|---|
| Asked | a tool in which a language model drafts a procedure, runs it, reads the result, repairs it; the procedures then run without the model |
| Status | the factory runs alone and is measured; four of its five procedures are as good as simple ones, the fifth is missing |
| Data | the organisers' TEM simulator, always the same two specimens (gold on holey carbon, mixed powder) |
| Language model | Claude Opus 5.5 |
| Please check first | is it realistic to image a whole 6 um field in one frame, 8 um out of focus? The particle skill needs it |

![Found particles on simulator images, and all starts with calls and cost](factory.png)

*A: the first of the final cases, not picked; F1 0.83 against a mean of 0.79 for this skill. B: the same case with the failed first skill: it just passes here, but only in 5 of 10 cases
of the gate. C: lacey carbon: many particles on the strands are missed. F1 joins missed and false particles, 1 is perfect, 0.60 passes. Pictures show the middle of
the field, numbers the whole field. All are reruns.*

## How the factory works
1. **Start from nothing.** The model gets the organisers' description, the test of one task and two tools. No example, no skill of ours, no simulator source.
2. **Experiment.** It runs code on the simulator, up to 30 times, and gets prints and pictures. Here it may read the hidden truth; the task says:
   "The factory may use the twin's ground truth while it learns; the delivered skills may not."
3. **Test.** The whole skill runs on 5 practice cases. If all pass, it runs on 10 cases it never saw (the gate).
4. **Repair.** A failure goes back to the model, with ten other unseen cases for the next attempt. 10 of 10 ends the start; 15 tests or $15 end it as failed.

Nobody answers the model. Its code runs in a sandbox without network; a skill that asks the simulator for the truth is refused.
In 22 of 28 starts the simulator's report showed the model the number (seed) of a practice case; no start used it, and no seed of a test case appeared. Two repairs, step by step:
[counting](factory/extracts/repair_1_count_first_start.md), [focus](factory/extracts/repair_2_focus_after_the_gate.md). Rules, changes and faults: [RULES.md](factory/RULES.md).

## Results
**How often does it succeed?** Four more starts per task, each from an empty folder with the same prompt:

| Task | First start | Repeats passed (95 % interval) | Median cost, calls, simulator time |
|---|---|---|---|
| Focus | passed | 4 of 4 (40-100 %) | $0.24, 8, 10 min |
| Specimen height | passed | 4 of 4 (40-100 %) | $0.44, 14, 4 min |
| Centre the C2 aperture | passed | 4 of 4 (40-100 %) | $0.62, 18, 6 min |
| Find particles | **failed** | **3 of 4** (19-99 %) | $2.02, 28.5, 23 min |
| Count particles | passed | 4 of 4 (40-100 %) | $1.51, 24, 12 min |

First starts ran on an older simulator version, repeats on the corrected one, so they are not added up. 15 of the 19 successful repeats passed the gate at the first attempt.
All 28 starts: 534 calls, $35.59, 7.1 simulator hours. Not in the table: focus start 2 (old version, passed); count start 3 (disturbed by our memory limit,
passed, $3.44) and height start 4 (stopped by a fault of our loop after one call), both repeated. The rule, written before the first result: repeat only after a fault of ours.
With both counted: count 5 of 5, height 4 of 5.

**How good are the skills?** 30 cases per task, never used before, scored once. That the first starts are the result was also fixed before the first result.

| Passed, mean time | Factory, first starts | Earlier sessions | Simple references |
|---|---|---|---|
| Focus, within 50 nm | 29/30, 6 s | 28/30, 11 s | 28/30, 10 s |
| Height, within 0.5 um | 30/30, 9 s | 30/30, 12 s | 30/30, 7 s |
| Aperture, within 0.2 um | 30/30, 11 s | 30/30, 17 s | 30/30, 15 s |
| Particles, F1 at least 0.60 | no skill: 0 | 28/30, 23 s | 30/30, 21 s |
| Count, within 15 % | 30/30, 14 s | 30/30, 26 s | 29/30, 7 s |
| **Score** (share passed / (1 + time / 300 s)) | **0.768** | **0.919** | **0.943** |
| The four tasks without particles | 119 of 120 | 118 of 120 | 117 of 120 |

References: the manufacturer's autofocus, the usual alignment, textbook image analysis. The earlier skills passed 30 of 30 everywhere on older cases. Here focus fails
over an empty hole and once at a place with four particles; the particle skill misplaces the whole picture by 8-33 nm in two cases that start about 1 um over focus
([measured](earlier_sessions/README.md#the-two-failures-on-the-newer-cases)). Later factory skills pass 204 of 210 cases;
four of the six failures are the empty hole.

**Why did the particles fail, then pass?** The first start stitched nine frames with stage moves. Start 3 took one wide, strongly defocused frame and passed.
The older simulator is not the reason: the failed skill gets 6 of 10 there and 5 of 10 on the new one. Start 6 also used one frame, and failed on
sizes. **Start 3 was chosen after a failure and is not the result.** With it the score would be about 0.96 (particles on 10 cases only).

## Limits
- **The count is an easy check.** The answer 227, without looking, passes 29 of 30. Only the error separates: factory 0.6 %, earlier skills 0.9 %, references 3.6 %, always 227 4.6 %.
- **Particles pass with a thin margin:** start 3 has a lowest F1 of 0.62 at the gate and 0.64 in the final cases, limit 0.60. The skill of start 4 passes only 8 of 10.
- **Numbers learned with the truth.** The particle skill holds image rotation, pixel scale, rod limit and two size corrections; the count skill holds the
  rotation. They would be wrong on another microscope.
- **Other specimens.** On lacey carbon we tried the particle skill in two cases: F1 0.56, just under the limit, and 0.03, where only one particle was asked. The factory's
  count was not tried there.
- **Raster and stitch.** The task says tile, stitch, count. The count skills of starts 1 and 4 take 2 x 2 tiles and join the lists of particles, not the pictures;
  all others count in one frame.

## The earlier sessions, for comparison
Before, an agent wrote five skills in three interactive sessions (241 calls), guided by a person and with the simulator's source open.
They pass 150 of 150 older cases (references 148) and 146 of 150 new ones. Details: [earlier_sessions](earlier_sessions/README.md).

## What is in the folder
| | |
|---|---|
| `skills/` | the folder to hand in. **Still those of the earlier sessions**; the team decides. To swap, copy a factory skill over the file of the same name |
| `factory/skills_first_starts/`, `factory/skill_particles_later_start/` | skills of the first starts; particle skill of start 3, **chosen after the first failed** |
| `factory/` | loop, prompt, sandbox, scoring, `log/` (calls, tokens, cost per start, tests with the model's notes, every case), `results/` |
| `reference/` | the simple references |

`model_api.py`, the part that talks to the model's server, is only described: its format and prices would name the model. Not here: the whole conversations, the organisers' kit
(`make_cards.py` cuts the task texts from it), the manufacturer's package.

## How to run it
```
git clone https://github.com/christophys/MLM3_Challenges ext/MLM3_Challenges ; git clone https://github.com/ben-mengz/EDMORE ext/EDMORE
pip install -r ext/MLM3_Challenges/requirements.txt ext/EDMORE/vendor/talos-twin/wheels/*.whl ; playwright install chromium
(cd ext/EDMORE/vendor/talos-twin && python -m tem_twin3 --headless) &                  # wait for "Twin ready"
(cd ext/MLM3_Challenges && python -m mlm3.skills ../../challenges/c3_13_skill_factory/factory/skills_first_starts)
python challenges/c3_13_skill_factory/factory/tables.py ; python challenges/c3_13_skill_factory/factory/figure.py     # all numbers and the figure, seconds
```
`tables.py` and `figure.py` ran from a clean copy; the installation was not repeated. The loop needs `model_api.py`, a paid key and Linux with `bwrap`; as published it ran
only with stand-ins for model and simulator. Kit 2286959, simulator aaf8d5f. A frame needs up to 8.1 GB of memory.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
MLM3_Challenges, `skill_factory` (C. Koch, M. Kumar, M. Zhao) and the simulator EDMORE, both Apache 2.0. The loop follows Voyager, Wang et al. 2023,
[arXiv:2305.16291](https://arxiv.org/abs/2305.16291).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
