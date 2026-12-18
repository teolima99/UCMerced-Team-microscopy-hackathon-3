# 3.21 TwinLitho: where to put the electrons to write a nanometre pattern

> **In one sentence:** which electron dose writes a wanted nanometre pattern? If the process is exactly the planned one, our dose gives an overlap of **0.98** with new patterns (1 is perfect; uniform dose 0.66, the organisers' physics method 0.35; ours is 0.89 when the edges are read on a finer grid). **If the process has shifted and nobody tells us, our dose is worse than a uniform one: 0.25 against 0.38, and 16 of 60 patterns vanish almost completely.** All in the organisers' simulator. **Extra test, asked by a microscopist:** electrons that come back from the silicon over micrometres spoil our dose in a dense pattern (0.98 to 0.76-0.84, or 0.53-0.59 next to large exposed areas); one dose factor per field brings it back to 0.98, if the strength of this effect has been measured.

| | |
|---|---|
| Status | partly solved: two of the three test sets (new patterns, bowties); the shifted process is not solved |
| Data | simulated only (the organisers' simulator); no measured image exists for this task |
| Beam model | the organisers' own: core 2.6 nm wide, 13 nm halo, sharp threshold. A microscopist of the team finds the core realistic, the halo probably too small, and a micrometre-wide term missing: tested [below](#electrons-that-come-back-from-the-silicon) |
| Please check first | is the dose scale ("dose 1") of a real process measured on a large pad or on small isolated shapes? It decides if our plan fits under the dose limit |

![What is written, as planned and in the shifted process](result.png)

*Grey: right. Red: missed. Blue: written by mistake. Two columns show the planned process, the last two the kit's shifted process (beam 1.1 nm off, core 23 % wider, 13 % less gain). Third row: the ring pattern of the official set that vanishes; nothing is written. Fourth row: our worst new pattern when all is as planned. The first two rows show a ring pattern and a bowtie of the official set. Bottom: mean overlap (IoU).*

## The problem
In electron-beam lithography a focused beam writes a pattern into a resist, which is then developed. Electrons scatter, so every written point also exposes its neighbours: narrow gaps close, small dots vanish. Correcting the dose in advance (proximity correction) saves test exposures.

The task: given a target of 80 × 80 pixels (0.5 nm each, 40 nm in all), find the dose at each pixel. The methods are compared on new patterns, on bowties (two facing triangles, a shape not used in training) and on a shifted process, where the dose is planned for one process and applied in another.

## What we did
1. **Made the simulator differentiable** (`litho.py`), so that an error in the final pattern tells how to change the dose.
2. **Changed the goal of the optimisation.** The kit asks for an exposure of 1.4 inside the pattern and 0 outside, which a blurred beam cannot give. We only ask each pixel to be on the right side of the development threshold.
3. **Trained a neural network** to propose the dose at once. It learns on random patterns through the simulator, without examples of good doses and without triangles.
4. **Refined its proposal** with ten steps of the physics optimisation.
5. **Turned the dose into beam instructions** with the kit's virtual instrument.

## Results
Overlap (IoU): area right in both patterns divided by the area covered by either; 1 is perfect, 0 is no overlap. New patterns: 60 lines, dots and rings and 20 bowties from the kit's generator; in brackets, the official set (12 and 8).

| Method | New patterns | Bowties | Shifted process | Time |
|---|---|---|---|---|
| Uniform dose of the kit | 0.12 (0.13) | 0.65 (0.65) | 0.01 (0.00) | - |
| One uniform dose for all patterns (4 times the threshold) | 0.66 (0.60) | 0.81 (0.81) | **0.38 (0.37)** | - |
| Best uniform dose, chosen for each pattern on its result | 0.82 (0.77) | 0.96 (0.96) | 0.39 (0.37) | - |
| Physics, kit | 0.35 (0.32) | 0.79 (0.80) | 0.07 (0.08) | 61 ms |
| Physics, our goal, no network | 0.96 (0.96) | 1.00 (1.00) | 0.28 (0.28) | 525 ms |
| **Network + 10 steps** | **0.98 (0.97)** | **1.00 (1.00)** | 0.25 (0.27) | 38 ms |
| Network, planned for tolerance | 0.73 (0.69) | 0.95 (0.95) | 0.39 (0.37) | 20 ms |

**Shifted process: we lose.** The column is for the new patterns. Our dose loses to the uniform one in 56 of 60 of them (in the other 4 both have overlap 0), and 16 vanish (overlap below 0.05) against 7 with the uniform dose. Reason: our dose passes the threshold just at the wanted edges and has little reserve; with a weaker, wider beam thin shapes stay below it. On bowties, which are large, both give about the same (0.74 and 0.73). A dose planned for tolerance reaches the uniform one, not more.

**Most of the gain comes from the goal, not from the network:** 0.35 to 0.96 without any network. The network adds 0.02 and speed.

**Physical reading**
- The dose is strong at edges and corners and weak in the middle of large areas, which the surroundings fill by scattering. This is proximity correction.
- **Failure as planned:** rings with a hole of about 2 nm (fourth row, 0.84). The beam core is 2.6 nm wide and closes the hole.
- **Unknown drift cannot be planned away.** With random errors of up to 20 % in gain or scattering the overlap stays near 0.85. With a random drift of up to 1 nm it falls to 0.49.
- **Measuring the process helps.** On the shifted process the network reaches 0.26 when told nothing, 0.43 when told the drift, 0.40 when told gain and beam width, 0.92 when told all.

**Virtual instrument** (10 pA): the overlap stays 0.98 with dwell steps of 0.01 µs (0.4 ms per field) and 0.96 with 0.1 µs. `recipe_bowtie205.csv` holds one complete recipe. Drift during the scan is not simulated.

## Electrons that come back from the silicon
*A robustness test, not part of the score.* The beam of the task is the organisers' choice and has two terms: a core of 1.1 nm (standard deviation; 2.6 nm full width at half height) and a halo of 13 nm (standard deviation) with 18 % of the energy. The microscopist's answer: the core is realistic, the halo is probably underestimated, and a micrometre-wide term is needed. We added that term (`backscatter.py`).

**Published values, PMMA on silicon** (kernel exp(−r²/β²); strength η = energy that comes back divided by energy left on the way in):

| Beam energy | Range β | Strength η | Source |
|---|---|---|---|
| 20, 25, 30, 35 keV | 2.2, 2.8, 4.0, 5.8 µm | 0.75 | instrument manual, also in the kit's own table |
| 20, 50 keV | 2.0, 9.5 µm | 0.74 | van de Kraats and Murali, Table I |
| 25 keV | 2.6 µm | 0.51 | Fischbein and Drndić |

The scored task gives no beam energy; the kit's desktop program uses 30 keV for the SEM. We took η from 0.51 to 0.75 and β from 2 to 5.8 µm.

**What it means here.** The field is 40 nm, about 100 times smaller than β. Over one field the term is a constant background (it changes by about 1 % of its value at most). It depends on **what is written within micrometres around the field**, not on the field: alone, a 40 nm field gets nothing from it. In a large pattern only η and the mean dose matter, not β.

![The same patterns with the micrometre-wide term](backscatter.png)

*Examples chosen by rule: the new pattern with the median and with the lowest overlap when the term is ignored, with half of the surroundings exposed and η = 0.75. Bars: lowest and highest mean over the published range of η.*

Mean overlap on 60 new patterns that were not used before (20 for each of lines, dots and rings; harder for the uniform dose than the 60 above, 0.59 against 0.66); ranges are for η = 0.51 to 0.75:

| What is around the field | Uniform dose, term ignored | Uniform dose, corrected | **Ours, term ignored** | **Ours, corrected, η known** | Ours, corrected with η = 0.63 |
|---|---|---|---|---|---|
| Nothing | 0.59 | 0.59 | 0.98 | 0.98 | 0.98 |
| Large array, a field every 60 nm, centre | 0.52-0.54 | 0.59 | **0.76-0.84** | **0.98** | 0.95-0.97 |
| Half of the area exposed at dose 1 | 0.50-0.53 | 0.59 | **0.53-0.59** | **0.98** | 0.81-0.85 |

- **Ignoring the term hurts our dose more than the uniform one,** because ours puts the edges just at the threshold. Next to large exposed areas it is hardly better: in 12 to 20 of the 60 patterns it is worse. The kit's physics method, which gives too little dose in the planned process, does better there (0.62-0.69) because the background adds what it lacks.
- **The standard density correction is enough:** one factor for the whole field, computed from the mean dose around it. With a constant background and a sharp threshold it gives back the planned edge exactly, so this is arithmetic, not a success of the network. Planning again with the term in the model gives the same (0.97-0.98).
- **The correction needs a measured η,** and it must follow the position: an array written everywhere with the dose of its centre gets 0.75-0.85 at its corners.
- **Less reserve remains.** Next to large exposed areas a gain 10 % too low gives 0.56-0.63 after the correction, instead of 0.75 without the term.
- **The meaning of "dose 1" matters.** Above, dose 1 is the threshold of a small isolated field, as in the kit. If it is measured on a large pad, which includes the returning electrons, an isolated field needs 1.5 to 1.75 times more dose. Our plan as it is then gives 0.09-0.20, below the uniform dose (0.45-0.58). Planned again under the limit of 4 it gives 0.32-0.61; only with a limit of 6 to 7 it is back at 0.98.

## Why we believe it
- **Same simulator as the kit:** our copy agrees within 1 part in 10 million. The kit's own methods, run by us, give the values printed in its README. The scores in the table use the kit's code.
- **Settings were chosen on other patterns** (no bowties); the test was run once.
- **We tried to break it** (`doubt.py`), because the same simulator trains and tests, without noise:

| New patterns | As scored | Edges read on a grid twice as fine | Random number of electrons, 300 µC/cm² |
|---|---|---|---|
| One uniform dose for all patterns | 0.66 | 0.64 | 0.66 |
| Physics, kit | 0.35 | 0.38 | 0.37 |
| Physics, our goal | 0.96 | 0.88 | 0.92 |
| Network + 10 steps | 0.98 | 0.89 | 0.93 |

The order of the methods holds, but part of the 0.98 is a fit to the 0.5 nm pixels. **About 0.89 is the more honest number.** The recorded output is in `doubt_output.txt`.

## Limits and open doubts
- **Beam model.** Two Gaussians and a sharp threshold are the kit's. Acid or chain length, resist thickness and development are missing and may blur more than the beam. Look at: measured line width against dose for isolated 2-5 nm lines.
- **Scattering.** The micrometre-wide term was tested as one Gaussian on plain silicon, with values for 0.5 µm thick PMMA; a real stack, a thin membrane or 200 keV differ. Between the halo and this term real beams have a smooth tail (Hougs et al.), which is not in our test, and a halo wider than 13 nm was not tried. Look at: the point-spread function measured on the real resist stack.
- **High doses.** The plan uses the maximum allowed, 4 times the threshold, at most edges. Look at: overexposure damage, crosslinking of PMMA.
- **Planning for tolerance does not pay.** On the shifted process it gives 0.39, like the best uniform dose, and costs accuracy on the planned one. Physics planned for tolerance does as well as the network (tuning patterns only, 0.48 both).
- **Our tolerance ranges are guesses:** 20-25 % for beam and gain, 1 nm for drift. We had seen the kit's shifted process before choosing them. Look at: dose and drift logs of a real instrument.
- **Noise** is counted on the beam position only, not in scattering or resist.
- **One training run:** the 0.02 over physics may not be stable.
- **Small field only.** We did not try large patterns, where speed would matter.

## How to run it
From the repository root, Linux, Python 3.12 with PyTorch, numpy, scipy and matplotlib:

```
git clone https://github.com/KenanElibol/TwinLitho ext/TwinLitho
export TWINLITHO=$PWD/ext/TwinLitho
cd challenges/c3_21_twinlitho
python check_simulator.py      # our simulator against the kit's
python evaluate.py report      # all tables, from the saved results.csv
python dose_series.py          # best uniform dose; what must be known of the shifted process
python evaluate.py test        # recomputes results.csv with the trained network dosenet.pt
python doubt.py; python figure.py
python backscatter.py          # the micrometre-wide term, about 2 minutes; then: python backscatter.py figure
```

Training (`python train.py --steps 60000 --minutes 26`) needs a GPU and stops on time, so it does not repeat exactly.

**Run again for this page:** the simulator check, the tables and `figure.py` (seconds each on a processor), with the same numbers as here. All numbers of the micrometre test are in `backscatter_output.txt`. **Not run again:** the full test, `doubt.py`, the training, the installation from a clean copy.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Simulator, patterns and baselines: K. Elibol, [TwinLitho](https://github.com/KenanElibol/TwinLitho), MIT.
- Eriksen et al. 2018, pecpy, dose optimisation through a model of exposure and development, including tolerance to process changes: the idea behind our route is theirs. [10.1016/j.mee.2018.07.013](https://doi.org/10.1016/j.mee.2018.07.013) (abstract read only).
- Range and strength of the returning electrons: e-beam writer manual, p. 9-6 ([PDF](https://lcmfal.iams.sinica.edu.tw/unrestricted/facility_manual/%E5%8F%B0%E5%A4%A7%E9%BB%83%E5%85%89%E5%AE%A4%E5%90%84%E5%95%86%E6%A5%AD%E5%84%80%E5%99%A8%E6%89%8B%E5%86%8A/%E9%9B%BB%E5%AD%90%E6%9B%9D%E5%AF%AB%E6%A9%9F%20%28E-Beam%20Writer%29%20%E5%84%80%E5%99%A8%E6%89%8B%E5%86%8A.pdf#page=45), the source named in the kit); A. van de Kraats, R. Murali, [Proximity effect in e-beam lithography](https://www.nanolithography.gatech.edu/proximity.pdf), Table I (after G. Owen), also for the dose correction; M. D. Fischbein, M. Drndić, [arXiv:cond-mat/0512128](https://arxiv.org/abs/cond-mat/0512128), who quote another work.
- N. B. Hougs et al., measured point-spread functions at high energy, [arXiv:2506.21236](https://arxiv.org/abs/2506.21236): at 150 keV on silicon β = 59 µm, η = 0.67; two Gaussians miss the range in between.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
