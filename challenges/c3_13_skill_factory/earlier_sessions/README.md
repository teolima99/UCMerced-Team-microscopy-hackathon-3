# The skills of the earlier, interactive sessions

Kept as a comparison for the unattended factory (see the [main page](../README.md)). An agent wrote these five skills in three sessions, with a person giving the
task and the rules, and **it read the simulator's source code** before designing the aperture and the counting skills. The skills are in `../skills`, the simple references in
`../reference`. On 30 cases per task the skills pass 150 of 150 checks, the references 148; the score is 0.939 against 0.946: **no lead**. Earlier versions reported a
lead; it came from references that we had made too weak. On the newer cases of the main page: 146 of 150 against 147, score 0.919 against 0.943. Here the particle skill failed twice,
once with F1 0.003.

## What we did
1. **The agent** wrote the skills in three interactive sessions: run on practice seeds, read the failures, change the code (14 logged turns, 241
   model calls, `log/ITERATIONS.md`), plus unlogged experiments with the hidden truth, as the rules allow. `factory.py loop` was a first sketch of an
   unattended loop and has written no skill; the loop that ran is in `../factory`.
2. **Focus, height.** Tilting the beam by +t and -t shifts the image by 2 x t x defocus. Measured at two defocused settings; the zero is interpolated.
3. **Aperture** (the hole after the second condenser lens, C2). The beam sweeps sideways through focus if the aperture is off centre, but also if the
   beam misses the lens axis. STEM diffraction separates the two: angle of the probe's disc, minus optical axis, minus beam tilt.
4. **Particles.** One long exposure 4 um under focus, registered on the start view; dark outlines are filled and measured.
5. **Count.** Stage moves fall short by about 16 %, differently each time. One wide frame shows the start view and the whole region.

**References:** what a user of AutoScript would write in an hour. Focus and height: the manufacturer's autofocus, called until nothing changes.
Aperture: the usual alignment. Particles: textbook segmentation of one registered frame. Count: one defocused frame. They borrow small helpers (exposure, stage axes) from our skills.

## Results
| Task and limit | These skills | Simple references |
|---|---|---|
| `tem_autofocus`: within 50 nm | 30/30, 11 s | 29/30, 11 s |
| `eucentric_height`: within 0.5 um | 30/30, 13 s | 29/30, **6 s** |
| `center_c2_aperture`: within 0.2 um | 30/30, 18 s | 30/30, 16 s |
| `find_particles`: F1 at least 0.6 (missed and false ones together, 1 is perfect) | 30/30, 27 s | 30/30, 25 s |
| `raster_count`: 2 x 2 um, within 15 % | 30/30, 30 s | 30/30, **8 s** |
| **Checks passed** | **150 of 150** | **148 of 150** |
| **Score** (run time x 0.5 / x 2) | **0.939** (0.968 / 0.885) | **0.946** (0.966 / 0.909) |

*Seeds 701-730, never used before. Files, seeds and analysis were fixed first; the first run counted. Both sides ran the same shuffled cases at the same moment.*

![Cases passed, quality of the particle search, counted against true number](heldout.png)

*Middle: each point is one case, above the dashed line it passes. Right: on the diagonal the count is exact.*

- **Difference, skills minus references:** checks +1.3 points, 95 % interval [0, 3.3]; score -0.007 [-0.020, 0.013]. Cases that see the same particles are
  drawn together, not counted as independent (`compare_pair.py`): the particle cases are only 6 kinds of request in one field, the counts only 8 places.
- **Where ours measure better** (not the measure fixed beforehand): count error 0.6 % against 3.8 %; particles F1 0.87 against 0.80, mostly needles;
  largest focus error 13 nm against 145 nm. The test gives no points for this.
- **The count is an easy test:** the answer 227, without looking, passes 29 of 30.
- **The score depends on the computer.** The same skill files got 0.867, 0.911 and 0.939 as the machine became less busy. The organisers use 3 seeds and their own computer.

**What was wrong in our references.** *Aperture:* a magnetic lens has hysteresis: the beam lands about 9 nm apart when a setting is reached from above or
from below, and we mixed the two (`hysteresis_check.py`; real condenser lenses do this too: [JEOL 3200FSC](https://doi.org/10.1101/153395)).
*Count:* the frame was near focus, where small gold hardly shows. *Particles:* outlines not filled; needles sized by area, while the test uses volume; not registered.
*Focus, height:* we had used the organisers' example and EDMORE's AutoAligner (`reference_published/`), not the manufacturer's own call repeated. The AutoAligner's
result also depends on the order of the cases: in another order 2 of 6 cases changed between pass and fail.

## The two failures on the newer cases
On the 30 newer cases the particle skill failed twice (seeds 13016 and 13025, F1 0.48 and 0.003). We repeated both cases eight times (`register_check.py`): six fail, two pass.
**The particles are found, but the whole list is displaced**: by 8 to 33 nm in the six repeats where we measured it, against less than 0.5 nm in three cases that pass. Both cases ask for
the smallest particles (10-30 nm), where the test allows only 10 to 20 nm. Without the displacement F1 is 0.83 to 0.88 every time. The wide frame is badly registered on
the start view. Both cases start 0.9 to 1.0 um over focus; that this is the reason is a guess. The focus skill failed over an empty hole (13001) and with four
particles in view (13025); the manufacturer's autofocus failed in the same two.

## Why we believe it
Attempts to break three skills (`stress_new_skills.py`, practice seeds). **The references were not put through these**, so this shows no advantage.

| Condition | Passed |
|---|---|
| aperture: C2 lens 0, 2, 5 um off axis; first kit's fixed sweep; beam tilt x 3; level "realistic" | 18/18 |
| particles: areas 35-40 um away; another powder on holey carbon | 9/9 |
| count: areas 35-40 um away; another grid; half and twice as many; 5 nm particles (7 and 12 % missed) | 12/12 |
| lacey carbon, whose strands look like particles: particles, count | **0/3, 0/2** |

Two farther areas gave no particles (3 runs) and were replaced; one lay under a copper bar, the other is not explained.

## Limits and open doubts
- **Other specimens may be in the official test.** The kit says that particles and count are also tested on "specimens the factory has not seen". On lacey carbon both our skills fail.
- **Never tried on a real microscope.** The agent knew from the source code or the hidden truth what a user there would not: that the optical axis is the same for all
  camera lengths, and the beam tilt the same in TEM and STEM; that the stage falls short of its reading. A real column stores a
  separate shift for each camera length ([Talos F20 help](https://iubemcenter.indiana.edu/doc/tfs-arctica/align-talos-f20.pdf), p. 28); if it is off, our axis is wrong.
- The aperture skill needs STEM and is worth its length only if the beam misses the lens axis.
- This twin ignores the kit's reset of the stage error, so the region of a seed varies.

**Not sure, please check**
- *What is a centred C2 aperture?* The manufacturer wants the overfocused beam symmetrical around the screen centre (same help, p. 23). With the beam off
  the lens axis that is not the twin's true centre. Which one matters in practice?
- *Does the manufacturer's autofocus on a real column behave like the twin's copy of it?* Our two best references depend on it.
- *Dose.* Is the spread STEM disc safe on a real main camera?

## How to run it
Install and start the simulator as on the main page, then:
```
cd challenges/c3_13_skill_factory/earlier_sessions
python score_pair.py skills first=1 seeds=1                       # side by side: see the text in the file
python factory.py test find_particles --note "what changed"       # one logged practice turn
python stress_new_skills.py count ; python hysteresis_check.py    # on the twin
python compare_pair.py 701 30 ; python figure.py                  # table, intervals, figure from the saved results
```
Kit 0a7f657, EDMORE 2a342b2, Python 3.12. The files were moved to this folder later; the last line was run again after the move, the others were not.
