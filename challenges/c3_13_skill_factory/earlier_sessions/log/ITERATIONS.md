# Factory log: what failed, what changed, the new result

The agent was a large language model agent (model name and version: Claude Opus 5.5), working in
three interactive sessions; a person gave the task and the rules. The unattended loop (`factory.py loop`) has written no skill.
The second session made the second version (`center_c2_aperture` from turn 5, `find_particles`), the third the new `raster_count` and
the corrected aperture reference. Each numbered turn is one run of
`python factory.py test <task>` on development seeds (1-13 in the first session, 1-40 in the second and third); the raw records, with what each skill returned and the
ground truth after the run, are in `iterations.jsonl`. "Experiment" lines are the agent's own runs on the twin with
ground truth (scripts in `experiments/`, first session only); they are not skill runs. In all sessions the agent also read
the twin's source code.

## eucentric_height (3 turns, 509 s of twin time in turns)
- Experiment (`explore2.py`): a stage tilt of 1-3 degrees does not move the image on this twin, so the tilt-wobble
  method has no signal. With the objective at defocus 0 the height error equals the defocus.
- Experiment (`explore5.py`, `explore6.py`): the beam-tilt image shift is 2 x tilt x defocus up to 45 um, but the
  correlation fails near focus: in focus the Au particles are invisible (phase objects) and the frame is shot noise.
  The image contrast has no minimum at focus when the beam does not fill the frame.
- Before the log existed: the first draft run once with the organisers' bench, seeds 1-3, pass 2/3, 85 s (seed 1 ended
  3.7 um off). This run is not in `iterations.jsonl`.
- Turn 1, pass 3/5. Two brackets at 20 kx, accepted on the height of the correlation peak. Seeds 1 and 5 failed: one
  bracket point had weak contrast, the peak height did not tell a good shift from a bad one.
- Turn 2, pass 5/5 (errors 0.002-0.02 um). Change: a bracket is accepted only if the two shifts differ by
  2 x tilt x 2 x delta within 12 %; otherwise a wider bracket; fine round at 98 kx; beam re-spread after each Z move.

- Turn 3 (after the held-out run gave 6/8, skill unchanged, seeds 6-13): pass 8/8. The two held-out failures were
  not reproduced on development seeds; their cause is not known.

## tem_autofocus (1 turn, 160 s)
- Turn 1, pass 5/5 (2-17 nm). The same bracket on the objective lens, 4 um then 1.5 um at 3 mrad.

## center_c2_aperture, first version (4 turns, 663 s)
- Experiment (`explore4.py`, `explore7.py`, `explore8.py`): the beam centre moves linearly with intensity through
  crossover. A Newton step on the aperture that stops this movement leaves the aperture 0.30 units (6 um) from the
  true centre: the movement has a second cause.
- Turn 1, pass 0/2. Idea: measure the second cause with the aperture retracted. Error: "Aperture mechanism C2 is not
  retractable".
- Experiment (`explore9.py`): with the aperture at the true centre (found from the truth metric) the beam still
  moves by (1730, -1115) nm per unit of intensity, the same on seeds 1-3 within 2 %.
- Turn 2, pass 2/3. Change: that constant is the target of the Newton iteration. Seed 3 ended at 0.032.
- Turn 3, pass 1/3. Change: disc mask from the median lit level, tighter tolerance. Seed 3 improved to 0.016, seed 5
  failed: no whole beam on the camera at any intensity.
- Turn 4, pass 3/3 (0.002-0.005). Change: crossover from a V-fit of the beam radius; a beam partly off the camera is
  centred with beam shift and the scan repeated.

## center_c2_aperture, second version (3 turns, 1561 s)
- Reading the twin's source: in TEM the sweep is the sum of the aperture offset and of a beam off the C2 lens axis, and both
  scale alike with intensity, magnification and spot size. A TEM sweep alone cannot separate them. **The design comes from this
  reading, not from trial and error on images.** A vendor call that centres the aperture (`run_aperture_centering`) was not used.
- Turn 5, pass 7/8. The constant is gone: beam tilt from a focus wobble in TEM, aperture angle from the STEM disc at three
  camera lengths. Seed 12 ended at 0.0105 (limit 0.01).
- Turn 6, pass 9/10. Change: beam tilt from the median shift of the particles, because the fringes of a film edge pulled the
  correlation; only camera lengths with a whole disc; no move if the axis fit fails. Seed 8 ended at 0.0113.
- Turn 7, pass 16/16. Change: 1024-pixel frames for the axis fit.

## raster_count (1 turn, 165 s)
- Experiment (`explore10.py`, `explore13.py`, `an3.py`, `an4.py`): in focus the particles do not show; 5 um under focus
  each is a dark disc with a bright ring. Local-maximum counting over-counts 3-4 times (the ring gives several
  maxima); threshold and connected components give 123/128, 48/48, 136/136, 50/55 on four frames, stable for
  thresholds between 5 and 8 sigma.
- Experiment (`explore11.py`, `explore12.py`, `explore13.py`): the field that the twin renders is not centred on the
  stage position: 200-660 nm away, different after each move; a commanded move of 300 nm moved the field by 233 and
  274 nm. Aligning the projector with the EDMORE routine changed the offset from (224, -626) to (45, -622) nm.
- Turn 1, pass 3/3 (errors 0.4 %, 4.8 %, 1.2 %).

## raster_count, second version (third session, 1 logged turn, 214 s)
- Why the first version was no better than the answer 227: its tiles were placed with the stage reading, and the twin's stage moves
  0.84 +- 0.12 of the way. Found by reading the kit's advice ("register your images") and the twin's stage model.
- Frames of seeds 1 and 2 compared with the true particle list: at 7300x, 1.98 nm per pixel and 5 um under focus, the same dark-spot
  detector finds 98 % of the particles with 1 % false ones in a field of 8.1 um. One frame therefore holds the region and the start
  view, and no tiles are needed.
- Unlogged run on seeds 1-4: the start view is found within 1-2 nm of its true distance from the frame centre, though the stage ended up to 0.6 um from where it
  was sent. Seed 4: the stage axes came out 42 degrees from a right angle (wrong correlation peak), count 5 % off.
- Change: stage axes from the same picture matching. Unlogged run on seeds 4-16: 13/13, mean count error 0.7 %.
- Turn 2 (seeds 17-20, 24; another draw of the stage errors): pass 5/5, errors 0.4-2.9 %. Then frozen: `raster_count_rule.md`.

## find_particles, first session (no skill delivered)
- A match must be within half a diameter + 5 nm (10-65 nm) of the true position in specimen coordinates. The
  experiments above show that the image centre is hundreds of nanometres from the stage read-back and that the
  amount changes from move to move. Attempts to find the image-to-specimen mapping from the truth (`an1.py`,
  `an2.py`) gave no clear match. No skill was written; the task scores 0.
- Second look (reading the twin's code, no new skill): the offset is the twin's model of the
  stage (`instruments/talos_f200x_calibration.yaml`, section `stage`): the picture moves by a random 0.84 +- 0.12 of
  each asked move, the read-back shows the asked value, and the hidden difference accumulates over all moves of the
  session; stage Z adds 0.05 nm per nm of height error. Excluded as causes a skill could null: projector alignment
  (changed 224 to 45 nm in x only), defocus times beam tilt (16 nm for 5 um), image shift (zero at the start).
  The start move of the task alone (up to 4 um) leaves about 100-500 nm, against a 10-65 nm tolerance.

## find_particles, second session (1 logged turn, 338 s)
- Kit 32a3b28 grades positions in the frame that a skill sees, so the task became possible. The method was worked out in unlogged
  experiments with ground truth (scripts not kept), so one logged turn understates the work: 41 model calls.
- Turn 1, pass 8/8. One long exposure 4 um under focus, registered on the start view; directions of the stage axes from two moves.
- Two failures of the stress test were repaired before the final scoring.

## Cost
- First session: 9 logged turns, about 1500 s of twin time; 13 exploratory scripts, twin time not recorded (estimated 25-35 min). Second
  session: 4 logged turns, about 1900 s; about 20 exploratory scripts and the stress tests, estimated 2-3 hours of twin time.
- LLM calls and tokens: `llm_calls.csv`, one line per call, extracted afterwards from the record of the agent session.
  116 calls in the first session, 96 in the second (up to the final scoring); each is assigned to the task it worked on, by its description (our judgement; "shared" = several tasks).
  `python factory.py table` prints the summary per task.

| Task | Logged runs (with failures) | Model calls | Output tokens | Twin time |
|---|---|---|---|---|
| tem_autofocus | 1 (0) | 2 | 3,523 | 160 s |
| eucentric_height | 3 (1) | 10 | 19,348 | 508 s |
| center_c2_aperture | 7 (5) | 43 | 60,381 | 2,222 s |
| find_particles | 1 (0) | 41 | 57,928 | 338 s |
| raster_count | 1 (0) | 10 | 15,720 | 165 s |
| shared; scoring and write-up | - | 106 | 105,389 | - |

## Final scorings (no skill changed after any of them)
- Seeds 101-108: 0.608, references 0.205. Repeated later: 0.661, references 0.360.
- Seeds 301-308: 0.567, references 0.212. C2 aperture failed on 306-308 in a row; the same three pass on a freshly
  started twin (`fresh_twin_c2_306_3.json`). The twin keeps stage height, aperture and beam shift between seeds.
- References run after our skills on the same twin: 0.067 and 0.042 (`used_twin_reference_*.json`). Not a fair
  comparison, so they were run again on fresh twins.
- Development seeds 1-3 on a fresh twin: 0.549, C2 aperture 1/3 (`fresh_twin_skills_1_3.json`).
- `find_particles`, true particles placed with the stage reading: 0/8 pass (`reach_find_particles.log`).

## Newest kit (organisers' commit 32a3b28, twin EDMORE 2a342b2), skills unchanged
- The kit now gives every seed the same start, sets the defocus reading to 0, and grades positions and regions in the frame that
  a skill can see. Seeds 301-308: 0.549, references 0.348. Seeds 101-108: 0.548, references 0.372. Files `kit_32a3b28_*`.
- `center_c2_aperture`: 0/16. The constant LENS_SWEEP_NM is the twin's setting `intensity_beam_shift_nm: 2000`. The new start uses
  the misalignment level "slight", where the movement comes from the C2 lens off its axis instead. Earlier kit with
  TEM_TWIN_INTENSITY_SHIFT_NM = 2000, 1000, 0: 8/8, 0/8, 0/8 (`c2_lens_setting_*.json`). Not repaired.
- `find_particles`: the true particles in the frame of the skill now pass 8/8 (`kit_32a3b28_reach_find_particles.log`).

## Final scoring of the second version (no skill changed after it)
- Kit 32a3b28. Seeds 401-412, fixed before the new code was written, scored once: 0.866; the version before 0.544; references 0.350. Files `heldout_*_401_12.json`.
- `raster_count` 9/12 with the new folder and 12/12 with the old one: the skill file is the same. The true count of a seed differs between
  the runs (seed 405: 187, 237, 191), because `prepare` clears the hidden stage error with `twin.state={"calStage": ...}`, a key that the twin
  (EDMORE 2a342b2, `handlers.py`) does not accept.
- Stress tests: `stress_c2.json` 18/18 (final code), `stress_particles.json` 9/12.
- Fixed answers (`fixed_answers_401_12.json`): count 11/12, everything else 0/12.
- Twin started as the TEM-only application: the aperture skill stops with an error and leaves the aperture where it was.
- Not in `stress_particles.json`: two farther areas, (60, 35) and (-150, 90) um, gave no particles (0 found, 3 runs) during development
  and were replaced by the areas 35 and 40 um away. The first lies under a copper bar of the grid; the second is not settled.

## Kit 0a7f657 (the aperture test now starts with the beam on the C2 lens axis), same files, no skill changed
- Seeds 401-412, files `kit_0a7f657_*`: 0.871; the version before 0.552; references 0.372. C2 aperture 12/12, 0/12, 0/12.
- The usual alignment (our first aperture code with target zero, now `reference/center_c2_aperture.py`): 0/12, always 0.27 um off.
- `raster_count` 9/12 again: the twin draws its stage errors from a fixed random seed (`talos_f200x_calibration.yaml`, 20261126), so a
  repeat on a fresh twin gives the same errors. With seeds 7 and 8 there: 12/12 and 11/12 (`stage_draw_*.log`); `find_particles` with 7: 12/12.
  On the same regions the answer 227 passes 9, 12 (regions of the older version), 11 and 11.
- The ignored reset was checked directly: the hidden offset stays at (-3039, 666) nm after the kit's command (`stage_reset_ignored.log`).

## Third session: the aperture reference corrected, and the new raster_count
- **An error in our reference, not in a skill.** `reference/center_c2_aperture.py` (the usual alignment: move the aperture until the beam stands still
  while the C2 lens goes through crossover) ended 0.27 um off. Cause: hysteresis of the C2 lens. The code compared the beam at a low
  setting reached from above with a high setting reached from below; the twin shifts the beam by about 9 nm between the two
  directions, and the alignment cancelled that shift with the aperture. Proof on practice seeds 1-4 (`hysteresis_check.py`,
  `hysteresis_check.json`): with the directions exchanged the error changes sign ((-0.23, +0.14) um against (+0.23, -0.15) um); with
  hysteresis set to zero in the twin, or with both settings reached from below, it is below 0.01 um.
- The organisers do not publish the code of their own check ("a walk null ends at c2Aperture 0.0000", commit 0a7f657), so it
  could not be compared line by line. Our corrected version agrees with their number.
- Scored again on the same seeds 401-412, as the correction of an error: 12/12, at most 0.014 um off, 28 s
  (`kit_0a7f657_sweep_null_same_side_401_12.json`; the old result stays in `kit_0a7f657_sweep_null_401_12.json`). References: 0.555 with
  it, 0.372 with AutoAligner.
- By hand or by the factory: the correction, the new skill and the tests were written by the agent in the interactive session.
  Nothing came from the unattended loop.
- `raster_count`, seeds 501-548, scored once with four new stage draws (files `count_*_12.json`, summary `count_error.txt`): mean count error
  0.8 % [0.6, 1.0] against 5.6 % [4.4, 6.9] for the answer 227 on the same regions; the version before 6.3 % [5.1, 7.5] against 5.5 %
  [4.6, 6.5]. By the rule fixed before, the new file replaces the old one. (On seeds 401-412 with other draws the old pair was 8.0 and 7.7 %.)
- Seeds 401-412, kit's own draw: 12/12, 44 s, mean error 1.4 %; the answer 227 passes 12/12 there too. Total 0.919, with the other four
  skills as scored before (the new skill was run alone on a fresh twin).
- Other specimens (`stress_count.json`): 12/14; lacey carbon 0/2, the strands are counted as particles. Not repaired.
- Model calls of this session up to the freeze: 29 (17 for `raster_count`, 24,060 output tokens). `python factory.py table` has the new totals;
  the table under "Cost" covers the first two sessions.

## Check of the references, and a new scoring of everything together
- After the hysteresis error we looked for faults of the same kind in the other references that we wrote. Two were found, both our mistakes:
  `raster_count` took its frame near focus, where 8 nm gold hardly shows, and counted noise (2.9 times the true number); `find_particles`
  did not close and fill the dark outlines of thin cubes (1 in 10 of the large round particles found, F1 about 0.2).
- Repaired with practice seeds only. Count: 5 um under focus, 2048 pixels: 12/13 on seeds 1-13. Particles: threshold 3.5 instead of 5, gaps closed, holes
  filled, specks opened; chosen on stored frames of seeds 9-14; 5/5 on seeds 1-5. The old scorings (`kit_0a7f657_reference_401_12.json`)
  contain the faults. EDMORE's AutoAligner for the aperture is now in `reference_published/`.
- Seeds 601-624 were never used before. All five skills together, on two fresh twins (601-612 and 613-624), files unchanged since the freeze: 24/24 each
  (`heldout_skills_*`); first version 24, 24, 0, no skill, 24 (`heldout_first_version_*`). The computer was overloaded (load about 28 on 24 threads):
  skills 0.867, first version 0.520.
- Because the score contains the run time, the same files were run a second time, side by side with the corrected references, two twins at a time, load
  about 24 (one-minute peaks to 40) (`final_skills_*`, `final_reference_*`): skills 0.911, references 0.796 (focus 20/24, height 20/24, aperture 24/24, particles 15/24, count 24/24). For the skills this repeats seeds already scored; the references saw these seeds here for the first time.

## References as a competent user would write them, and the lead is gone
- Question asked: is any reference still weaker than what a user of AutoScript writes in an hour? Three were. No skill was changed.
- Focus and height: the twin has the manufacturer's beam-tilt autofocus (`run_beam_tilt_auto_focus`); our references were the organisers' example and
  EDMORE's AutoAligner, which makes that call once. Practice seeds 1-24 and 33-40: one call with the stage height 32/34, repeated until the height
  no longer changes 34/34, AutoAligner 26/30. Focus: one call to 2 um under focus and 2 um back 37/39; repeated until stable 23/24; with a retry when the
  call reports no contrast 10/10. Asked to stop in focus itself, the call can fail for lack of contrast, 0.4 to 1 um away.
- Particles: needles were sized by the circle of equal area, while the truth (EDMORE `components.py`, line 327) is the sphere of equal volume. On stored
  frames of seeds 9-16, all six requests (48): passed 31 as it was, 39 with the volume for needles, 44 with closing adapted to the size, 48 if the
  remaining offset of 8-10 nm between the start view and the wide frame is removed. Now registered by template matching; 18/18 on seeds 1-18.
- Protocol fixed before the run: seeds 701-730; seeds shuffled within each task, same order for both sides; both sides start each case at the same moment, each on
  its own fresh twin (`score_pair.py`); checks first, then score; bootstrap over independent groups (`compare_pair.py`); the first run counts.
- Result (`pair_skills_701_30.jsonl`, `pair_reference_701_30.jsonl`; 24 threads, load 8-14, no crash, nothing repeated): skills 150/150, score 0.939; references 148/150,
  0.946. Difference in checks 1.3 points [0, 3.3], in score -0.007 [-0.020, 0.013]. The two failures: focus 145 nm (seed 719), height 0.86 um (seed 711).
- The skills themselves were faster than in the runs before (score 0.867 and 0.911 with the same files) because the computer was less busy.
- Not done: the references on the other specimens of the stress tests, and the unattended loop up to a written skill.
