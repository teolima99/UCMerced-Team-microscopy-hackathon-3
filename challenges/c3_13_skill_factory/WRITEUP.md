# A skill factory for the electron microscope: one page

Challenge 3.13, UCMerced-Team. Language model: Claude Opus 5.5, through a paid API.

**Idea.** A language model that drives a microscope live is slow and does not repeat itself. We use it only to write procedures. The result is plain Python
skills that use the manufacturer's scripting calls and run with no model inside.

**How the factory works.** The model starts from an empty folder with the organisers' description and the test of one task. It has two tools. *Experiment*: run code
on the simulator, where it may read the hidden truth, as the challenge allows. *Test*: run the whole skill on 5 practice cases and, if all pass, on 10 cases it never saw.
Failures go back to the model, which repairs and tries again with ten other cases. Ten of ten ends the start; 15 tests, 70 calls or $15 end it as failed.
Nobody answers the model. Its code runs in a sandbox without network, and a skill that asks for the truth is refused.

| Task | Iterations (tests), first start | Model calls | Output tokens | Simulator time | Passed: first start, repeats | Final cases |
|---|---|---|---|---|---|---|
| tem_autofocus | 1 | 8 | 5,600 | 5 min | yes, 4 of 4 | 29/30 |
| eucentric_height | 2 | 12 | 17,666 | 9 min | yes, 4 of 4 | 30/30 |
| center_c2_aperture | 1 | 14 | 14,193 | 13 min | yes, 4 of 4 | 30/30 |
| find_particles | 15 | 48 | 195,735 | 101 min | **no**, 3 of 4 | 0 |
| raster_count | 2 | 23 | 38,005 | 17 min | yes, 4 of 4 | 30/30 |

All 28 starts took 534 calls and $35.59. Two starts were disturbed by faults of ours and repeated. The organisers' simulator changed between the first
starts and the repeats. `factory/log` holds every call, test and case.

**Result.** On 30 new cases per task the first starts score **0.768**, with 0 for the particles: less than simple references (0.943) and than our skills from
earlier interactive sessions (0.919). On the four solved tasks they pass 119, 118 and 117 of 120 checks: level, not better.

**What was hard**
- *Particles.* The first start stitched nine frames and spent 15 tests on it. With the same prompt, start 3 took one wide frame 8 um under focus and
  passed at its first test. So a single start says little, and the success rate says more. We report the failed first start as the result.
- *Counting.* Five of the six count starts first failed the same practice case: it starts over focus, where small particles look bright or vanish.
  Each found the cause by experiment and added its own cure.
- *Our own faults.* A memory limit that was too tight looked to the model like an error of its skill, and it spent six tests on it.

**What the numbers show, and what not.** A model left alone writes four of five procedures from nothing, for $0.22 to
$1.34 each. A person with the manufacturer's autofocus and textbook image analysis gets as far. The count is an easy check: the answer 227,
without looking, passes 29 of 30. Particles pass with a thin margin (F1 0.62, limit 0.60). Some skills hold numbers learned with the truth, such as the image
rotation; they must be measured again on another microscope. On lacey carbon the later particle skill failed in both cases we tried. Nothing was tried on a real microscope.
