# 3.1 Setting tapping-mode AFM by itself on the Asylum digital twin

> **In one sentence:** one program does the five tasks from height, amplitude and phase alone; on six samples never used before it lowers the median largest push from 21 nN (the twin's standard settings) to 0.97 nN, with an image error that is no worse (1.8 against 1.9 nm).
>
> **0.97 nN is a result on the twin only.** It lies below the 1-2 nN under which a microscopist of the team does not trust forces on a real instrument. Nothing was tried on a real microscope.
>
> **The five tasks:**
> 1. **Best image under a force limit: solved on the twin,** 0.97 nN; the 5 nN limit is our choice.
> 2. **Stable repulsive state at the lowest force: not solved.** The stable answer, with the standard probe, pushes **harder than the standard settings: 54 against 34 nN** in the median of 12 samples. A stiffer probe pushes with 2.6 nN but is **not stable**: the amplitude swings by 9 %. A search with three probes found no stable setting that is gentler than the standard settings in the median. Driven below resonance, the standard probe holds a net push on 10 of 12 new samples, at the same push as our search (29.7 against 34.0 nN).
> 3. **Fastest attractive scan: partly.** 5.25 Hz in the median, but no faster than 1 Hz on 10 of all 30 samples.
> 4. **Self-tuning feedback: it runs, but brings no gain** over the standard setting.
> 5. **Tip radius: standard probe only,** median error 7 %, worst 26 %.

| | |
|---|---|
| Status | partly solved, see the list above |
| Data | simulated: the organisers' twin |
| Please check first | would you call the state of the striped image below repulsive imaging, or a tip that sticks and frees itself? Free amplitude 1.4 nm, 26 N/m |

![height of the same sample in tasks 1 and 2, the amplitude along one line, the spread of the amplitude against the gain, and two force curves](stability.png)

*Top: the first of the six live samples (not picked), task 1 with the standard probe, task 2 with the stiffer one, and the amplitude along one line. Bottom: our failure, no gain we tried makes the stiffer probe steady, and force curves of the two probes.*

## The problem
In tapping mode the tip oscillates and touches the sample lightly. The operator chooses the free amplitude, the setpoint (amplitude kept while scanning), the gain and the scan rate. The tip can be *attractive* (pulled, gentle) or *repulsive* (pushing).

**What the program uses:** height, amplitude and phase, the tune, and the probe's stiffness; channels the organisers do not allow are removed first (`test_blind.py`). True surface and forces served only to choose settings on practice samples and to score.

**The organisers' score:** largest push in the image; height error against the true surface after a plane fit.

## Live test of the five tasks
Six new samples, random steps, moduli and roughness, 32 lines, one run each, all counted. Samples and pass criteria were written first. Median [smallest, largest]:

| | Largest push, nN | Height error, nm | Attractive pixels | Spread of the amplitude, % | Rate |
|---|---|---|---|---|---|
| Standard settings | 21 [5.1, 256] | 1.9 [1.1, 11] | - | 0.2 [0.1, 1.0] | 1 Hz |
| **Task 1** | **0.97 [0, 2.2]** | 1.8 [0.5, 10] | 100 % | 0.6 [0.2, 13] | 1 Hz |
| **Task 2, standard probe: stable** | **44 [18, 148]** | 2.2 [0.9, 9.1] | 0-0.3 % | 0.4 [0.1, 1.9] | 1 Hz |
| Task 2, AC160 probe: **not stable** | 2.6 [2.4, 2.8] | 1.3 [0.6, 4.5] | 0.4-2.0 %; **39 % on TipCheck** | **8.9 [8.5, 9.3]** | 0.5 Hz |
| **Task 3** | 1.2 [0, 2.8] | 1.9 [0.6, 10] | 100 % | 2.9 [1.4, 14] | **5.25 Hz [1, 10]** |

Spread: standard deviation in % of the mean; the 13 and 14 % are TipCheck, a surface with sharp spikes 110 nm high. The standard settings push with 8.6 nN [3.7, 278] when driven exactly at resonance, and with 42 nN [20, 45] on the AC160.

## Task 1: best image under a force limit
Standard probe (3.4 N/m): one fixed setting without a search, 14 nm, setpoint 75 %, gain 30, 1 Hz, chosen on two practice samples. Stiffer probes: amplitude divided by the stiffness, setpoint 55 %.

Earlier scans, standard settings at resonance: on 10 new samples the push falls from 33 [3.6, 136] to 0.9 [0, 2.7] nN. On the first 16 samples, in the figure: standard settings 31, our simplified copy of the published method 1.4, our search that reads the force 0.8, the fixed setting 0.7 nN. The copy lacks its authors' amplitude limits, so it does not judge their method.

The height error stays within 4 % in the median. Most of it, 81 % [13, 91], is the shape of the 25 nm tip (`tip_share.py`, our estimate).

**Stiffer probes** (26, 42 and 85 N/m, 20 scans): 3.5-3.7 nN in the median, under 5 on 20 of 20, but mostly repulsive by the phase and **not steady**, spread 5-16 %.

![push, pull and height error, sample by sample](result.png)

## Task 2: repulsive state at the lowest force
**The gentle answer** (AC160, 26 N/m, 1.4 nm, setpoint 45 %, after Santos 2013) is repulsive by the phase only, on no pixel by the mean force. It is not stable (`gain_check.py`, practice samples):
- **Not the gain.** It is at the twin's limit of 100; lower gains, down to 10, give a spread of 9 to 42 % on two samples and 6-17 % on a flat surface.
- **We think, without proof, that it is the state itself.** Near the surface the amplitude falls from 100 % to about 0 at once, and comes back only 2.6 nm higher: the tip sticks, and no height gives a steady 45 %. This does not explain everything: at 4 nm the loop still swings by 7 %, although the curve falls smoothly to 55 %.

**Is there a stable state in between? We found none** (`stable_search.py`). Criteria written first: spread at most 1.5 %, repulsive by the phase on at least 95 % of the pixels, no jump of the approach curve at the setpoint.
- **Curves on a flat surface:** both stiffer probes (AC160 at 2-60 nm, AC55 at 2-25 nm) are attractive at every steady height. The standard probe has a steady repulsive state at 80 nm, not at 70 nm.
- **Images of two practice samples:** no AC160 setting passes (6-60 nm). The standard probe passes from about 60 nm up, with at least 51 nN on one sample and 171 on the other. The AC55 was not imaged.
- **Six new samples,** one run each, 20 lines, the best practice setting (70 nm, setpoint 30 %, gain 10, 0.5 Hz) fixed before:

| | Median push, nN | Stable and repulsive on |
|---|---|---|
| Standard settings | 63 [5.1, 193] | not judged |
| The program's search | 88 [12, 426] | 5 of 6 |
| The best practice setting | 56 [6.8, 415] | 3 of 6 (5 needed; one misses by 1.501 against 1.5 %) |

So the program keeps its search. Over all 12 samples it pushes less than the standard settings on 5 of 12. These are a force reference, not a rival answer to task 2: in the live test, driven at resonance, they were attractive on 95-100 % of the pixels. Not tried: larger amplitudes with the stiffer probes, or other probes.

**Driven below resonance** (`below_resonance.py`, amplitude and phase only). Driven 4 half-widths below resonance with a short setpoint search, the standard probe gives a stable state with a net push on 10 of 12 unseen samples (not on TipCheck, 89-90 % of the pixels) at the same push as our present search (median 29.7 against 34.0 nN, ratio per sample 0.92, interval 0.77 to 1.09), and with a net mean force where the search is repulsive by the phase only (10 against 6 of 12); the tip follows the surface more slowly (features shifted 1 to 6 pixels more). Two blind tests of six samples, seeds and rule written first, method unchanged, all images counted (`results/below_resonance_tests.json`, `below_resonance.png`). Net push = the twin's mean force, which the method does not read; its own rule misses the failures. auto.py keeps its search: no shown gain in push, a slower loop, and TipCheck fails there too (spread 1.9 %). On two soft practice surfaces no setting of 58 tried kept a net push below a median of 12-14 nN: an observation, not a physical floor.

## Tasks 3, 4 and 5
- **Task 3.** The program goes faster while the phase stays attractive and trace and retrace agree within 0.5 nm, else 1 Hz. On the 24 samples before the live test the median is 2.75 Hz [1, 10] (15 faster than 1 Hz). On 3 of the 19 where it found a setting the push passed 5 nN (worst 19).
- **Task 4, no gain.** The default gain gives an amplitude error of 0.40 % at 1 Hz and 1.8 % at 4 Hz, our tuning 0.40 and 1.7 % (12 samples).
- **Task 5, from 15 force curves.** On the eight random samples and tip radii of the live test (7 %, worst 26 %), always answering 25 nm gives 23 and 110 %. With another lever or tilt the worst error was 53 %: below a quality factor of 100 the program calls its answer rough, and it refuses stiffer probes.

## Limits and open doubts
- **Small amplitudes (0.5-2 nm, stiffer probes):** on the twin the push stays the same when the sample is 700 times softer. The organisers confirm that the twin behaves properly there; we do not know if this holds on a real sample.
- One pixel decides the largest push. The largest pull, not scored, is about 3.6 nN with our setting (standard settings: 9); a microscopist of the team finds this reasonable, which is an opinion, not a proof.
- All settings were chosen with a 25 nm tip.
- There is no water in the twin; on a real tip with water the trend used in task 5 may reverse (Novak 2024).

## How to run it
**Set one variable only, `AFM_TWIN_KEY`, the key of your account.** Asylum's `afm_client.py` must be in this folder.

```
pip install -r requirements.txt
export AFM_TWIN_KEY=...       # your key
python auto.py --task 1       # 1 to 5; works on the sample, probe and scan range now set on the twin
```
It changes none of these, takes about 2 to 12 minutes, and writes settings and image to `auto_out/`. For the gentle, not stable answer of task 2 add `--probe AC160`. In words: [RECIPES.md](RECIPES.md) (not tried by hand).

From the saved results, without an account: `live_test.py`, `score.py` (tasks 1, 3), `new_probe.py` (stiffer probes), `small_state.py`, `gain_check.py`, `stable_search.py` (task 2), `tip_report.py`, `tip_image.py` (task 5), `flat_check.py` (forces). The first and `stable_search.py` repeat their tests on the twin with `run DIR`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Published method: Liu, Proksch, Bemis et al., [arXiv 2408.04055](https://arxiv.org/abs/2408.04055); reward from [spmsimu](https://github.com/RichardLiuCoding/spmsimu) (MIT).
- Small amplitudes: [Santos 2013](https://eprints.whiterose.ac.uk/80885/), Appl. Phys. Lett. 103, 063702. Tip wear and water: [Novak 2024](https://journals.ioffe.ru/articles/viewPDF/58910), Tech. Phys. Lett. 50 (8).
- Formula of the push: Hu and Raman, Appl. Phys. Lett. 91, 123106 (2007), from [Raman's lecture 18b](https://nanohub.org/resources/10015/download/2010.11.04-ME597-L18b-Raman.pdf). Probe of 42 N/m: [PPP-NCHR](https://www.nanosensors.com/PPP-NCHR). Twin: Oxford Instruments Asylum Research.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
