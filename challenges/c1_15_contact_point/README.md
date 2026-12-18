# 1.15 Contact point in force curves, without a ground truth

**Newer version: [two methods made into one](../c1_15_joint_contact_point/README.md), which replaces the fit below as our contact point.** This page is the earlier study.

> **In one sentence:** where does the tip first touch the surface? **On the real curves of Nanosurf's own probe WM0.8PTD this older fit fails**: 63 % and 74 % of the curves of two maps are ambiguous. On the slow lever it was developed on, a contact fit that includes the swinging of the cantilever errs by 2.9 nm in a separate simulator (best simple marker 4.6 nm) and has a typical uncertainty of 5-9 nm on 7 real maps.

The [one-command report](../c1_13_15_wavemode_report/README.md) uses the newer method, not this fit.

| | |
|---|---|
| Status | partly solved: consistent on one slow lever, does not transfer to WM0.8PTD |
| Data | real, no truth. Development: 7 WaveMode recordings of **one place** of a PS-LDPE blend. Test: 2 maps of an SBS-PS blend, WM0.8PTD, 10 and 18 kHz. Simulated: two simulators with known contact |
| Please check first | on the **soft** areas at 18 kHz the force starts to grow gently before the steep rise. What is it? |

## The failure on WM0.8PTD
The same pixels in the two scans; samples of 612 per period. No map has a known contact.

| | PS-LDPE, 7 maps | SBS-PS 10 kHz | SBS-PS 18 kHz |
|---|---|---|---|
| Curves flagged as ambiguous | 0-6 % | **63 %** | **74 %** |
| Fit: two scans differ by, rank correlation | 2-3, 0.82-0.95 | 9, 0.41 | 19, 0.07 |
| Dip minimum: the same | - | 4, 0.68 | 6, 0.79 |
| Hertz fit: the same | - | 6, 0.63 | 4, 0.85 |

Simple markers repeat better there, but repeating is not being right: the dip minimum is another point.

**Our simulations did not warn us, and their numbers for this probe do not count.** They gave 1.5 and 1.7 nm, but on curves unlike the real ones: dip and ringing were 2 to 25 times too large. Of the simulated curves, 44 of 8,573 (10 kHz) and 0 of 7,598 (18 kHz) look like real ones in peak, dip and ringing.

**What we found about the cause** (`why_new_probe.py`; the method was not changed):
- **Stiff areas: largely understood.** With signals of the real size the simulator fails too: 54 % and 48 % of the stiff curves are flagged (real: 64 % and 70 %), and one in ten is wrong by more than 35 nm. The tip sinks so little that the contact law has nothing to hold on to.
- **Soft areas: not explained.** There the simulator flags only 12 % and 19 % (real: 62 % and 79 %). At 18 kHz nearly all soft curves ask for a *repulsive* force where the model has attraction.
- **No repair found:** a height factor changed by 5 % (`results/height_variants.txt`), a flat-ended tip, stronger damping. A cone halves the soft curves without any solution at 18 kHz (92 to 48 %), not enough. Ignoring the stored phase flags fewer curves, but also in the simulator, where ignoring it is wrong.
- **Not tested:** a sticky neck, a water layer, air squeezed under the cantilever, a drive that changes near the surface.

## The problem
The contact point sets zero indentation, so its error goes into the elastic modulus. In air, attraction makes the cantilever **jump** to the surface. Two points are often confused: **first touch**, when the gap closes (**our contact point**), and the **end of the jump** (the "dip minimum"), when on a soft surface the tip is already inside: 2-5 nm on polyethylene of about 100 MPa (Morozov 2024).

## What we did
1. **The dynamic fit** (`methods.py`): attraction, Hertz contact and drag pass through the equation of motion of the cantilever, so the jump and its ringing are part of the model. Nothing is trained.
2. **A simulator** (`sim.py`) that shares this physics, and a **second one** (`independent.py`) that does not: two bending modes, van der Waals attraction, a contact that relaxes, a height known only within 3 %.
3. **Uncertainty:** how far the answer moves when the model changes. Above 5 samples a curve is flagged.

## Results on the slow lever
**Simulated**, distance from the true surface in nm, median / 90th percentile; lower is better:

| Estimator | Same physics as the fit | **Independent** | Independent, only curves that look real |
|---|---|---|---|
| dip minimum | 12.9 / 47 | 12.9 / 57 | 11.1 / 39 |
| fastest fall (Morozov) | 10.8 / 52 | 4.6 / 44 | 2.5 / 29 |
| Hertz fit | 9.4 / 223 | 15.5 / 252 | 12.0 / 245 |
| **dynamic fit** | **2.1 / 6.4** | **2.9 / 7.0** | **2.0 / 5.2** |

8,000, 527 and 496 curves. The simple markers are tuned in the first two columns. **On realistic curves the fastest fall is nearly as good in the median;** the gain of the fit is fewer large errors.

![Contact map, its uncertainty, the material, and example curves](c115_real.png)

*PS-LDPE, 20 um (data: Nanosurf). In the soft matrix the fit (circle) sits where the fall begins; the dip minimum (cross) comes 10-15 samples later.*

- Single unknown effects in the simulator: 2.2-3.4 nm. **Adding what the fit leaves unexplained on real curves: 5.5 nm** (Hertz fit 17).
- **The stated uncertainty is a typical error, not a limit:** it holds 68 % of the truths, 92 % at twice its value.
- A small neural network reaches 2.0 nm in the first column but lands after the dip on three real maps: not used.

## Limits and open doubts
- **No truth on real curves.** A soft standard of known modulus with a known tip would give one. First touch is our choice, for indentation and modulus; either definition is fine if it is stated (confirmed by Nanosurf).
- **One term was added after looking at the PS-LDPE curves:** a background linear in the height.
- **If the surface rises before touch**, first touch is higher than the undeformed surface.
- **No elastic modulus:** in PS-LDPE the tip sinks 60-160 nm, too deep for the law of a 10 nm sphere.
- **The closest rival was not run:** Morozov (2026), trained on 48 million simulated jumps, reports about 0.02 nm in simulation; his real curves have no truth either.

## How to run it
Install `../c1_13_15_wavemode_report/requirements.txt`. Files from the [challenge Drive folder](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs); full names of the two WM0.8PTD maps in the report README. The 7 PS-LDPE files go in `data/1.13-15/`; run `calibrate.py` and `extract.py` of 1.13, then `python run_sim.py 40000 5000` (15-35 minutes), `python stress.py 1500`, `python apply_real.py`.

`python independent.py SLOW.nhf WM08_10kHz.nhf WM08_18kHz.nhf` and `python why_new_probe.py` with the same files (SLOW = the PS-LDPE file ending in 12-31-40), 10-20 minutes each: saved in `results/`. All were run from a clean copy.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Morozov 2026, [doi 10.21122/2220-9506-2026-17-1-77-86](https://doi.org/10.21122/2220-9506-2026-17-1-77-86); Morozov 2024, [doi 10.17072/1994-3598-2024-3-67-74](https://doi.org/10.17072/1994-3598-2024-3-67-74) (in Russian, read).
- Gunstheimer et al., *Small* 2025, [doi 10.1002/smll.202507640](https://doi.org/10.1002/smll.202507640): WaveMode; they fit the contact on the way back.
- Data: Héctor Corte-León and Hans Gunstheimer (Nanosurf). Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
