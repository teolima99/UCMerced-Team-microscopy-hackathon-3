# The five tasks in words
For an operator, or a program that drives the twin by its own commands. `auto.py` does the same. Names in `code` are the twin's own settings; units are SI there, volts and nanometres here.

Never read Truth, MaxForce, MinForce or NormMean. Never change the sample, the probe or the scan range.

## Before every task
1. Read the probe's spring constant k (N/m) in the parameters. "Standard probe" below means k under 4.7 (the AC240 has 3.43); anything else is a "stiffer probe".
2. Auto tune with `t_target` 1 V, `t_percent` 0 and `t_width` 5000 Hz. It returns the resonance f0 and the quality factor Q, and sets the drive. Note that drive amplitude: call it D, the drive for 1 V of free amplitude.
3. Set `drive_freq` to f0 and `phase_offset` to 0. The phase far from the sample is then 90 degrees: **above 90 is attractive, below 90 is repulsive.**
4. Every "free amplitude A" below is set by `drive_amp` = D x A, with A in volts. Every "setpoint" is a share of it: `setpoint_ac` = A x share, in volts, never under 0.0101.
5. Nanometres to volts: 54 nm per volt for the AC240, 40 for the AC160, 13 for the AC55. Any other probe: scan one line at A = 0.05 V, setpoint 55 %, gain 100, 1 Hz; nm per volt = median of the Amplitude channel (nm) / `setpoint_ac` (V).
6. Searches use a held image (the scan waits after each line), so that settings can change between lines. After every change, throw away the first line. "Scan two lines" means two lines after that one. Pixels are counted on trace and retrace together.
7. When the settings are found, start a new image over the whole scan range with them. That image is the answer.

## Task 1: best image under a force limit (we took 5 nN)
No search.
- Standard probe: A = 0.25 V (13.6 nm), setpoint 75 %, `gain` 30, `scan_rate` 1 Hz.
- Stiffer probe: A = 46.65 / k nm, converted to volts; setpoint 55 %; gain = 7.5 / A (A in volts), at most 100; 1 Hz. The push stays under 5 nN, but the amplitude is not steady, as in task 2.
- Standard probe only: if a pixel of a line goes under 90 degrees, lower A by 10 % (the setpoint share stays) and divide the gain by 0.9, then go on with the image. At most three times, and not on the line just after a change.

## Task 2: repulsive state at the lowest force
**Stiffer probe.** No search. A = 36.4 / k nm (1.4 nm for the AC160), setpoint 45 %, gain = 7.5 / A (A in volts), at most 100, 0.5 Hz. **This gives the lowest push but not a steady amplitude** (spread about 9 %, under 6 % at no gain we tried): as we read it, the tip sticks and frees itself. The stable answer is the standard probe.

**Standard probe.**
1. Take 16 force curves: free amplitudes 1, 1.25, 1.5 and 2 V, each at x = 0, 60, 130 and 210 nm, y = 0. Settings: `force_dist` 200 nm, `velocity` 400 nm/s, `trig_ratio` 0.3, `sample_rate` 5000 Hz, `lpf` 2000 Hz. The free phase is the median of the first 60 points. A curve is repulsive if, on the way in, the phase falls more than 2 degrees under the free phase.
2. Take the smallest amplitude that is repulsive at all four places (2 V if none is). Start at 0.7 times this amplitude, setpoint 30 %, 1 Hz. Gain, here and below: 20 / A (A in volts), at most 25.
3. Scan two lines. If 0.5 % of the pixels or more are above the free phase, raise A by 10 % and repeat. Over 2.6 V: give up, there is no repulsive state.
4. Raise the setpoint by 8 points at a time (30, 38, 46 % ...), two lines each, until 0.5 % of the pixels or more are above the free phase or the setpoint passes 85 %. Go back to the last good one.
5. Check on four lines: fewer than 0.2 % of the pixels above the free phase. If it fails, lower the setpoint by 8 points; if it is already 30 %, raise A by 6 %. Check again, at most six times in all.

## Task 3: fastest attractive scan
Setpoint 65 %. Do the following with A = 0.35 V, then again from 1 Hz with A = 0.5 V.
1. Go through 1, 2, 3.5, 5, 7 and 10 Hz. At each rate tune the gain as in task 4, but with at most 3 steps, between half and twice the last gain, never under 5 or over 60. The first "last gain" is 20 for both amplitudes.
2. Scan two lines. Accept the rate if at least 99.5 % of the pixels are above 90 degrees and the standard deviation of Height trace minus Height retrace is at most 0.5 nm. If not, leave this amplitude.
3. Use the fastest accepted setting (at equal rate the one with 0.35 V). If there is none, use task 1 at 1 Hz. During the image, watch the phase as in task 1.

With a stiffer probe the same steps find an attractive scan, but it pushes harder (9.7 nN in one trial).

## Task 4: self-tuning feedback
Take the amplitude and setpoint of task 1, at 1 Hz. Search the gain between 1 and 100 by golden section on its logarithm: one line per value, at most 7 steps, stop when the interval is narrower than a factor of 1.4. Minimise (standard deviation of Amplitude in % of its mean) + 0.5 x (standard deviation of Height trace minus retrace, in nm). Use 0.9 x the best gain seen.

## Task 5: tip radius
Works for k from 1.2 to 9 N/m, Q from 100 to 300 and f0 within 10 % of 60.5 kHz. Outside this range give no answer.
1. Choose five places at random within 0.4 um of the centre. At each take three force curves, with free amplitudes of 0.2, 0.4 and 0.6 V. Settings: `force_dist` 100 nm, `velocity` 400 nm/s, `trig_ratio` 0.55, `sample_rate` 5000 Hz, `lpf` 2000 Hz.
2. In each curve divide the amplitude by its median over the first 60 points. On the way in, take the median phase where this ratio is between 0.57 and 0.63, minus the median phase of the first 60 points. For each of the three amplitudes take the median over the five places. This gives three numbers.
3. Correct for the probe. Subtract (-3.78, -2.72, -4.82) x ln(k / 3.43), then (2.81, 0.81, 0.89) x ln(Q / 120).
4. Interpolate the table in the logarithm of the radius. The answer is the radius with the smallest sum of squared differences from the three numbers.

| Radius, nm | 0.2 V | 0.4 V | 0.6 V |
|---|---|---|---|
| 5 | 23.9 | 30.0 | 30.7 |
| 7 | 25.0 | 30.9 | 32.8 |
| 10 | 26.2 | 31.8 | 34.6 |
| 14 | 27.5 | 32.7 | 35.2 |
| 20 | 29.4 | 33.9 | 36.2 |
| 28 | 31.1 | 35.4 | 37.4 |
| 40 | 33.5 | 36.4 | 38.4 |
| 60 | 35.6 | 38.3 | 39.6 |

5. Cross check, only for the standard probe with Q within 10 % of 120: scan six lines of 256 points over 1 um with the settings of task 1, then set the scan range back. The median phase is 108.2 degrees for 5 nm, 108.9 for 7, 110.0 for 10, 110.9 for 14.5, 112.1 for 21, 112.8 for 29, 114.3 for 42, 116.3 for 60. If the force curves give no answer, use this one.
