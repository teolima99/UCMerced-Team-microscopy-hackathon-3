# 1.12 Notes

## What changed from the first version

| | the first version | Now | Why | Where (`results/`) |
|---|---|---|---|---|
| Scores of the 40 scans | 64.2 to 89.6 | 60.7 to 81.2 | The two fixes below | `scores.csv` |
| Average of two scans ranked above each single scan | 7 of 20 | **20 of 20** | Same fixes; plain forward-backward correlation also gives 20 | `real.txt`, `reward.json` |
| Mean score of files A, B, C | 79.7, 74.2, 69.3 | 69.6, 69.8, 69.7 | The trend was drift: A files are mostly the first of a run | `scores.csv` |
| Network, artificial defects, session Diana held out | 83.2 % | 82.4 % | Same code trained again; from the fourth to the seventh pass it moves between 82 and 90 % | `network_retrained.json` |
| Network on a rounder tip | not tested | not seen at + 20 nm | With 80 nm more radius it calls 2 % of the patches "blur" and 37 % "double tip"; "unmodified" falls from 96 to 61 %. So it reacts to a very blunt tip, with the wrong name. At + 20 nm it sees nothing (94 % "unmodified") | `network_physical_faults.txt` |

## Other controlled faults

Change divided by the scan-to-scan spread; means of 40 scans (`degrade.txt`). The grade is the repaired score.

| Fault | Grade | Noise | Sharpness | Forward-backward correlation | RMS roughness | High-frequency floor | First score |
|---|---|---|---|---|---|---|---|
| Noise x 1.5 | -10.9 | **9.7** | 0.0 | -11.8 | 6.4 | 8.7 | -0.7 |
| Rounder tip, radius + 20 nm | -0.2 | 0.0 | **-7.1** | -0.7 | -3.2 | 0.2 | 0.0 |
| Flat end, radius 5 nm | -4.1 | 0.0 | **-31.8** | -4.4 | -16.1 | 0.1 | -0.3 |
| Noise x 3 | -32.0 | **38.6** | -0.1 | -46.7 | 36.0 | 25.3 | -2.7 |
| Rounder tip, radius + 10 nm | 0.0 | 0.1 | -2.5 | -0.2 | -0.7 | 0.4 | 0.0 |
| Rounder tip, radius + 80 nm | -2.5 | 0.1 | **-31.8** | -3.8 | -14.6 | -1.8 | -0.3 |
| Flat end, radius 2 nm | -0.9 | 0.0 | **-9.4** | -1.3 | -5.5 | 1.4 | -0.1 |
| Feedback delay + 4 nm | -9.9 | 0.0 | 0.0 | -6.5 | -17.2 | -1.4 | -0.4 |
| Double tip, equal heights | -5.1 | 0.0 | 1.6 | -3.9 | -14.3 | 2.7 | -0.2 |

The smallest detail above the noise (nm) also reacts to noise (7.2 at x 1.5) and to the tip (5.0 at + 20 nm), but as an alarm it finds only 6 and 5 of 15 scans, so it cannot replace the two numbers. RMS roughness finds the + 20 nm tip in 5 of 15.

## Open questions about the data

- **The letters A, B, C in the file names do not look like quality groups.** They agree with the stored positions, also called A, B, C, in only 24 of 40 files. The images side with the stored ones: 35 pairs of one run and position correlate (0.20 to 0.91), the other 105 do not (0.05 at most). What did the operator mean by the letters?
- **Are Albert, Bob, Diana and Clara four probes?** Calibrations differ, the probe identifier does not. Clara reads 0.45 less sharp than Bob, like 10 to 20 nm more radius in our simulation. Electron images of both tips would test this.
- **Where are Bob's scans 9 to 18?**
- **Is a slower feedback the cause of the delay?** It grows (2.6 to 6.0 nm) with deflection sensitivity (178 to 373 nm/V): fewer volts per nm at fixed gain.

## The grade in code

`quality(level(f), level(b))['score']`, heights in nm (`real.py`, `grade_test.py`). Keep its own alignment of the two images: see "Why we believe it" in the README.
