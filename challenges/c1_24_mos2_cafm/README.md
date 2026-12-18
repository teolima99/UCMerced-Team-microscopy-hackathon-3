# 1.24 Following defects in MoS2 through a bias series of current maps

> **In one sentence:** can a program follow a defect through drift and through voltages where it cannot be seen, and give its current-voltage curve beside that of the surface? Yes for the two defects of the 86 nm scans, only partly for the 10 nm scans. Test on artificial defects, as strong as a real one, written into real scans: position right within 2 nm in 92 % of the scans (a threshold on each scan: 57 %), in 69 % if the shape is not the one our filter expects. A second, simpler tracker of ours is as good or slightly better (96 and 73 %). On real scans nobody knows the true positions.

| | |
|---|---|
| Status | solved for the 86 nm scans; only partly for the 10 nm scans; the type of the defects is not identified |
| Data | real: 4 series of 82 conductive-AFM scans, +2 to -2 V and back, [open folder of the organisers](https://ucmerced.box.com/s/spb7ag52o64ahdscqbahuyvs6evp7nsm). No licence stated: no data are copied; the top row of the figure shows four of their maps |
| The curves asked for | [`iv_set1.csv`](results/iv_set1.csv), [`iv_set2.csv`](results/iv_set2.csv) (86 nm, two defects each), [`iv_set3.csv`](results/iv_set3.csv), [`iv_set4.csv`](results/iv_set4.csv) (10 nm, one defect each): current on the defect and beside it (nA, with sign), dI/dV of both, and the flags `seen` (0 = cannot be told from the surface) and `position_known` (0 = position uncertain) |
| Please check first | below about -1.6 V the whole pattern sits 3 to 4 nm aside, only along the fast scan direction. A microscopist of our team thinks this may be a property of the defect itself; we cannot tell it from an effect of the tip (first doubt below) |

## The problem
A conductive tip scans the crystal at 41 voltages, twice each, and records the current. The sample drifts, the contact changes from line to line, and at some voltages the defects vanish. Wanted: each defect's current-voltage curve beside that of the surface, and the voltages where it cannot be trusted.

## What we did
1. **Compare along the same line.** At each point: current in a 1 nm spot minus the current on both sides of it on the same scan lines. A tip change shifts the whole line and cancels.
2. **Add evidence over all scans.** The position moves little between scans (a hidden Markov model). So the program gives a position, with its uncertainty, also where nothing is visible. No position or voltage is given to it.
3. **Find the other defects** as spots that move together with the first.
4. **Measure** the mean current within 2 nm of the centre, against the same lines 8 to 14 nm away. A defect counts as visible only if both scans of a voltage show it, each above 3 times the noise, with the same sign.

## Results
**Known truth.** We wrote artificial defects into the real scans of series 2 (30 places, paths and sizes), with the voltage dependence of real defect 1 times a strength. Share of all scans with the position right within 2 nm, **high is good**:

| Strength | Threshold on each scan | Our simpler tracker | **Our tracker** |
|---|---|---|---|
| Round spot, 1 | 0.57 | **0.96** | 0.92 |
| Round spot, 0.4 | 0.13 | 0.81 | 0.79 |
| Round spot, 0.2 | 0.02 | 0.52 | 0.16 (it answers "no defect" in most cases; forced to answer: 0.39) |
| Other shape, 1 | 0.55 | 0.73 | 0.69 |
| Other shape, 0.4 | 0.23 | 0.69 | 0.67 |

The simpler tracker uses our filter of step 1, averages all scans to find the place, takes the strongest spot near it in each scan and joins the clear ones with straight lines. With an ordinary filter (line median subtracted) it reaches 0.75 and 0.15 at strength 1 and 0.4. "Other shape": a sharp-edged ellipse that becomes a ring and jumps by 5 nm at negative voltage. What the first tracker adds is an uncertainty and the answer "nothing here". On real defect 1 the two agree within 0.4 to 0.5 nm (median).

![Result](result.png)
*Top: the two defects of series 1 at four voltages; below 0 V a lighter spot means less current. Middle: the current-voltage curves of the same series, on the defect and beside it, then their ratio in both series. The scale is logarithmic and shows the size; the current is negative at negative voltage. Grey: flagged, the defect cannot be told from the surface there. Bottom: the ratio against the current; position against time (series 2 starts 94 s after series 1 at the same -2 V); the table above.*

**Real defects (86 nm scans).** Two, 42 nm apart, in both series. At +1 V in series 1: 0.22 nA on defect 1 against 0.70 beside it.
- **Positive voltage:** less current on the defect, 0.26 to 0.7 of the surface value from +0.5 to +2 V. Also less from -0.2 to -0.5 V.
- **Flagged as not distinguishable** (both defects): -0.6 to -1.7 V in series 1; -0.9 to -1.4 V in series 2, where 0 to +0.2 V is flagged too. Between these negative voltages the current is nearly flat (-28 to -37 pA) and the same everywhere; in smoothed maps the eye finds at most a faint trace at the ends (defect 1 at -0.6 V, series 1).
- **Strong negative voltage:** defect 2 becomes a ring with more current, up to 1.7 times. Defect 1 splits: more current on the left, less in a small spot 4 nm to the right; its single number means little there.
- **The ratio is the quantity to trust.** Between two scans at one voltage the current changes by 15 to 24 % (typical), the ratio by 3 to 5 %.

**What it means.** Between the two series the current changes about 5 times, and the visible range moves by 0.2 to 0.3 V; compared at equal current, the ratios agree within 2 to 10 %. So part of the applied voltage drops elsewhere, probably in the contact. **The voltages at which a defect appears are therefore not energies of states in the gap**, and we do not name any.

**10 nm scans (series 3 and 4).** One defect, same behaviour. It fills the image, so its contrast is underestimated and its curves are the least certain.

## Why we believe it
- Settings were chosen on series 1, the numbers come from series 2. But we looked at all four series while writing the program.
- At 80 places without defects the "visible" rule is wrong in 0.03 % of the cases. With nothing written, the tracker reports no defect.
- **Not topography:** height at the defects differs from elsewhere by 5 pm or less (mean of 82 scans). **Not saturation:** largest current 12 nA, limit 20 nA. The -20 pA read at 0 V are subtracted.

## Limits and open doubts
1. **The sideways step.** At -2.0 to -1.7 V defect 1 lies 4.1 nm and defect 2 3.1 nm to the right of a smooth drift path, and 0.0 and -0.2 nm off it in the other direction. Tested with the data:
   - *Drift or piezo creep:* unlikely, the positions stay within about 0.5 nm for the first 110 s of series 2.
   - *Electrostatic pull on the lever:* there is no such step at +2 V (0.0 and -0.4 nm).
   - *Friction or a slow amplifier:* the two scan directions agree within 0.2 nm.
   - *Left over:* another spot of the tip carries the current, or the defect's effect is itself lopsided.
   - *A microscopist of our team* favours the second: the current flows where the tip touches the surface, and the pattern along the fast scan direction may be a physical property of the defect. This is an opinion, not a proof, and it fits our data: defect 1 splits at these voltages, with less current only in a spot on its right. Against it, or at least not explained by it: two defects 42 nm apart move to the same side by a similar amount, which a common cause in the tip would give by itself (two defects of one kind in one crystal could do it too).
   - A scan turned by 90 degrees would tell: a property of the defect turns with the crystal, an effect of the tip or of the scan does not.
2. **Against published work.** Wide defects that lower the current between -1 and +1 V are known in MoS2 monolayers ([Dunn 2024](https://arxiv.org/abs/2406.18324)). In bulk MoS2 wide defects raised it at both polarities ([Evans 2026](https://arxiv.org/abs/2604.23391), [Bampoulis 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5465510)). We give no names; the size, several nm, speaks against a single sulfur vacancy.
3. **Polarity.** In the files the voltage is on the sample, and our junction conducts at positive voltage (5 nA at +2 V, 0.04 at -2 V). Published work has both directions ([Bampoulis 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5465510), MoS2; [Sotthewes 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6410613/), MoSe2). Please check doping and tip.
4. **The flat current** from -0.6 to -1.6 V: reverse saturation, leakage, or laser light? Changing the laser power would tell.
5. **Weak or close defects:** a fifth of the real strength is mostly missed; defects closer than 14 nm on the same lines are not separated. The stated uncertainty is slightly too small (truth within twice its value in 83 to 91 % of the scans).

## How to run it
Python 3 with numpy, scipy, matplotlib and igor2. In this folder:
```bash
python download.py DATA             # 0.7 GB, no login
bash run.sh DATA                    # about 20 minutes, 3 processes, no GPU
```
The whole `run.sh` was run from a clean copy: same tables. The simpler tracker and `shift_check.py` were added after the first tracker's result was known; the first tracker was not changed.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data and challenge: Kevin Sutherland and Joshua R. Evans, University of California, Merced ([repository](https://github.com/joshers1998/MicroscopyHackathonProblem2026_UCMerced)).
- Evans et al. 2026 (read in full): the map-by-map method this challenge automates. Others: read in part.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
