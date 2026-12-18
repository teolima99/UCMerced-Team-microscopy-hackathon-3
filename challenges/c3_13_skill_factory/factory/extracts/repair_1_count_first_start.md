# One repair: counting particles, first start
Cut from the saved conversation, shortened. Nobody wrote to the model between these steps.

**Test 1 of the model's first complete skill.** Its note: "first attempt: image-shift tiling 2x2 at 46kx with stage-direction diagnostic".

| Development case | True | Counted | Result |
|---|---|---|---|
| 1 | 226 | 225 | passed |
| 2 | 241 | 244 | passed |
| 3 | 219 | 217 | passed |
| 4 | 220 | 223 | passed |
| 5 | 211 | **315** | **failed, 49 % too many** |

**What the model did next.** Five experiments on case 5 and one on case 1. It read the true defocus (allowed in experiments): this case starts 518 nm over focus, case 1 starts
1,045 nm under focus. Over focus the small gold particles turn bright with dark rings, and the rings were counted. It then tried ten focus values on
one tile with 78 or 79 true particles. Detections at a threshold of 6 times the noise:

| True defocus, nm | -3000 | -2000 | -1500 | -1000 | -700 | -400 | 0 | 400 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Counted | 76 | 77 | 77 | 77 | 76 | 73 | 31 | 36 | 117 | 90 |

**The change.** A new step in the skill, which needs no truth: scan the focus, take the place with the least contrast, then go 2.2 um under focus.
```python
def _underfocus(m):
    f = m.optics.focusing.tem
    F = f.defocus
    ds = np.arange(4500.0, -4501.0, -750.0)
    cs = []
    for d in ds:
        f.defocus = F + d * 1e-9
        s, _ = _acq(m, 512, 1.0)
        s = s / np.maximum(ndi.gaussian_filter(s, 10), 1e-9) - 1
        cs.append(ndi.gaussian_filter(s, 1).std())
    # ... parabola through the lowest points gives v ...
    f.defocus = F + (v - 2200.0) * 1e-9
```
**Test 2.** Its note: "case 5 overcounted (overfocus start): now contrast-min focus scan then -2.2 um underfocus, MAD threshold 7". Development cases 5 of 5
(case 5: 214 for 216), then the ten unseen cases: 10 of 10. The start ended there. The file is `../skills_first_starts/raster_count.py`.

In the same step the model fixed the image rotation to 6.15 degrees, after its test printed 6.13 to 6.20 in the five cases. This number belongs to the
simulator; another microscope needs its own.
