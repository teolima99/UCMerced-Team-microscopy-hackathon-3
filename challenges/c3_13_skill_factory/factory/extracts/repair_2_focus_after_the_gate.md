# One repair after the gate: focus, start 6
Cut from the saved conversation, shortened. Nobody wrote to the model between these steps.

**Test 1.** Its note: "first attempt: contrast-minimum coarse+fine scan with hyperbola fit". Development cases 5 of 5, then ten unseen cases: **9 of 10**.

| Unseen case | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Focus error, nm (limit 50) | -7.0 | -9.4 | -7.4 | **50.3** | -8.7 | 37.2 | 25.5 | 10.2 | 0.8 | -2.0 |

**What the model saw.** The fine scan was centred on the best coarse step, so the minimum could lie at its edge and the fit was pulled to one side.

**The change.** Its note: "unseen 4 failed at +50 nm: asymmetric fine window biased the fit; added second centred fine scan and symmetric windowed refit".
```python
    x1 = _fit(fx, fc, float(fx[int(np.argmin(fc))]), 250)
    gx = list(np.arange(x1 - 150, x1 + 150 + 1e-6, 30.0))      # second scan, centred on the first fit
    gc = scan(gx)
    allx, allc = fx + gx, fc + gc
    x2 = _fit(allx, allc, x1, 200)
    x3 = _fit(allx, allc, x2, 200)
```
**Test 2.** Development 5 of 5, and ten **other** unseen cases: 10 of 10, largest error 3.0 nm.

**Not repaired.** On the final seeds this skill fails case 13001, which starts over an empty hole: no particle in view, so no contrast to focus on.
Four of the five other focus skills of the factory fail it too.
