# raster_count: rule and settings, written before the scoring of seeds 501-548

- Skill frozen: `skills/raster_count.py`, sha256 `bacc8b26de1bb2bf8952732633ee83e8c86bba7e82b3e92fe9b7fd4de3ffb5ad`. Version before (3 x 3 tiles placed with the stage reading):
  the file of the previous commit, sha256 `4e7e319bb3d1ead520e60fa5a67b89895d80da985fca20048b1f4d28891bcbc1`.
- Settings: wide frame 4096 pixels at 7300x (1.98 nm per pixel, 8.1 um field), 5 um under focus, 20,000 counts per pixel; start view
  1024 pixels, 8,000 counts; focus brackets 6, 10, 15 um at 5 mrad, accepted if the span is within 12 %; view matched over -3 to 3
  degrees; stage axes from moves of 700, -700 or 450 nm, accepted if within 1 degree of a right angle; a particle is a dark spot
  deeper than 6 sigma after 2 nm smoothing, larger than 4 nm^2.
- Developed on practice seeds 1-20 and 24 (count error 0.7 % on seeds 4-16); other specimens on seeds 21 and 22. Four stage draws
  of their own for the test: `stage: seed:` 101 (seeds 501-512), 102 (513-524), 103 (525-536), 104 (537-548).
- Scored once. Measure: mean of |count - true| / true over the 48 runs, 95 % interval from a bootstrap over the seeds.
- Rule: the new skill replaces the old one if the interval of (its error - the error of the answer 227 on the same regions) lies
  below 0. Otherwise the simpler old file stays and the README says so. All runs count, failures included (no answer = error 100 %).
- Then, for the total score only, `raster_count` is scored on seeds 401-412 with the kit's own stage draw.
2026-12-16T07:25:20-08:00
