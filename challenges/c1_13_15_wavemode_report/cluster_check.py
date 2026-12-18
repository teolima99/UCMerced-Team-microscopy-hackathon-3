"""Is the slope threshold more repeatable than clustering, or was clustering handicapped? In new_probe.py and segment.py the mixture fitted on the forward scan is applied to the backward
scan, so a small shift of any of its five quantities counts against it. Here each scan is classified on its own, by the mixture of two and by the threshold (Otsu), with the same maps.
Usage: python cluster_check.py FILE.nhf [...]   (1-3 minutes per map, prints only)"""
import sys, numpy as np
from new_probe import AnyMap, ARI, GaussianMixture, calib, json, maps, matrix, median_filter, regions
from report import PROBES

for path in sys.argv[1:]:
    m = AnyMap(path); p = PROBES.get(str(m.attrs.get('spm_probe_uuid', ''))); cal = dict(a=p['a'], phi=p['phi']) if p else dict(a=m.stored_a, phi=m.stored_phi)
    m, F = maps(path, cal); M = [matrix(f) for f in F]; mu, sd = M[0].mean(0), M[0].std(0); pick = np.random.default_rng(0).choice(len(M[0]), min(30000, len(M[0])), replace=False); fit = lambda Z: GaussianMixture(2, n_init=3, random_state=0, max_iter=200).fit(Z[pick])
    S = [median_filter(regions.fill(f['slope']), 3).ravel() for f in F]; T = [regions.otsu(s) for s in S]; st = S[0] > T[0]; g = fit((M[0] - mu) / sd); a = g.predict((M[0] - mu) / sd); own = (M[1] - M[1].mean(0)) / M[1].std(0)
    print('%s\n  two scans agree (ARI): threshold carried over %.2f, set in each scan %.2f | mixture carried over %.2f, fitted in each scan %.2f | mixture against the threshold: forward %.2f, backward %.2f'
          % (m.name, ARI(st, S[1] > T[0]), ARI(st, S[1] > T[1]), ARI(a, g.predict((M[1] - mu) / sd)), ARI(a, fit(own).predict(own)), ARI(a, st), ARI(fit(own).predict(own), S[1] > T[1])), flush=True)
