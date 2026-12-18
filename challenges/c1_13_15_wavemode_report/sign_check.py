"""Which way does the stored `wavemode_free_wave_phase_delay` (seconds) act? Nanosurf's package copies it as `wavemode_time_shift` and never applies it; the paper
(Gunstheimer 2025) says the shift is chosen so that the hysteresis on a hard surface vanishes. So: on the stiffest pixels the energy lost per cycle and the
in-contact opening of the two branches must be smallest with the right sign. Tested with the delay added, ignored and taken away.
Result: free wave EARLIER by the delay. Nanosurf confirmed it afterwards (seconds, moved earlier).
Usage: python sign_check.py FILE.nhf [...]   (prints only)"""
import sys, numpy as np
from reader import AnyMap, NPTS
import feat, calib

for path in sys.argv[1:]:
    m = AnyMap(path); deg = -m.stored_phi; e = calib.estimate(m, feat, step=1)
    x = feat.to_x(np.concatenate([m.rows(r, r + 1)[0] for r in range(0, m.npix, 4)]), m)[1]; fw = m.fw * m.nm_per_count; rho, phi, _ = calib.harmonic(feat.corrected(x)[0], fw)
    print('%s\n  stored: factor %.3f, delay %.3g s = %.2f samples of the file = %.2f deg of the period | stiffest pixels: factor %.3f (IQR %.3f-%.3f), phase %.2f deg (IQR %.2f..%.2f), %.1f %% of the map'
          % (m.name, m.stored_a, m.stored_delay, m.stored_delay * m.freq * m.nraw, deg, e['a'], *e['a_iqr'], e['phi'], *e['phi_iqr'], 100 * e['plateau']))
    order = np.argsort(rho); groups = dict(stiffest=order[-len(order) // 50:], softest=order[:len(order) // 4])        # 2 % and 25 %: no threshold is used
    for label, p in (('free wave later (+delay)', deg), ('delay ignored', 0.0), ('free wave earlier (-delay)', -deg)):
        P = calib.position(fw, dict(a=m.stored_a, phi=p)); i0 = int(np.argmin(P)); w = 40; out = []
        for g in groups.values():
            xm = np.median(x[g], 0); loss = -m.k * float(((xm + np.roll(xm, -1)) / 2 * (np.roll(P, -1) - P)).sum())          # aJ, loop closed over the period
            a, b = slice(i0 - w, i0 + 1), slice(i0, i0 + w); q = np.linspace(P[i0], min(P[i0 - w], P[i0 + w - 1]), 50)
            out += [loss, m.k * float(np.mean(np.interp(q, P[a][::-1], xm[a][::-1]) - np.interp(q, P[b], xm[b])))]          # nN: approach minus way back at the same free position, as the paper plots it
        print('  %-27s stiffest: energy lost %7.1f aJ, opening in contact %+.2f nN | softest: %7.1f aJ, %+.2f nN' % (label, *out))
