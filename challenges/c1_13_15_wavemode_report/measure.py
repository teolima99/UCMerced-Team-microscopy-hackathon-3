"""Measurement protocol for a real Nanosurf AFM in WaveMode, with a DRY RUN as the default.
Question: does the instrument itself, when it records fewer points per curve, give the same map? And what is the height calibration of this probe?

Dry run (no instrument, no connection):   python measure.py --out dry_run
    Every command goes to the command tree of the `nanosurf` Python package (2.0.7) with a recorder in place of the connection: a wrong name or a wrong
    type stops the run. The "acquired" files are simulated with ../c1_15_contact_point/sim.py and go through report.py, so the whole chain is tested.
At the instrument (NEVER TESTED):         python measure.py --live --out session1
    The operator does everything that can damage the tip: probe, laser, spring constant, setpoint, approach, withdraw. The script only changes image size,
    pixels, points per curve (down_sample_factor) and file name, reads each value back, asks before every scan, and puts the old values back at the end."""
import argparse, glob, json, os, sys, time, numpy as np

FACTORS = (4, 9, 17)                  # of 612 points: 153, 68, 36 points per curve (612 is divisible by them)
PLAN = [dict(name='hard_before', sample='hard reference (sapphire or clean silicon)', um=1.0, ds=1),
        dict(name='full_1', sample='polymer blend', um=5.0, ds=1), *[dict(name='ds%d' % f, sample='polymer blend, same place', um=5.0, ds=f) for f in FACTORS],
        dict(name='full_2', sample='polymer blend, same place', um=5.0, ds=1), dict(name='hard_after', sample='hard reference again (tip wear, drift)', um=1.0, ds=1)]
TOLERANCE = 0.02                      # fixed before measuring: a reduced map passes if it differs from the full maps by no more than they differ from each other, or 2 %


class Recorder:
    """takes the place of the connection to Nanosurf Studio: remembers what is set, returns it when read, logs every command"""
    def __init__(self, log):
        self.log = log; self.v = {'root.workflow.imaging.scan_range_fast_axis': 2e-5, 'root.workflow.imaging.scan_range_slow_axis': 2e-5, 'root.workflow.imaging.points_per_line': 512, 'root.workflow.imaging.lines_per_frame': 512,
            'root.workflow.imaging.line_rate': 1.1, 'root.workflow.mode.wavemode.down_sample_factor': 1, 'root.workflow.mode.wavemode.wave_frequency': 4900.0, 'root.workflow.data.storage.file_basename': 'before', 'root.workflow.data.storage.gallery_directory': '.',
            'root.workflow.mode.wavemode.free_wave_amplitude_correction': 1.0, 'root.workflow.mode.wavemode.free_wave_phase_delay': 0.0, 'root.workflow.mode.wavemode.capture_datapoints': 612}; self.on_acquire = None
    def call(self, cmd, *args, **kw):
        self.log.append([cmd, *map(str, args)]); key, _, what = cmd.rpartition('.')
        if what in ('value_set', 'value_raw_set'): self.v[key] = args[0]; return None
        if what in ('value_get', 'value_raw_get'):
            if key not in self.v: raise KeyError('the dry run has no value for ' + key)
            return self.v[key]
        if cmd == 'root.workflow.imaging.acquire': self.on_acquire(); return dict(message='dry run: simulated scan')
        if cmd == 'root.workflow.mode.current_mode_name': return 'wavemode_nma (dry run)'
        if cmd.startswith('root.workflow.wavemode_calibration.calibration_'): return []
        raise KeyError('command not planned in the dry run: ' + cmd)


def dry_session(log):
    """the real command classes of the nanosurf package on top of the recorder. Nothing is opened: the package connects only when Studio() is created."""
    try: from nanosurf.studio.wrapper import cmd_tree_spm
    except ImportError as e: sys.exit('the dry run needs the command tree of the nanosurf package (pip install -r requirements.txt): %s' % e)
    rec = Recorder(log); return cmd_tree_spm.Root(rec), rec


def put(node, name, value):
    """set, read back, stop if the instrument did not take the value"""
    if not isinstance(getattr(type(node), name, None), property): raise AttributeError('no such setting: ' + name)
    setattr(node, name, value); got = getattr(node, name)
    if (isinstance(value, str) and got != value) or (not isinstance(value, str) and abs(got - value) > 1e-6 * max(abs(value), 1e-12)): raise RuntimeError('%s: asked for %r, the instrument has %r' % (name, value, got))


def run(session, out, pixels, ask, newest, log):
    """the protocol; returns {step name: file}"""
    w = session.workflow; im, wm, st = w.imaging, w.mode.wavemode, w.data.storage; keep = [(im, n) for n in ('scan_range_fast_axis', 'scan_range_slow_axis', 'points_per_line', 'lines_per_frame')] + [(wm, 'down_sample_factor'), (st, 'file_basename')]
    old = [(o, n, getattr(o, n)) for o, n in keep]; files = {}; notes = dict(mode=str(w.mode.current_mode_name()), before={n: v for _, n, v in old}, steps=[])
    ask('Mode reported by the instrument: "%s". Is this WaveMode NMA, with probe calibrated, setpoint chosen and tip approached by you?' % notes['mode'])
    try:
        last = None
        for s in PLAN:
            if s['sample'] != last: ask('Sample now: %s. Withdraw, change, approach by hand, then confirm.' % s['sample'] if 'same place' not in s['sample'] else 'Stay at the same place: %s.' % s['name']); last = s['sample']
            for n in ('scan_range_fast_axis', 'scan_range_slow_axis'): put(im, n, s['um'] * 1e-6)
            for n in ('points_per_line', 'lines_per_frame'): put(im, n, pixels)
            put(wm, 'down_sample_factor', s['ds']); put(st, 'file_basename', s['name'] + '_[DATE]_[INDEX]')
            note = dict(step=s['name'], down_sample_factor=s['ds'], capture_datapoints=wm.capture_datapoints, wave_frequency=wm.wave_frequency, line_rate=im.line_rate, amplitude_correction=wm.free_wave_amplitude_correction, phase_delay=wm.free_wave_phase_delay,
                        calibration_factors=str(w.wavemode_calibration.calibration_amplitude_correction_factors()), calibration_phases=str(w.wavemode_calibration.calibration_phase_delays()))
            ask('Scan "%s": %g um, %d x %d pixels, 1 point in %d. Start?' % (s['name'], s['um'], pixels, pixels, s['ds'])); t = time.time(); note['message'] = str(im.acquire()); files[s['name']] = newest(st.gallery_directory, t, s); notes['steps'].append(dict(note, file=files[s['name']])); print('  ', s['name'], '->', files[s['name']], flush=True)
    finally:
        for o, n, v in old: put(o, n, v)
        json.dump(dict(notes=notes, commands=log), open(os.path.join(out, 'session.json'), 'w'), indent=1)
    return files


# ---------------- simulated instrument ----------------
class SimulatedSample:
    """stiff discs in a soft sticky matrix, a hard reference, and a control with the matrix only. Truth known: height calibration, regions, contact sample."""
    A, PHI, K, SENS = 1.10, -3.0, 0.31, 130e-9
    def __init__(self, pixels, seed=0):
        self.n = pixels; self.rng = np.random.default_rng(seed); self.cache = {}; y, x = np.mgrid[:pixels, :pixels] / pixels; self.discs = np.zeros((pixels, pixels), bool)
        for cx, cy, r in ((.25, .3, .13), (.7, .62, .16), (.2, .8, .08), (.78, .18, .07)): self.discs |= (x - cx) ** 2 + (y - cy) ** 2 < r ** 2
        t = np.arange(612) / 612 * 2 * np.pi; self.fw = 209 * np.cos(t) + 2 * np.cos(2 * t)
    def clean(self, kind):
        """noise-free extra deflection (nm) of every pixel, from the time-domain simulator of 1.15"""
        if kind in self.cache: return self.cache[kind]
        import sim
        n = self.n ** 2; r = self.rng; st = {'polymer': self.discs, 'hard': np.ones_like(self.discs), 'matrix': np.zeros_like(self.discs)}[kind].ravel(); pick = lambda a, b, s: np.where(st, a, b) * np.exp(s * r.normal(size=n)); E = 60.0 if kind == 'hard' else 3.0
        p = dict(E=pick(E, .012, .08), lam=pick(5, 5, .05), R=np.full(n, 15.0), A=pick(2, 3, .08), Aret=pick(6, 12, .05), hj=pick(.5, 8, .1), tand=pick(.03, .2, .05), lamr=pick(40, 60, .1), D=pick(28, 70, .03), k=np.full(n, self.K), Pring=np.full(n, 38.5), Q=np.full(n, 12.0), a=np.full(n, self.A), phi=np.full(n, self.PHI), file=np.zeros(n, int))
        P, z, F, _, _, touch, _, _ = sim._run(p, self.fw[None]); self.pull = -F.min(1); self.cache[kind] = ((z - P).astype(np.float32), touch, self.pull); return self.cache[kind]
    def write(self, path, kind, ds, um):
        from reader import write_nhf
        x = self.clean(kind)[0]; c = {g: (self.fw + x + self.rng.normal(0, .25, x.shape)).reshape(self.n, self.n, 612)[..., ::ds] for g in (0, 1)}
        write_nhf(path, c, self.fw[::ds], um, self.K, self.SENS); return path


def evaluate(files, out):
    """reports for all files (heights calibrated on the hard reference), then reduced maps against the two full ones"""
    import report
    ref = report.reference(files['hard_before']); R = {}; lines = []
    for n, f in files.items():
        r, png = report.analyse(f, n, ref); R[n] = r; open(os.path.join(out, n + '.html'), 'w').write(report.page(r, png)); json.dump(r, open(os.path.join(out, n + '.json'), 'w'), indent=1)
    if 'hard_after' in files: e = report.reference(files['hard_after']); lines.append('height calibration on the hard reference: before a %.3f, phase %.2f deg; after a %.3f, phase %.2f deg' % (ref['a'], ref['phi'], e['a'], e['phi']))
    val = lambda n: {'%s, %s' % (q['quantity'], q['region']): q['value'] for q in R[n]['rows']} | {'share of the stiff region': R[n]['share']}; a, b = val('full_1'), val('full_2')
    for n in [k for k in files if k.startswith('ds')]:
        v = val(n)
        for q in a:
            if q not in v or q not in b: lines.append('%-5s %-42s MISSING in one of the maps' % (n, q)); continue
            m = (a[q] + b[q]) / 2; tol = max(abs(a[q] - b[q]), TOLERANCE * abs(m)); d = v[q] - m; lines.append('%-5s %-42s full %.4g, reduced %.4g, change %+.1f %%, allowed %.1f %% : %s' % (n, q, m, v[q], 100 * d / m, 100 * tol / abs(m), 'pass' if abs(d) <= tol else 'FAIL'))
    open(os.path.join(out, 'result.txt'), 'w').write('\n'.join(lines)); print('\n'.join(lines)); return R, ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--live', action='store_true', help='connect to Nanosurf Studio (never tested)'); ap.add_argument('--out', default='dry_run'); ap.add_argument('--pixels', type=int, default=0, help='default 64 in the dry run, 256 live'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); log = []; px = a.pixels or (256 if a.live else 64)
    if a.live:
        def ask(q):
            if input(q + ' [type yes] ').strip().lower() != 'yes': raise SystemExit('stopped by the operator')
        ask('This connects to the instrument and starts scans. The script was only tested without an instrument. Continue?')
        from nanosurf.studio import Studio
        def newest(folder, since, s):
            for _ in range(60):
                f = [p for p in glob.glob(os.path.join(folder, '**', '*.nhf'), recursive=True) if os.path.getmtime(p) >= since]
                if f: return max(f, key=os.path.getmtime)
                time.sleep(1)
            raise RuntimeError('no new .nhf file in ' + folder)
        evaluate(run(Studio().select_measurement_session(), a.out, px, ask, newest, log), a.out); return
    from reader import AnyMap
    session, rec = dry_session(log); S = SimulatedSample(px); now = {}
    def acquire():
        v = rec.v; um = v['root.workflow.imaging.scan_range_fast_axis'] * 1e6; ds = v['root.workflow.mode.wavemode.down_sample_factor']; name = v['root.workflow.data.storage.file_basename'].split('_[')[0]
        now['f'] = S.write(os.path.join(a.out, name + '.nhf'), 'hard' if um < 2 else 'polymer', ds, um)
    rec.on_acquire = acquire; files = run(session, a.out, px, lambda q: print('[operator]', q), lambda folder, since, s: now['f'], log); R, ref = evaluate(files, a.out)
    # the simulated sample has a known truth: is the report right?
    import report
    r = report.analyse(S.write(os.path.join(a.out, 'control_matrix_only.nhf'), 'matrix', 1, 5.0), 'control', ref)[0]; t = S.clean('polymer')[1].reshape(px, px); c = R['full_1']['contact']
    txt = ['', 'CHECK AGAINST THE TRUTH OF THE SIMULATION', 'height calibration: true a %.3f, phase %.2f deg; found %.3f, %.2f' % (S.A, S.PHI, ref['a'], ref['phi']), 'stiff share: true %.1f %%, found %.1f %%' % (100 * S.discs.mean(), 100 * R['full_1']['share']),
           'two materials (truth: two): %s' % R['full_1']['verdict'], 'matrix only (truth: one): %s' % r['verdict'], 'contact, first touch: true sample %.1f soft, %.1f stiff; found %s; %.0f %% of the curves refused' % (np.nanmedian(t[~S.discs]), np.nanmedian(t[S.discs]), ', '.join('%s %.1f' % (n, q.get('first_touch', np.nan)) for n, q in c['regions'].items()), 100 * c['refused']),
           'adhesion: static pull-off force set in the simulation %.1f nN soft, %.1f stiff; read %.1f, %.1f (the reading includes the drag of the viscous contact)' % (*(np.median(S.clean('polymer')[2].reshape(px, px)[q]) for q in (~S.discs, S.discs)), *(q['value'] for q in R['full_1']['rows'] if q['quantity'] == 'Adhesion')),
           'commands sent to the recorder: %d, all names found in the nanosurf package; settings restored: %s' % (len(log), rec.v['root.workflow.mode.wavemode.down_sample_factor'] == 1 and rec.v['root.workflow.data.storage.file_basename'] == 'before')]
    print('\n'.join(txt)); open(os.path.join(a.out, 'result.txt'), 'a').write('\n'.join(txt))


if __name__ == '__main__': main()
