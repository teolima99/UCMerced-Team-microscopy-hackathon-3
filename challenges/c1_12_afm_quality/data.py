"""Read the 40 Nanosurf .nhf files once, keep topography (nm), feedback error (mV) and the settings that matter."""
import glob, os, sys
import h5py
import numpy as np

KEYS = dict(place='item_name', setpoint='z_ctrl_setpoint_value', x='scanner_offset_x', y='scanner_offset_y',
            rate='scan_line_rate', amplitude='wavemode_amplitude_value', k='spm_probe_calibration_spring_constant',
            sens='spm_probe_calibration_deflection_sensitivity', f0='spm_probe_calibration_resonance_frequency')


def read(path):
    with h5py.File(path) as f:
        g = f['group_0000']
        out = {k: g.attrs[a] for k, a in KEYS.items()}
        out['gain'] = g.attrs['z_ctrl_pid_gains'][1]
        out['time'] = str(f.attrs['created'])[:19]
        for seg, tag in (('subgroup_0000', 'f'), ('subgroup_0001', 'b')):
            for d in g[seg].values():
                s = d.attrs.get('signal_id')
                if s == 'Topography':
                    out['z' + tag] = d[:].reshape(500, 500)* 1e9
                if s == 'ctrl_z_in':   # raw integers to volts, then mV
                    out['e' + tag] = d[:].reshape(500, 500) / 2147483648 * 5 * 1e3
    return out


def load(cache='outputs/1.12/scans.npz'):
    """Dictionary of arrays, ordered in time. `name` is the file name, `probe` the session name."""
    d = dict(np.load(cache))
    d['probe'] = np.array([n.split('_')[0] for n in d['name']])
    d['file_group'] = np.array([n.split('_')[1] for n in d['name']])
    d['index'] = np.array([int(n.split('_')[2]) for n in d['name']])
    return d


if __name__ == '__main__':
    paths = glob.glob(os.path.join(sys.argv[1], '*.nhf'))
    recs = [dict(read(p), name=os.path.basename(p)[:-4]) for p in paths]
    recs.sort(key=lambda r: r['time'])
    os.makedirs('outputs/1.12', exist_ok=True)
    np.savez('outputs/1.12/scans.npz', **{k: np.array([r[k] for r in recs]) for k in recs[0]})
    print(len(recs), 'files')
