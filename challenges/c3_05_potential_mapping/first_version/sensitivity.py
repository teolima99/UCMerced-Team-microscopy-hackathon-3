#!/usr/bin/env python3
"""Assess structural-prior and coordinate-convention sensitivity on acquired observations."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reconstruct import EnergyBasis,Posterior,grid,csv_write

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((args.run/'run_metadata.json').read_text());b=meta['bounds'];k=meta['energy_calibration_k_n_per_m']
    md=meta['settings'];n=meta['lateral_centers_per_axis']
    raw=list(csv.DictReader((args.run/'measurements.csv').open()));obs=list(csv.DictReader((args.run/'target_observations.csv').open()))
    ts=np.array([float(r['time_s']) for r in raw]);xyz=np.array([[float(r[f'actual_est_{c}_a']) for c in 'xyz'] for r in raw])
    spec=[('default',(.48,1.15),(4.,9.),'center'),
          ('shorter decay',(.40,.90),(3.,7.),'center'),
          ('longer decay',(.65,1.65),(5.,12.),'center'),
          ('closest convention',(.48,1.15),(4.,9.),'closest')]
    p,shape=grid(b,41,[b['z'][0],b['z'][0]+.5,b['z'][0]+1.5,b['z'][0]+3.])
    maps=[];scores=[]
    for name,apex,bulk,ref in spec:
        basis=EnergyBasis(b,md['resonance_hz'],md['reference_amplitude_pm'],k,n,apex,bulk,ref)
        post=Posterior(basis.n);cal=[]
        for o in obs:
            if o['valid']!='True':continue
            i=int(np.argmin(abs(ts-float(o['t_s']))))
            assert abs(ts[i]-float(o['t_s']))<1e-9 and i>=2
            row=np.array([1,4,1])/6@basis.frequency(xyz[i-2:i+1])
            if o['group']=='train':post.update(row,float(o['corrected_df_hz']),float(o['sigma_hz']))
            else:cal.append((row,float(o['corrected_df_hz'])))
        residual=[row@post.mu-v for row,v in cal]
        energy={c:(basis.energy(p,c)@post.mu).reshape(shape) for c in ['total','apex','bulk']}
        maps.append(energy)
        scores.append(dict(model=name,apex_lengths_a=str(apex),bulk_lengths_a=str(bulk),z_convention=ref,
                      calibration_rmse_hz=float(np.sqrt(np.mean(np.array(residual)**2))),
                      **{c+'_surface_mean_ev':float(np.mean(energy[c][:,:,0])) for c in energy},
                      **{c+'_surface_range_ev':float(np.ptp(energy[c][:,:,0])) for c in energy}))
    csv_write(args.out/'model_sensitivity.csv',scores)
    fig,axs=plt.subplots(len(spec),3,figsize=(11,3.4*len(spec)),layout='constrained')
    for j,c in enumerate(['total','apex','bulk']):
        lo=min(np.min(m[c][:,:,0]) for m in maps); hi=max(np.max(m[c][:,:,0]) for m in maps)
        for i,(specrow,m) in enumerate(zip(spec,maps)):
            ax=axs[i,j];im=ax.imshow(m[c][:,:,0],origin='lower',extent=(*b['x'],*b['y']),cmap='coolwarm',vmin=lo,vmax=hi)
            ax.set_title(specrow[0]+' · '+c);ax.set(xlabel='X (Å)',ylabel='Y (Å)');fig.colorbar(im,ax=ax,shrink=.7,label='eV')
    fig.suptitle('Prior sensitivity at closest measured plane | same training observations')
    fig.savefig(args.out/'model_sensitivity.png',dpi=150);plt.close(fig)
    print(json.dumps(scores,indent=2))

if __name__=='__main__':main()
