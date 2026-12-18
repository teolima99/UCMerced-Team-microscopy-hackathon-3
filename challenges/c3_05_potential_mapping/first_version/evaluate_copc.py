#!/usr/bin/env python3
"""Offline-only experimental frequency validation. Reads withheld HDF values only
after inference has finished. Does not use withheld values in acquisition or fit.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import h5py
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reconstruct import EnergyBasis,Posterior,csv_write
from benchmark import rmse,coverage

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--runs',type=Path,nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    # Dense independent spatial offset grid, 8 measured planes, not used to fit.
    with h5py.File(args.data,'r') as h:
        x,y,z=(h[a][:] for a in 'xyz')
        ztargets=np.array([.15,.45,.85,1.4,2.2,3.8,6.5,12.5])
        iz=np.array([np.argmin(abs(z-zz)) for zz in ztargets])
        zs=z[iz]
        true=np.stack([h['FrequencyShift'][:,:,i] for i in iz],axis=-1)
        f0=float(h.attrs['resonance_frequency']);amp=float(h.attrs['oscillation_amplitude']);k=float(h.attrs['spring_constant'])
    # Exact source pixel locations (exclude edges & candidate intersections).
    xx=x[3:-3:5]; yy=y[4:-4:5]
    X,Y,Z=np.meshgrid(xx,yy,zs,indexing='xy');P=np.c_[X.ravel(),Y.ravel(),Z.ravel()]
    T=RegularGridInterpolator((y,x,zs),true)(P[:,[1,0,2]])
    shape=X.shape
    results=[];preds=[]
    # Real ground truth U is unavailable; validate equilibrium frequency only.
    for run in args.runs:
        d=np.load(run/'reconstruction.npz');meta=json.loads((run/'run_metadata.json').read_text())
        b=meta['bounds'];basis=EnergyBasis(b,f0,amp,k,meta['lateral_centers_per_axis'],
                                        meta['apex_decay_lengths_a'],meta['bulk_decay_lengths_a'],meta['reference_z_convention'])
        post=Posterior(basis.n);post.mu=d['coefficients'];post.C=d['covariance']
        F=basis.frequency(P);m,s=post.predict(F);preds.append(m.reshape(shape))
        q=meta['calibration_90_multiplier'];r=dict(policy=meta['policy'],targets=meta['targets'],
               training_measurements=meta['training_measurements'],training_time_s=meta['training_time_s'],
               calibration_targets=meta['calibration_targets'],all_measurements=meta['measurements'],all_time_s=meta['simulated_time_s'],
               heldout_points=len(P),frequency_rmse_hz=rmse(m,T),frequency_mae_hz=float(np.mean(abs(m-T))),
               frequency_95_latent_coverage=coverage(m,T,s),
               predictive_90_grid_coverage=coverage(m,T,np.hypot(s,meta['model_sigma_hz']),q) if q is not None else None,
               calibration_90_multiplier=q,frequency_correlation=float(np.corrcoef(m,T)[0,1]))
        for j,zz in enumerate(zs):
            r[f'RMSE_z{zz:.2f}_hz']=rmse(m.reshape(shape)[:,:,j],T.reshape(shape)[:,:,j])
        results.append(r)
        print(json.dumps(r),flush=True)
    csv_write(args.out/'copc_heldout_metrics.csv',results)
    fig,axs=plt.subplots(2,1+len(preds),figsize=(4*(1+len(preds)),7),layout='constrained',squeeze=False)
    for row,iz in enumerate([0,3]):
        base=T.reshape(shape)[:,:,iz];imgs=[base]+[d[:,:,iz] for d in preds]
        lo,hi=min(im.min() for im in imgs),max(im.max() for im in imgs)
        for j,(ax,im) in enumerate(zip(axs[row],imgs)):
            m=ax.imshow(im,extent=(xx[0],xx[-1],yy[0],yy[-1]),origin='lower',cmap='viridis',vmin=lo,vmax=hi)
            ax.set_title(('Withheld CoPc data' if j==0 else results[j-1]['policy'].title())+f' | Z={zs[iz]:.2f} Å')
            ax.set(xlabel='X (Å)',ylabel='Y (Å)');fig.colorbar(m,ax=ax,shrink=.7,label='Δf (Hz)')
    fig.suptitle('Real experimental map: independent predicted frequency validation (not energy ground truth)')
    fig.savefig(args.out/'copc_heldout_frequency.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
