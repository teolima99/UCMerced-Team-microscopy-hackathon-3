#!/usr/bin/env python3
"""Generate independent known-energy maps, acquire ONLY through TipVoxel's public API,
and validate against withheld truth. The reference CoPc volume is optional.
"""
from __future__ import annotations
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import h5py
from scipy.special import i1
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reconstruct import (EnergyBasis,Posterior,run_acquisition,save_outputs,grid,csv_write,
                         EV_A2_TO_N_M,K_REF)

def synthetic_truth(p,case=0):
    x,y,z=np.array(p).T
    # Deliberately not drawn from fitted spatial basis.
    if case%2==0:
        # Molecular four-lobe motif plus asymmetric central feature.
        centers=np.array([[6.2,10.2],[10.3,6.1],[13.8,10.4],[10.1,14.3],[9.8,9.9],[15.7,15.3]])
        weights=np.array([.9,1.,.85,.78,.6,.45]); widths=np.array([1.9,1.7,1.9,1.8,1.15,1.4])
    else:
        centers=np.array([[5.4,6.1],[13.3,7.4],[8.1,13.7],[15.1,15.3],[12.3,12.2]])
        weights=np.array([1.,.74,.90,.68,-.45]); widths=np.array([2.0,1.8,1.7,1.5,1.3])
    q=np.exp(-((x[:,None]-centers[:,0])**2+(y[:,None]-centers[:,1])**2)/(2*widths**2))@weights
    broad=np.exp(-((x-10.3)**2+(y-10.1)**2)/(2*5.8**2))
    # Four independently generated vertical modes; small decay-length mismatch (not inverse crime).
    # Repulsive and attractive short-range terms, two smooth attractive background terms.
    coeffs=np.c_[.017+.045*q,-.028-.11*q-.018*broad,
                 -.28*(1+.10*(x-10)/10-.07*(y-10)/10),-.16*(1-.10*(x-10)*(y-10)/100)] 
    lengths=np.array([.52,1.08,4.2,8.6]) if case%2==0 else np.array([.45,1.22,3.8,10.1])
    lam=1/lengths; terms=coeffs*np.exp(-z[:,None]*lam)
    f0=28520.;A=.4;k=K_REF
    fac=f0/(2*k)*EV_A2_TO_N_M*lam**2*(2*i1(lam*A)/(lam*A))
    df=terms@fac
    current=(.005+.024*np.maximum(q,0)+.003*broad)*np.exp(-1.45*z)+2e-7
    return dict(apex=terms[:,:2].sum(axis=1),bulk=terms[:,2:].sum(axis=1),total=terms.sum(axis=1),df=df,current=current)

def create_fixture(path,case=0):
    axes={'x':np.linspace(0,20,81),'y':np.linspace(0,20,81),'z':np.linspace(0,30,301)}
    with h5py.File(path,'w') as h:
        for a,v in axes.items():h[a]=v
        shape=(len(axes['y']),len(axes['x']),len(axes['z']))
        for channel in ['Current','FrequencyShift']:h.create_dataset(channel,shape=shape,dtype='f4',chunks=(9,9,50),compression='lzf')
        for iy,y in enumerate(axes['y']):
            xx,zz=np.meshgrid(axes['x'],axes['z'],indexing='ij')
            p=np.c_[xx.ravel(),np.full(xx.size,y),zz.ravel()]
            tr=synthetic_truth(p,case)
            h['Current'][iy]=tr['current'].reshape(xx.shape);h['FrequencyShift'][iy]=tr['df'].reshape(xx.shape)
        h.attrs.update(axis_order='y,x,z',data_description='Clean synthetic benchmark fixture',resonance_frequency=28520.,
                       resonance_frequency_unit='Hz',oscillation_amplitude=40.,oscillation_amplitude_unit='pm',
                       spring_constant=K_REF,spring_constant_unit='N/m')
    return path

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def coverage(a,b,s,z=1.96):return float(np.mean(np.abs(a-b)<=z*s))

def eval_post(post,naive,basis,p,truth,meta):
    result={}
    for c in ['total','apex','bulk']:
        B=basis.energy(p,c);m,s=post.predict(B);n=B@naive.mu
        result[c+'_rmse_ev']=rmse(m,truth[c]);result[c+'_naive_rmse_ev']=rmse(n,truth[c])
        result[c+'_posterior95_coverage']=coverage(m,truth[c],s)
        result[c+'_posterior_mean_sd_ev']=float(np.mean(s))
    B=basis.frequency(p);m,s=post.predict(B);n=B@naive.mu
    result['df_rmse_hz']=rmse(m,truth['df']);result['df_naive_rmse_hz']=rmse(n,truth['df'])
    result['df_latent_95_coverage']=coverage(m,truth['df'],s)
    q=meta['calibration_90_multiplier']
    result['df_calibrated90_grid_coverage']=coverage(m,truth['df'],np.hypot(s,meta['model_sigma_hz']),q) if q is not None else None
    return result

def detail_dynamics(acq,truth_fn):
    cor=[];naive=[]
    for o in acq.obs:
        if not o['valid']:continue
        d=truth_fn(o['locations'])
        cor.append(o['corrected_df_hz']-np.dot([1/6,4/6,1/6],d))
        naive.append(o['naive_df_hz']-d[-1])
    return dict(corrected_measurement_rmse_hz=rmse(np.array(cor),0),
                raw_pll_measurement_rmse_hz=rmse(np.array(naive),0),valid_evaluated=len(cor))

def evaluate_learning(acq,basis,p,truth,history,meta):
    post=Posterior(basis.n); naive=Posterior(basis.n); result=[]
    for i,o in enumerate([o for o in acq.obs if o['group']=='train']):
        if o['valid']:
            post.update(o['row'],o['corrected_df_hz'],o['sigma_hz'])
            naive.update(o['naive_row'],o['naive_df_hz'],o['sigma_hz'])
        if (i+1)%15==0 or i+1==len(history):
            result.append({**history[i],**eval_post(post,naive,basis,p,truth,{**meta,'calibration_90_multiplier':None})})
    return result

def plot_case(out,case,b,p,shape,truth,post,basis,meta):
    fig,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained')
    for i,c in enumerate(['total','apex','bulk']):
        m,s=post.predict(basis.energy(p,c));t=truth[c].reshape(shape)[:,:,0];mm=m.reshape(shape)[:,:,0];ss=s.reshape(shape)[:,:,0]
        lo,hi=np.min([t,mm]),np.max([t,mm])
        for j,a in enumerate([t,mm,ss]):
            im=axs[i,j].imshow(a,origin='lower',extent=(*b['x'],*b['y']),cmap='magma' if j==2 else 'coolwarm',
                               vmin=0 if j==2 else lo,vmax=None if j==2 else hi)
            fig.colorbar(im,ax=axs[i,j],shrink=.8,label='eV')
            axs[i,j].set_title(f'{c.title()} · '+['ground truth','reconstructed','posterior SD'][j]);axs[i,j].set(xlabel='X (Å)',ylabel='Y (Å)')
    fig.suptitle(f'Synthetic case {case+1}: {meta["targets"]} training targets; {meta["training_time_s"]:.2f} s simulated dwell')
    fig.savefig(out/'truth_comparison.png',dpi=170);plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tipvoxel-dir',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('benchmark'))
    ap.add_argument('--budget',type=int,default=120);ap.add_argument('--calibration',type=int,default=20)
    ap.add_argument('--cases',type=int,default=2);ap.add_argument('--policies',nargs='+',default=['adaptive','spacefill','random'])
    ap.add_argument('--fixture-dir',type=Path,default=Path('fixtures'))
    args=ap.parse_args();sys.path.insert(0,str(args.tipvoxel_dir.resolve()))
    from TipVoxel_API import Simulator
    args.out.mkdir(parents=True,exist_ok=True);args.fixture_dir.mkdir(parents=True,exist_ok=True)
    results=[];curves=[]
    for case in range(args.cases):
        file=create_fixture(args.fixture_dir/f'case{case}.h5',case)
        # Known drift included in case 2; conservative safety margin accounts for full run duration.
        drift=(0.,0.,0.) if case==0 else (.012,-.008,.004)
        for policy in args.policies:
            t=time.perf_counter()
            with Simulator(file,drift_velocity_a_per_s=drift) as sim:
                b=sim.get_bounds()
                # Fixed margin across policies, to ensure identical evaluation domain.
                margin=np.abs(drift)*(args.budget+args.calibration)*.65
                b={a:(v[0]+m,v[1]-m) for (a,v),m in zip(b.items(),margin)}
                basis=EnergyBasis(b,28520,40,K_REF,6)
                post,naive,acq,hist,meta=run_acquisition(sim,b,basis,budget=args.budget,policy=policy,seed=123+case,
                                        calibration=args.calibration,drift=drift,noise_f=.10,model_sigma=.25)
            z=np.array([b['z'][0],b['z'][0]+.3,b['z'][0]+.7,b['z'][0]+1.4,b['z'][0]+3,b['z'][0]+6])
            p,shape=grid(b,31,z); truth=synthetic_truth(p,case)
            out=args.out/f'case{case+1}_{policy}';meta.update(dataset=file.name,case=case+1,wall_time_s=time.perf_counter()-t,
                        ground_truth='independent analytic exponents and off-grid Gaussian features')
            scores=eval_post(post,naive,basis,p,truth,meta)
            scores.update(detail_dynamics(acq,lambda v:synthetic_truth(v,case)['df']))
            # Independent held-out evaluation grid; all coordinates offset from candidate grid except boundaries.
            row={**{k:meta[k] for k in ['case','policy','targets','measurements','training_measurements','training_time_s','simulated_time_s','invalid_targets','calibration_90_multiplier','wall_time_s']},**scores}
            results.append(row)
            curves += [dict(case=case+1,policy=policy,**r) for r in evaluate_learning(acq,basis,p,truth,hist,meta)]
            save_outputs(out,b,basis,post,naive,acq,hist,meta,nout=31)
            plot_case(out,case,b,p,shape,truth,post,basis,meta)
            csv_write(args.out/'benchmark_metrics.csv',results);csv_write(args.out/'benchmark_curves.csv',curves)
            print(json.dumps(row),flush=True)
    (args.out/'benchmark_metrics.json').write_text(json.dumps(results,indent=2))
    fig,axs=plt.subplots(1,3,figsize=(12.5,4),layout='constrained')
    for policy in args.policies:
        for case in range(1,args.cases+1):
            data=[r for r in curves if r['case']==case and r['policy']==policy]
            if not data:continue
            for ax,key,label in zip(axs,['apex_rmse_ev','total_rmse_ev','df_rmse_hz'],['Apex energy RMSE (eV)','Total energy RMSE (eV)','Frequency RMSE (Hz)']):
                ax.plot([d['simulated_time_s'] for d in data],[d[key] for d in data],'-o' if case==1 else '--o',label=f'{policy}, case {case}',markersize=3)
                ax.set(xlabel='Training dwell (s)',ylabel=label);ax.grid(alpha=.25)
    axs[-1].legend(fontsize=7,frameon=False);fig.suptitle('Blind reconstruction: accuracy vs simulated acquisition time')
    fig.savefig(args.out/'benchmark_curves.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
