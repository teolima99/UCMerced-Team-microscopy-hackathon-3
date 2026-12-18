#!/usr/bin/env python3
"""Blind, dynamics-aware adaptive FM-AFM potential reconstruction using TipVoxel_API.
No equilibrium map queries or simulator diagnostics are used by the acquisition algorithm.
"""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from scipy.special import i1
from scipy.linalg import cho_factor, cho_solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV_A2_TO_N_M = 16.02176634
K_REF = 1800.0
ZAPEX = (0.48, 1.15)
ZBULK = (4.0, 9.0)

class EnergyBasis:
    """Gaussian partition of unity laterally; exponential vertical modes.
    Coefficients are dimensionless standardized energy amplitudes.
    Energy rows give eV at the supplied k; observation rows give Hz.
    """
    def __init__(self, bounds, f0, amp_pm, k=K_REF, ncenters=6,
                 apex_lengths=ZAPEX, bulk_lengths=ZBULK, zref="center"):
        self.bounds=np.array([bounds[c] for c in 'xyz'],float)
        self.f0=f0; self.k=k; self.A=amp_pm/100.; self.zref=zref
        self.apex_lengths=np.asarray(apex_lengths); self.bulk_lengths=np.asarray(bulk_lengths)
        self.lam=np.repeat(1/np.r_[self.apex_lengths,self.bulk_lengths],
                           [ncenters**2]*len(apex_lengths)+[6]*len(bulk_lengths))
        x=np.linspace(0,1,ncenters); xx,yy=np.meshgrid(x,x)
        self.centers=np.c_[xx.ravel(),yy.ravel()]
        self.width=.75/(ncenters-1)
        self.nap=ncenters**2*len(apex_lengths)
        self.n=len(self.lam)
        # Scaling proportional to k, so acquisition is invariant to chosen energy calibration.
        self.scale=np.r_[np.full(self.nap,.18),np.tile([.65,.20,.20,.12,.12,.12],len(bulk_lengths))]*(k/K_REF)
        self.freq_factor=f0/(2*k)*EV_A2_TO_N_M*self.lam**2*(2*i1(self.lam*self.A)/(self.lam*self.A))
        if zref=='closest': self.freq_factor*=np.exp(-self.lam*self.A)

    def lateral(self,p):
        p=np.atleast_2d(p); xy=(p[:,:2]-self.bounds[:2,0])/np.diff(self.bounds[:2],axis=1).ravel()
        d2=np.sum((xy[:,None,:]-self.centers[None,:,:])**2,axis=-1)
        r=np.exp(-d2/(2*self.width**2)); r/=r.sum(axis=1,keepdims=True)
        u,v=(2*xy-1).T
        b=np.c_[np.ones(len(p)),u,v,u*v,u*u-1/3,v*v-1/3]
        return r,b

    def energy(self,p,component='total'):
        p=np.atleast_2d(p); r,b=self.lateral(p)
        lat=np.concatenate([r]*len(self.apex_lengths)+[b]*len(self.bulk_lengths),axis=1)
        q=lat*np.exp(-(p[:,2:3]-self.bounds[2,0])*self.lam)*self.scale
        if component=='apex': q[:,self.nap:]=0
        if component=='bulk': q[:,:self.nap]=0
        return q

    def frequency(self,p): return self.energy(p)*self.freq_factor

    def force(self,p,component='total'):
        # -dU/dz, 1 eV/Angstrom = 1.602176634 nN
        return self.energy(p,component)*self.lam*1.602176634

class Posterior:
    def __init__(self,n):
        self.mu=np.zeros(n); self.C=np.eye(n)
    def update(self,x,y,sigma):
        x=np.asarray(x); cx=self.C@x
        v=float(x@cx+sigma*sigma)
        innovation=float(y-x@self.mu)
        self.mu+=cx*(innovation/v)
        self.C-=np.outer(cx,cx)/v
        self.C=(self.C+self.C.T)*.5
    def predict(self,x):
        return x@self.mu,np.sqrt(np.maximum(0,np.einsum('ij,ij->i',x@self.C,x)))

def grid(bounds,nxy,z):
    xx,yy,zz=np.meshgrid(np.linspace(*bounds['x'],nxy),np.linspace(*bounds['y'],nxy),z,indexing='xy')
    return np.c_[xx.ravel(),yy.ravel(),zz.ravel()],xx.shape

def make_candidates(bounds,nxy=13):
    z0,z1=bounds['z']; span=z1-z0
    zs=np.unique(z0+np.minimum(np.array([.06,.32,.68,1.15,1.9,3.,4.8,7.5,12.,20.,29.]),span-.04))
    zs=zs[zs>=z0]
    return grid(bounds,nxy,zs)[0],zs

class Acquisition:
    def __init__(self,sim,basis,drift=(0.,0.,0.),noise_f=.12,noise_phase=.001,
                 noise_amp=.04,noise_log_i=.025,model_sigma=.28,seed=0):
        self.sim=sim; self.basis=basis; self.settings=sim.get_settings(); self.rng=np.random.default_rng(seed)
        self.noise_f=noise_f; self.noise_phase=noise_phase; self.noise_amp=noise_amp; self.noise_log_i=noise_log_i
        self.model_sigma=model_sigma; self.drift=np.asarray(drift); self.stage=None
        self.raw=[]; self.obs=[]; self.gamma=math.pi*self.settings.resonance_hz/self.settings.quality_factor
        self.dt=.014
    def start(self,p):
        self.sim.reset(*p); self.stage=float(p[2])
    def movement_time(self,z):
        return np.clip(self.settings.z_settling_tau_s*np.log(np.maximum(np.abs(z-self.stage),.08)/.08),.034,.15)
    def move(self,p,dwell):
        m=self.sim.measure(*map(float,p),dwell_s=float(dwell))
        self.stage=p[2]+(self.stage-p[2])*np.exp(-dwell/self.settings.z_settling_tau_s)
        loc=np.array([p[0],p[1],self.stage])+self.drift*m.time_s
        d=asdict(m)
        d['frequency_shift_hz']+=self.rng.normal(0,self.noise_f)
        d['phase_error_rad']+=self.rng.normal(0,self.noise_phase)
        d['amplitude_pm']=max(.01,d['amplitude_pm']+self.rng.normal(0,self.noise_amp))
        d['current_na']*=np.exp(self.rng.normal(0,self.noise_log_i))
        d.update(actual_est_x_a=loc[0],actual_est_y_a=loc[1],actual_est_z_a=loc[2])
        self.raw.append(d)
        return d,loc
    def target(self,p,group='train'):
        t0=self.sim.elapsed_time_s; first=float(self.movement_time(p[2]))
        samples=[self.move(p,first),self.move(p,self.dt),self.move(p,self.dt)]
        def good(s):
            return all(abs(d['phase_error_rad'])<1.35 and d['amplitude_pm']>.25*self.settings.reference_amplitude_pm for d,_ in s)
        # Poor lock at the movement endpoint triggers a longer wait, then a new triplet.
        for _ in range(3):
            if good(samples): break
            samples=[self.move(p,.15),self.move(p,self.dt),self.move(p,self.dt)]
        ds=[d for d,_ in samples]; loc=np.array([q for _,q in samples])
        phase=np.array([d['phase_error_rad'] for d in ds])
        amp=np.array([d['amplitude_pm'] for d in ds])/self.settings.reference_amplitude_pm
        drive=np.array([d['frequency_shift_hz'] for d in ds]); wt=np.array([1.,4.,1.])/6.
        # Exact integrated phase identity; Simpson approximates its smooth integral.
        corrected=wt@drive + ((phase[2]-phase[0])/(2*self.dt)+self.gamma*(wt@(np.sin(phase)/amp)))/(2*np.pi)
        row=wt@self.basis.frequency(loc)
        # First order independent readout error propagation + model discrepancy floor.
        phase_jac=np.array([-1.,0.,1.])/(2*self.dt*2*np.pi)+self.gamma/(2*np.pi)*wt*np.cos(phase)/amp
        amp_jac=-self.gamma/(2*np.pi)*wt*np.sin(phase)/(amp**2*self.settings.reference_amplitude_pm)
        sigma=np.sqrt(self.model_sigma**2+self.noise_f**2*(wt@wt)+self.noise_phase**2*(phase_jac@phase_jac)+self.noise_amp**2*(amp_jac@amp_jac))
        o=dict(group=group,command_x_a=float(p[0]),command_y_a=float(p[1]),command_z_a=float(p[2]),
               estimate_x_a=float(loc[-1,0]),estimate_y_a=float(loc[-1,1]),estimate_z_a=float(loc[-1,2]),
               t_s=self.sim.elapsed_time_s,cost_s=self.sim.elapsed_time_s-t0,corrected_df_hz=float(corrected),
               naive_df_hz=float(drive[-1]),current_na=ds[-1]['current_na'],sigma_hz=float(sigma),
               valid=good(samples),row=row,naive_row=self.basis.frequency(loc[-1:])[0],locations=loc)
        self.obs.append(o)
        return o

def choose_anchors(candidates,zs,bounds,rng,nreserve=0):
    # Deterministic lower/middle/far anchors, with lateral positions spread.
    ix=rng.permutation(len(candidates))
    ids=[]
    mid=np.array([np.mean(bounds['x']),np.mean(bounds['y'])])
    for z in [zs[0],zs[min(3,len(zs)-1)],zs[-1],zs[len(zs)//2]]:
        subset=ix[np.isclose(candidates[ix,2],z)]
        # one central and two well-spaced positions
        center=subset[np.argmin(np.linalg.norm(candidates[subset,:2]-mid,axis=1))]
        ids.append(int(center))
        pool=subset[subset!=center]
        first=pool[np.argmax(np.linalg.norm(candidates[pool,:2]-mid,axis=1))]
        ids.append(int(first))
        ids.append(int(pool[np.argmax(np.linalg.norm(candidates[pool,:2]-candidates[first,:2],axis=1))]))
    return list(dict.fromkeys(ids))

def run_acquisition(sim,bounds,basis,budget=120,policy='adaptive',seed=0,calibration=18,
                    drift=(0.,0.,0.),noise_f=.12,noise_phase=.001,noise_amp=.04,
                    noise_log_i=.025,model_sigma=.28,nxy=13,stop_sd=None):
    rng=np.random.default_rng(seed)
    acq=Acquisition(sim,basis,drift=drift,noise_f=noise_f,noise_phase=noise_phase,
                    noise_amp=noise_amp,noise_log_i=noise_log_i,model_sigma=model_sigma,seed=seed+300)
    cand,zs=make_candidates(bounds,nxy)
    if budget<12 or budget+calibration>len(cand): raise ValueError('Budget must be >=12 and fit the candidate grid.')
    H=basis.frequency(cand)
    target,_=grid(bounds,11,np.array([bounds['z'][0],bounds['z'][0]+.5,bounds['z'][0]+1.3,
                                      min(bounds['z'][1],bounds['z'][0]+4)]))
    # A-optimal criterion: integrated energy uncertainty in total, apex, and bulk.
    eval_rows=[basis.energy(target,c) for c in ['total','apex','bulk']]
    # equal emphasis relative to prior energy variances; avoid privileging large bulk scale
    W=sum((r.T@r)/(np.sum(r*r)) for r in eval_rows)/3
    if policy=='focused':
        near,_=grid(bounds,11,np.array([bounds['z'][0],bounds['z'][0]+.35,bounds['z'][0]+.8]))
        F=basis.frequency(near)
        W=.55*W+.45*(F.T@F)/np.sum(F*F)
    Eap=eval_rows[1]
    post=Posterior(basis.n); naive=Posterior(basis.n)
    # Independent log-current model, not a conversion of current to interaction energy.
    Ipost=Posterior(len(basis.centers)+3)
    def current_features(p):
        lat,_=basis.lateral(p); z=(p[:,2]-basis.bounds[2,0])
        return np.c_[3*lat,np.ones(len(p))*3,z*.5,np.log1p(np.maximum(z,0.))]
    Ic=current_features(cand)
    anchors=choose_anchors(cand,zs,bounds,rng)
    reserved=rng.choice(np.setdiff1d(np.arange(len(cand)),anchors),calibration,replace=False)
    unavailable=np.zeros(len(cand),bool); unavailable[reserved]=True
    # Space-filling baseline on same candidates: distance in normalized XYZ with compressed high-z axis.
    scaled=cand.copy(); scaled[:,:2]=(scaled[:,:2]-basis.bounds[:2,0])/np.diff(basis.bounds[:2],axis=1).ravel()
    scaled[:,2]=np.log1p(cand[:,2]-basis.bounds[2,0])/np.log1p(np.ptp(basis.bounds[2]))
    dist=np.full(len(cand),np.inf)
    initial=np.array([np.mean(bounds['x']),np.mean(bounds['y']),bounds['z'][1]])
    acq.start(initial); history=[]; selected=[]
    for i in range(budget):
        if i<len(anchors): j=anchors[i]
        elif policy=='focused' and (i-len(anchors)) < int(.77*(budget-len(anchors))):
            # Blocked, low-Z coverage prevents model-driven undersampling of fine chemical corrugation.
            # The order is far to near so stage travel is modest. At each height maximize lateral coverage.
            progress=(i-len(anchors))/max(1,budget-len(anchors))
            schedule=[(.07,-3),(.14,5),(.25,3),(.43,2),(.53,1),(.77,0)]
            zindex=next(idx for end,idx in schedule if progress<end)
            zsel=zs[max(-len(zs),min(len(zs)-1,zindex))]
            mask=np.isclose(cand[:,2],zsel)&~unavailable
            if mask.any():
                local=np.flatnonzero(mask)
                prior_sel=[j for j in selected if np.isclose(cand[j,2],zsel)]
                if prior_sel:
                    dd=np.min(np.sum((scaled[local,None,:2]-scaled[prior_sel][None,:,:2])**2,axis=2),axis=1)
                    j=int(local[np.argmax(dd)])
                else:j=int(local[np.argmax(np.einsum('ij,ij->i',H[local]@post.C,H[local]))])
            else:
                score=dist.copy();score[unavailable]=-np.inf;j=int(np.argmax(score))
        elif policy in ('adaptive','focused') or (policy=='hybrid' and i%3!=0):
            v=H@post.C
            reduction=np.einsum('ij,ij->i',v@W,v)/(np.einsum('ij,ij->i',v,H)+model_sigma**2+noise_f**2)
            # Predicted lateral current contrast relative to same-height median after enough pilot observations.
            pred=Ic@Ipost.mu
            contrast=np.zeros(len(cand))
            for z in zs:
                mask=np.isclose(cand[:,2],z); d=abs(pred[mask]-np.median(pred[mask]))
                contrast[mask]=np.minimum(d/1.2,1)
            cost=acq.movement_time(cand[:,2])+2*acq.dt
            score=reduction*(1+.35*contrast)/cost
            score[unavailable]=-np.inf; j=int(np.argmax(score))
        elif policy=='spacefill' or policy=='hybrid':
            score=dist.copy(); score[unavailable]=-np.inf; j=int(np.argmax(score))
        elif policy=='random':
            j=int(rng.choice(np.flatnonzero(~unavailable)))
        else: raise ValueError(policy)
        unavailable[j]=True; selected.append(j)
        dist=np.minimum(dist,np.sum((scaled-scaled[j])**2,axis=1))
        o=acq.target(cand[j])
        if o['valid']:
            post.update(o['row'],o['corrected_df_hz'],o['sigma_hz'])
            naive.update(o['naive_row'],o['naive_df_hz'],o['sigma_hz'])
            if abs(o['current_na'])>1e-16:
                p=np.array([[o['estimate_x_a'],o['estimate_y_a'],o['estimate_z_a']]])
                Ipost.update(current_features(p)[0],np.log(abs(o['current_na'])),.18)
        apex_sd=np.sqrt(np.trace(post.C@(Eap.T@Eap))/len(Eap))
        history.append(dict(targets=i+1,measurement_calls=sim.measurement_count,simulated_time_s=sim.elapsed_time_s,
                            apex_rms_sd_ev=float(apex_sd),integrated_relative_variance=float(np.sum(W*post.C))))
        if stop_sd is not None and i>=max(24,len(anchors)) and apex_sd<stop_sd: break
    # These observations are reserved in advance and never used to update posterior.
    cal=[]
    for j in reserved:
        o=acq.target(cand[j],group='calibration')
        if o['valid']:
            m,s=post.predict(o['row'][None]); cal.append(abs(o['corrected_df_hz']-m[0])/np.hypot(s[0],o['sigma_hz']))
    # conservative 90% split-conformal predictive interval (exchangeability only approximate with dynamics).
    if len(cal)>=9:
        rank=int(np.ceil((len(cal)+1)*.9))
        q=float(np.sort(cal)[min(rank,len(cal))-1])
    else: q=None
    meta=dict(policy=policy,targets=len(selected),calibration_targets=calibration,calibration_valid=len(cal),
              measurements=sim.measurement_count,simulated_time_s=sim.elapsed_time_s,
              training_measurements=history[-1]['measurement_calls'],training_time_s=history[-1]['simulated_time_s'],
              invalid_targets=sum(not o['valid'] for o in acq.obs),calibration_90_multiplier=q,
              model_sigma_hz=model_sigma,noise_frequency_hz=noise_f,noise_phase_rad=noise_phase,noise_amplitude_pm=noise_amp,
              noise_log_current=noise_log_i,seed=seed,settings=asdict(sim.get_settings()),drift_estimate_a_per_s=list(drift))
    return post,naive,acq,history,meta

def csv_write(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def save_outputs(out,bounds,basis,post,naive,acq,history,meta,nout=41):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    z0,z1=bounds['z']; z=np.unique(np.r_[np.linspace(z0,min(z0+5,z1),31),np.linspace(min(z0+5,z1),z1,21)])
    p,shape=grid(bounds,nout,z)
    data={}
    for comp in ['total','apex','bulk']:
        mu,sd=post.predict(basis.energy(p,comp)); data[comp+'_energy_ev']=mu.reshape(shape); data[comp+'_sd_ev']=sd.reshape(shape)
        data[comp+'_force_nn']=(basis.force(p,comp)@post.mu).reshape(shape)
    mu,sd=post.predict(basis.frequency(p)); data['frequency_hz']=mu.reshape(shape);data['frequency_sd_hz']=sd.reshape(shape)
    data['naive_total_energy_ev']=(basis.energy(p)@naive.mu).reshape(shape)
    np.savez_compressed(out/'reconstruction.npz',x=np.linspace(*bounds['x'],nout),y=np.linspace(*bounds['y'],nout),z=z,**data,
                        coefficients=post.mu,covariance=post.C)
    csv_write(out/'measurements.csv',acq.raw)
    csv_write(out/'target_observations.csv',[{k:v for k,v in o.items() if k not in ('row','naive_row','locations')} for o in acq.obs])
    csv_write(out/'learning_curve.csv',history)
    meta.update(energy_calibration_k_n_per_m=basis.k,reference_z_convention=basis.zref,
                apex_decay_lengths_a=basis.apex_lengths.tolist(),bulk_decay_lengths_a=basis.bulk_lengths.tolist(),
                lateral_centers_per_axis=int(np.sqrt(len(basis.centers))),bounds={k:list(v) for k,v in bounds.items()})
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,comp in enumerate(['total','apex','bulk']):
        im=axs[0,i].imshow(data[comp+'_energy_ev'][:,:,0],origin='lower',extent=(*bounds['x'],*bounds['y']),cmap='coolwarm')
        axs[0,i].set_title(comp.title()+' energy (eV)');fig.colorbar(im,ax=axs[0,i],shrink=.8)
        im=axs[1,i].imshow(data[comp+'_sd_ev'][:,:,0],origin='lower',extent=(*bounds['x'],*bounds['y']),cmap='magma')
        axs[1,i].set_title('Posterior SD (eV)');fig.colorbar(im,ax=axs[1,i],shrink=.8)
    for ax in axs.flat:ax.set(xlabel='X (Å)',ylabel='Y (Å)')
    fig.suptitle(f"Conditional potential reconstruction | k={basis.k:g} N/m | z={z[0]:.2f} Å")
    fig.savefig(out/'energy_maps.png',dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tipvoxel-dir',required=True,type=Path);parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=Path('run'));parser.add_argument('--budget',type=int,default=150)
    parser.add_argument('--calibration',type=int,default=24);parser.add_argument('--policy',choices=['focused','hybrid','adaptive','spacefill','random'],default='adaptive')
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--spring-constant',type=float,default=None)
    parser.add_argument('--z-reference',choices=['center','closest'],default='center')
    parser.add_argument('--drift',nargs=3,type=float,default=[0,0,0]);parser.add_argument('--noise-f',type=float,default=.12)
    parser.add_argument('--noise-phase',type=float,default=.001);parser.add_argument('--noise-amp',type=float,default=.04)
    parser.add_argument('--noise-log-current',type=float,default=.025);parser.add_argument('--model-sigma',type=float,default=.28)
    parser.add_argument('--centers',type=int,default=6);parser.add_argument('--candidate-xy',type=int,default=13)
    parser.add_argument('--stop-apex-sd',type=float,default=None,help='Optional conditional apex RMS SD threshold (eV).')
    args=parser.parse_args()
    if args.spring_constant is not None and args.spring_constant<=0:parser.error('Spring constant must be positive.')
    if args.centers<2 or args.candidate_xy<3 or args.model_sigma<=0:parser.error('Invalid basis/candidate/noise settings.')
    if args.calibration<0 or min(args.noise_f,args.noise_phase,args.noise_amp,args.noise_log_current)<0:parser.error('Invalid noise or calibration count.')
    sys.path.insert(0,str(args.tipvoxel_dir.resolve()))
    from TipVoxel_API import Simulator
    start=time.perf_counter()
    # Model drift calibration is assumed known; protect all candidate positions for conservative dwell bound.
    with Simulator(args.data,drift_velocity_a_per_s=tuple(args.drift)) as sim:
        b=sim.get_bounds(); margins=np.abs(args.drift)*(args.budget+args.calibration)*.65
        b={a:(v[0]+m,v[1]-m) for (a,v),m in zip(b.items(),margins)}
        if any(lo>=hi for lo,hi in b.values()):parser.error('Drift safety margin exhausts the domain; reduce budget or drift.')
        if b['z'][1]-b['z'][0]<.5:parser.error('Need at least 0.5 Å of usable Z range.')
        md=sim.get_metadata()
        basis=EnergyBasis(b,md['resonance_frequency'],md['oscillation_amplitude'],args.spring_constant or K_REF,args.centers,zref=args.z_reference)
        result=run_acquisition(sim,b,basis,args.budget,args.policy,args.seed,args.calibration,args.drift,args.noise_f,
                               args.noise_phase,args.noise_amp,args.noise_log_current,args.model_sigma,args.candidate_xy,args.stop_apex_sd)
    post,naive,acq,hist,meta=result
    meta.update(dataset=str(args.data.name),spring_constant_measured_or_provided=args.spring_constant is not None,
                wall_time_s=time.perf_counter()-start,energy_warning='If k was not provided, energy is normalized to k=1800 N/m; rescale by actual k/1800. Z convention assumed.')
    save_outputs(args.out,b,basis,post,naive,acq,hist,meta)
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
