#!/usr/bin/env python3
"""Physics-constrained AFM-guided PL super-resolution, experimental data.
All coordinates are array row/column, shown origin=lower; physical axes in micrometers.
No high-resolution PL labels are used. Outputs are predictions, not measured optical resolution.
"""
import argparse, json, csv, pathlib, hashlib, warnings
import numpy as np
from scipy import ndimage as ndi, optimize, special
from matplotlib import pyplot as plt
import igor2.binarywave as bw
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge

N=(64,128); DX=20/128; DY=10/64
Y,X=np.meshgrid((np.arange(N[0])+.5)*DY-5,(np.arange(N[1])+.5)*DX-10,indexing='ij')
PY,PX=np.meshgrid((np.arange(22)-10.5)*.5,(np.arange(40)-19.5)*.5,indexing='ij')
# Stable conservative evaluation subset, fixed prior to PL fitting.
CORE=(abs(PX)<=7.75)&(abs(PY)<=3.25)
RNG=np.random.default_rng(82)
def corr(a,b):
    a=np.ravel(a);b=np.ravel(b)
    return float(np.corrcoef(a,b)[0,1])
def flatten(a):
    y,x=np.indices(a.shape)
    A=np.stack([np.ones_like(x),x,y],-1)
    return a-A@np.linalg.lstsq(A.reshape(-1,3),a.ravel(),rcond=None)[0]
def robust(a):
    a=np.asarray(a,dtype=float);lo,hi=np.nanpercentile(a,[1,99])
    a=np.clip(a,lo,hi);return (a-np.mean(a))/(np.std(a)+1e-12)
def coord_sample(im,x,y,dx=DX,dy=DY,mode='nearest'):
    return ndi.map_coordinates(im,[(y/dy)+(im.shape[0]-1)/2,(x/dx)+(im.shape[1]-1)/2],order=1,mode=mode)
def transform(x,y,p):
    tx,ty,ang=p; a=np.deg2rad(ang)
    return np.cos(a)*x-np.sin(a)*y+tx,np.sin(a)*x+np.cos(a)*y+ty
def inverse(x,y,p):
    tx,ty,ang=p;a=np.deg2rad(ang);x=x-tx;y=y-ty
    return np.cos(a)*x+np.sin(a)*y,-np.sin(a)*x+np.cos(a)*y
def blur(im,fwhm):
    return ndi.gaussian_filter(im,fwhm/2.35482/DX,mode='nearest')
def observe_blurred(im,p,px=PX,py=PY,aperture=True):
    # Physical integration over optical 0.5 um square pixels using 3x3 quadrature.
    offs=[-1/6,0,1/6] if aperture else [0]
    res=0
    for ox in offs:
        for oy in offs:
            xx,yy=transform(px+ox,py+oy,p);res=res+coord_sample(im,xx,yy)
    return res/len(offs)**2
def observe(im,p,fwhm=.6,px=PX,py=PY):
    return observe_blurred(blur(im,fwhm),p,px,py)
def valid(p,margin=.45):
    x,y=transform(PX,PY,p)
    return (abs(x)<10-margin)&(abs(y)<5-margin)
def load_data(d):
    topo=np.load(d/'topo.npy').astype(float);tfp=np.load(d/'tfp.npy').astype(float)*1e6
    shift=np.load(d/'shift.npy').astype(float)
    pl=np.load(d/'PL_brightness_ROI.npy').astype(float)
    raw=np.loadtxt(d/'PL_brightness_raw.txt')
    ibw=bw.load(str(d/'wrinkle705.ibw'))['wave']['wData'][:,:,0].T
    assert topo.shape==N and pl.shape==(22,40) and np.allclose(ibw,topo,rtol=0,atol=1e-12)
    k=bw.load(str(d/'wrinkle_region_kpfm.ibw'))['wave']
    kmap=k['wData'].transpose(1,0,2).astype(float)
    labels=[i.decode() for i in k['labels'][2][1:]]
    return topo,tfp,shift,pl,raw,kmap,labels
def raw_alignment(raw,pl):
    # Recreate provided ROI from unrotated full image using the helper's reflection and ~95° rotation.
    yi,xi=np.indices(pl.shape); raw=raw[::-1].copy()
    def warp(p):
        ox,oy,a=p;ang=np.deg2rad(a); x=xi+ox-45;y=yi+oy-45
        return ndi.map_coordinates(raw,[np.sin(ang)*x+np.cos(ang)*y+45,np.cos(ang)*x-np.sin(ang)*y+45],order=1,mode='nearest')
    res=optimize.minimize(lambda p: np.mean((warp(p)-pl)**2),[25,30,95],method='Powell',bounds=[(23,27),(28,32),(92,98)],options={'xtol':1e-5})
    return res.x,warp(res.x)
def register_k(topo,k):
    ref=robust(flatten(topo)); h=flatten(k[:,:,0])
    inner=(abs(X)<9)&(abs(Y)<4.5)
    def get(p,ch): 
        x,y=transform(X,Y,p);return coord_sample(ch,x,y,20/256,20/256)
    def objective(p):
        a=get(p,h); return 1-corr(ref[inner],robust(flatten(a))[inner])
    res=optimize.minimize(objective,[0,0,0],method='Powell',bounds=[(-1,1),(-1,1),(-3,3)],options={'xtol':1e-5})
    return res.x,np.stack([get(res.x,k[:,:,i]) for i in range(k.shape[-1])]),1-res.fun
def register_pl(topo,pl,training):
    # Registration uses independently measured morphology, and only training optical pixels in CV.
    # A positive morphology/PL correspondence is apparent in the wrinkle landmark.
    h=blur(flatten(topo),.6)
    obs=lambda p: observe_blurred(h,p)
    def obj(p):
        return 1-corr(obs(p)[training],pl[training])+.003*((p[0]/1.6)**2+(p[1]/1.6)**2+(p[2]/6)**2)
    bounds=[(-1.6,1.6),(-1.6,1.6),(-6,6)]
    candidates=[optimize.minimize(obj,[x,0,0],method='Powell',bounds=bounds,options={'xtol':1e-3}) for x in [0,-.7,.7]]
    res=min(candidates,key=lambda q:q.fun)
    return res.x,corr(obs(res.x)[training],pl[training])
def channels(topo,tfp,shift,k,extra=None):
    h=flatten(topo)*1e9
    grad=np.hypot(*np.gradient(ndi.gaussian_filter(h,.8)))
    v=[h,ndi.gaussian_filter(h,2),h-ndi.gaussian_filter(h,5),grad,tfp,ndi.gaussian_filter(tfp,2),shift,ndi.gaussian_filter(shift,2),flatten(k[0])*1e9,k[1],k[2],k[3]]
    names=['height_nm','height_smooth','height_highpass','slope','tfp_us','tfp_smooth','shift_hz','shift_smooth','kpfm_height_nm','amplitude','phase','potential_V']
    if extra is not None:
        for name,a in extra.items(): names.append(name);v.append(a)
    return np.stack([robust(a) for a in v]),names
def temporal_features(d):
    """Optional full instantaneous-frequency array, using organizers' 10 MHz/4000 onset.
    Returns summary windows, not inferred PL lifetime. Refuses incomplete files."""
    cache=d/'temporal_features.npz'
    if cache.exists():
        with np.load(cache) as z: return {n:z[n] for n in z.files}
    f=d/'instfreq.npy'
    if not f.exists(): return None
    a=np.load(f,mmap_mode='r')
    if a.shape[:2] not in [N,N[::-1]] or a.shape[-1]!=40000: raise ValueError(a.shape)
    # Orientation must be verified against the supplied TFP/shift maps before use.
    # Try the native array ordering and flips, compare measured early dip timing/magnitude.
    out={n:np.zeros(a.shape[:2]) for n in ['temporal_early','temporal_mid','temporal_late','temporal_dip','temporal_timing']}
    for i in range(a.shape[0]):
        b=np.asarray(a[i],dtype=float)
        base=np.mean(b[:,3000:4000],axis=1)
        for name,start,stop in [('temporal_early',4000,5500),('temporal_mid',5500,9500),('temporal_late',9500,18000)]:
            out[name][i]=np.mean(b[:,start:stop],axis=1)-base
        w=ndi.uniform_filter1d(b[:,4000:6500],size=21,axis=1); out['temporal_dip'][i]=np.min(w,axis=1)-base
        out['temporal_timing'][i]=np.argmin(w,axis=1)*.1
    ref=np.load(d/'shift.npy'); tfp=np.load(d/'tfp.npy')
    def oriented(a,j):
        if a.shape!=N:a=a.T
        return a[::(-1 if j&1 else 1),::(-1 if j&2 else 1)]
    scores=[abs(corr(oriented(out['temporal_dip'],j),ref))+abs(corr(oriented(out['temporal_timing'],j),tfp)) for j in range(4)]
    j=int(np.argmax(scores))
    print('Optional trace orientation scores',scores,'chosen',j)
    if scores[j]<.5: warnings.warn('Raw trace orientation insufficiently verified; excluding optional features');return None
    ans={n:oriented(a,j) for n,a in out.items()}
    np.savez_compressed(cache,**ans)
    (d/'temporal_features.json').write_text(json.dumps({'shape':list(a.shape),'source_file':'instfreq.npy','sample_rate_Hz':1e7,'light_onset_bin':4000,'baseline_bins':[3000,4000],'window_bins':{'early':[4000,5500],'mid':[5500,9500],'late':[9500,18000],'dip_timing':[4000,6500]},'dip_smoothing_samples':21,'orientation_code':j,'orientation_scores':scores,'dip_vs_provided_shift_pearson':corr(ans['temporal_dip'],ref),'timing_vs_provided_tfp_pearson':corr(ans['temporal_timing'],tfp),'timing_note':'Raw window-relative dip timing is not the supplied TFP definition or a PL lifetime.'},indent=2))
    return ans
def basis(feat,kind):
    # Low capacity nonlinear basis, fitted via regularized weak supervision.
    # Centered and variance-normalized features; no fine PL labels.
    afm=list(feat)+[robust(feat[i]**2) for i in [0,3,4,6,11]]+[robust(feat[0]*feat[4]),robust(feat[0]*feat[6])]
    xy=[robust(X),robust(Y)]
    for cy in np.arange(-4,4.1,2):
        for cx in np.arange(-9,9.1,2):
            xy.append(np.exp(-((X-cx)**2+(Y-cy)**2)/(2*1.6**2)))
    if kind=='afm': a=afm
    elif kind=='spatial':a=xy
    elif kind=='hybrid':a=afm+xy
    elif kind=='topography': a=afm[:4]
    else: raise ValueError(kind)
    return np.asarray(a)
def design(b,p,fwhm):
    return np.stack([observe(z,p,fwhm) for z in b],-1)
def fit_map(b,A,pl,mask,alpha,weights=None):
    xx=A[mask];yy=pl[mask];means=xx.mean(0);std=np.maximum(xx.std(0),.15)
    model=Ridge(alpha=alpha).fit((xx-means)/std,yy,sample_weight=weights)
    high=model.intercept_+np.tensordot(model.coef_/std,b-means[:,None,None],axes=1)
    return np.maximum(high,1e-6),model
def score(y,p):
    return {'rmse':float(np.sqrt(mean_squared_error(y,p))),'mae':float(mean_absolute_error(y,p)),'r2':float(r2_score(y,p)),'pearson':corr(y,p)}
def spatial_folds(mask):
    # Four vertical contiguous test strips, one optical-pixel guard zone.
    cols=np.unique(np.where(mask)[1])
    for block in np.array_split(cols,4):
        te=mask&np.isin(np.indices(mask.shape)[1],block)
        train=mask&~ndi.binary_dilation(te,iterations=1)
        yield train,te
def ensemble(b,topo,pl,mask,p,alpha,draws,seed,base_fwhm=.6):
    rng=np.random.default_rng(seed); maps=[];preds=[];params=[]
    block=(np.indices(pl.shape)[0]//4)*10+np.indices(pl.shape)[1]//4
    ids=np.unique(block[mask])
    for i in range(draws):
        chosen=rng.choice(ids,len(ids),replace=True); counts=np.bincount(chosen,minlength=block.max()+1)
        weights=counts[block[mask]]
        if weights.sum()==0: continue
        q=np.asarray(p)+rng.normal([0,0,0],[.16,.16,.7])
        fwhm=rng.uniform(.4,.9)
        A=design(b,q,fwhm)
        m,_=fit_map(b,A,pl,mask,alpha*rng.uniform(.7,1.5),weights)
        maps.append(m);preds.append(observe(m,q,fwhm));params.append([*q,fwhm])
    return np.asarray(maps),np.asarray(preds),np.asarray(params)
def interp_to_afm(pl,p):
    x,y=inverse(X,Y,p); coords=[y/.5+10.5,x/.5+19.5]
    z=ndi.map_coordinates(pl,coords,order=1,mode='constant',cval=np.nan)
    return z
def fit_trace(file,seed):
    arr=np.loadtxt(file); y=arr[158:-2000,1]; time=np.linspace(0,2500,len(y))
    # Reproduce organizer time scale; file first column unit unspecified.
    # Fit amplitude, nonnegative background, stretched exponential with Poisson weighting.
    def fit(c):
        def pred(p): return p[0]*np.exp(-np.power(time/p[1],p[2]))+p[3]
        def residual(p):
            m=np.maximum(pred(p),1e-9)
            return np.sign(m-c)*np.sqrt(np.maximum(2*(m-c+special.xlogy(c,c/m)),0))
        o=optimize.least_squares(residual,[c.max()-np.median(c[-200:]),80,.7,np.median(c[-200:])],bounds=([1,.1,.2,0],[1e5,2000,1.5,1e4]),max_nfev=200)
        p=o.x; return p,pred(p),p[1]*special.gamma(1+1/p[2])
    p,pred,tau=fit(y); rng=np.random.default_rng(seed)
    boot=np.array([fit(rng.poisson(pred))[2] for _ in range(25)])
    # Reproduce nominal notebook's normalized, zero-background model as comparison.
    norm=(y-y.min())/(y.max()-y.min())
    op,_=optimize.curve_fit(lambda t,a,b: np.exp(-(t/a)**b),time,norm,bounds=([1,.01],[1000,1]))
    helper_tau=op[0]*special.gamma(1+1/op[1])
    return {'file':file.name,'tau_stretch_ns_helper_axis':float(p[1]),'beta':float(p[2]),'amplitude':float(p[0]),'background':float(p[3]),'mean_lifetime_ns_helper_axis':float(tau),'fit_sd_ns':float(boot.std(ddof=1)),'notebook_mean_ns':float(helper_tau),'raw_axis_if_ps_mean_ns':float(tau*(arr[158:-2000,0][-1]-arr[158,0])/1000/2500),'trace_rmse_counts':float(np.sqrt(np.mean((pred-y)**2)))},time,y,pred
def lifetime_design(b,intensity,p,cols,rows,fwhm,weighted=True):
    px=(cols-19.5)*.5;py=(rows-10.5)*.5
    if weighted:
        I=observe(intensity,p,fwhm,px,py)
        return np.stack([observe(z*intensity,p,fwhm,px,py)/I for z in b],-1)
    return np.stack([observe(z,p,fwhm,px,py) for z in b],-1)
def lifetime_fit(b,A,tau,mask,alpha,sd=None):
    yy=tau[mask];xx=A[mask]
    m=Ridge(alpha=alpha).fit(xx,yy)
    pred=m.intercept_+np.tensordot(m.coef_,b,axes=1)
    return np.clip(pred,1,1000),m
def writecsv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fig_maps(path,maps,extent=None,cols=3):
    n=len(maps);fig,axs=plt.subplots(int(np.ceil(n/cols)),cols,figsize=(4.5*cols,3.3*int(np.ceil(n/cols))),layout='constrained',squeeze=False)
    for ax,(title,z,cmap,lim) in zip(axs.ravel(),maps):
        kw={'vmin':lim[0],'vmax':lim[1]} if lim else {}
        im=ax.imshow(z,origin='lower',extent=extent,cmap=cmap,**kw)
        ax.set_title(title,fontsize=11);ax.set_xlabel('x (µm)' if extent else 'column');ax.set_ylabel('y (µm)' if extent else 'row');fig.colorbar(im,ax=ax,shrink=.75)
    for ax in axs.ravel()[n:]:ax.axis('off')
    fig.savefig(path,dpi=170);plt.close(fig)
def main(d,out,draws=36,full_temporal=False):
    out.mkdir(parents=True,exist_ok=True)
    topo,tfp,shift,pl,raw,k,labels=load_data(d)
    rp,rfit=raw_alignment(raw,pl)
    kp,kr,kcorr=register_k(topo,k)
    p,pcorr=register_pl(topo,pl,CORE)
    extra=temporal_features(d) if full_temporal else None
    vm=valid(p);feat,names=channels(topo,tfp,shift,kr,extra)
    if extra:
        fig_maps(out/'12_full_trEFM_temporal_features.png',[(n.replace('temporal_','').title()+(' (µs)' if 'timing' in n else ' (Hz)'),z,'magma',tuple(np.percentile(z,[1,99]))) for n,z in extra.items()],[-10,10,-5,5])
    models=['spatial','topography','afm','hybrid']; baselines=['mean','idw']; all_models=models+baselines; B={m:basis(feat,m) for m in models}
    alphas={'spatial':3.,'topography':4.,'afm':12.,'hybrid':10.}
    print('registration',rp,kp,kcorr,p,pcorr,'valid',vm.sum(),'core',CORE.sum(),flush=True)
    metrics=[];oof={m:np.full(pl.shape,np.nan) for m in all_models};foldparams=[];oof_std=np.full(pl.shape,np.nan)
    for fold,(train,test) in enumerate(spatial_folds(CORE),1):
        q,c=register_pl(topo,pl,train);foldparams.append({'fold':fold,'tx_um':q[0],'ty_um':q[1],'angle_deg':q[2],'training_corr':c})
        print('CV fold',fold,train.sum(),test.sum(),q,flush=True)
        for kind in models:
            A=design(B[kind],q,.6)
            m,_=fit_map(B[kind],A,pl,train,alphas[kind]);pred=observe(m,q)
            oof[kind][test]=pred[test]
            metrics.append({'fold':str(fold),'model':kind,'n_test':int(test.sum()),**score(pl[test],pred[test])})
        # Direct spatial-only baselines with no AFM, including a guarded inverse-distance interpolator.
        dist2=(PX[test][:,None]-PX[train][None,:])**2+(PY[test][:,None]-PY[train][None,:])**2
        w=1/np.maximum(dist2,.25)**1.5
        for kind,pp in [('mean',np.full(test.sum(),pl[train].mean())),('idw',w@pl[train]/w.sum(1))]:
            oof[kind][test]=pp;metrics.append({'fold':str(fold),'model':kind,'n_test':int(test.sum()),**score(pl[test],pp)})
    for kind in all_models:
        metrics.append({'fold':'all','model':kind,'n_test':int(CORE.sum()),**score(pl[CORE],oof[kind][CORE])})
    # Strongest AFM-guided model selected against blocked optical validation.
    selected=min(['topography','afm','hybrid'],key=lambda m:score(pl[CORE],oof[m][CORE])['rmse'])
    print('selected',selected,'pooled metrics',metrics[-4:],flush=True)
    # Estimate out-of-fold latent ensemble coverage. Prediction interval adds residual noise.
    # Per-fold residual scale estimated on training residual, not test; report actual coverage.
    cov=[]
    for fold,(train,test) in enumerate(spatial_folds(CORE),1):
        q=np.array([foldparams[fold-1][k] for k in ['tx_um','ty_um','angle_deg']])
        _,ep,_=ensemble(B[selected],topo,pl,train,q,alphas[selected],10,120+fold)
        pr=ep.mean(0); std=ep.std(0,ddof=1);resid=np.sqrt(np.mean((pl[train]-pr[train])**2))
        predsd=np.sqrt(std**2+resid**2)
        oof_std[test]=predsd[test]
        cov.append({'fold':fold,'coverage_90':float(np.mean(abs(pl[test]-pr[test])<=1.645*predsd[test])),'training_residual_rmse':float(resid),'n_test':int(test.sum())})
    # Refit all valid optical pixels; use training-only alignment from conservative core.
    b=B[selected];A=design(b,p,.6);map0,_=fit_map(b,A,pl,vm,alphas[selected]); repro=observe(map0,p)
    E,EP,params=ensemble(b,topo,pl,vm,p,alphas[selected],draws,701)
    mu=E.mean(0);std=E.std(0,ddof=1);lo,hi=np.quantile(E,[.05,.95],axis=0)
    pred=observe(mu,p)
    alternatives={}
    for kind in models:
        alt,_=fit_map(B[kind],design(B[kind],p,.6),pl,vm,alphas[kind])
        alternatives[kind]=alt
    full_alt=alternatives['afm']
    model_delta=np.abs(mu-full_alt)
    # Optical support mask on AFM grid: marks which HR pixels map to optical centres retained for fitting.
    rx,ry=inverse(X,Y,p)
    support=ndi.map_coordinates(vm.astype(float),[ry/.5+10.5,rx/.5+19.5],order=0,mode='constant',cval=0).astype(bool)
    regPL=interp_to_afm(pl,p)
    # Diagnostics: raw fit, center AFM/KPFM alignment, high-grid registered channels
    lim=tuple(np.percentile(pl,[2,98]))
    fig_maps(out/'01_registration.png',[('Raw optical PL (counts)',raw,'viridis',None),('Provided optical crop',pl,'viridis',lim),('Recreated crop from raw',rfit,'viridis',lim),('trEFM topography (nm)',flatten(topo)*1e9,'terrain',None),('Aligned KPFM topography (nm)',flatten(kr[0])*1e9,'terrain',None),('Registered PL on AFM grid',regPL,'viridis',lim)])
    fig_maps(out/'02_registered_AFM_channels.png',[('Flattened height (nm)',flatten(topo)*1e9,'terrain',None),('trEFM time-to-peak (µs)',tfp,'magma',tuple(np.percentile(tfp,[1,99]))),('trEFM frequency shift (Hz)',shift,'coolwarm',tuple(np.percentile(shift,[1,99]))),('KPFM height (nm)',flatten(kr[0])*1e9,'terrain',None),('KPFM phase (instrument units)',kr[2],'twilight',tuple(np.percentile(kr[2],[1,99]))),('Kelvin potential (V)',kr[3],'coolwarm',tuple(np.percentile(kr[3],[1,99])))],[-10,10,-5,5])
    hi_lim=tuple(np.percentile(np.concatenate([mu.ravel(),pl.ravel()]),[2,98]))
    fig_maps(out/'03_PL_reconstruction.png',[('Registered optical interpolation',regPL,'viridis',hi_lim),('AFM-guided PL prediction (counts)',mu,'viridis',hi_lim),('Ensemble SD (counts)',std,'magma',None),('Optical prediction (reblurred)',pred,'viridis',lim),('Measured optical ROI',pl,'viridis',lim),('Optical residual (measured − predicted)',np.where(vm,pl-pred,np.nan),'coolwarm',(-220,220))])
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for kind in all_models:
        a=score(pl[CORE],oof[kind][CORE]);ax[0].scatter(pl[CORE],oof[kind][CORE],s=9,alpha=.4,label=f"{kind}: RMSE {a['rmse']:.1f}")
    ax[0].plot([1400,2000],[1400,2000],'k--');ax[0].set(xlabel='Measured PL (counts)',ylabel='Held-out optical prediction (counts)',title='Buffered spatial CV');ax[0].legend(fontsize=8)
    e=np.where(CORE,pl-oof[selected],np.nan);im=ax[1].imshow(e,origin='lower',cmap='coolwarm',vmin=-220,vmax=220);fig.colorbar(im,ax=ax[1],label='counts');ax[1].set(title=f'OOF error: {selected}')
    fig.savefig(out/'04_spatial_validation.png',dpi=170);plt.close(fig)
    fig_maps(out/'09_multimodal_and_uncertainty.png',[('Best blocked-CV AFM model',mu,'viridis',hi_lim),('Full multimodal AFM model',full_alt,'viridis',hi_lim),('Absolute model disagreement (counts)',model_delta,'magma',None),('Bootstrap / PSF / registration SD (counts)',std,'magma',None),('Optical support within overlap',support,'gray',(0,1)),('Registered optical interpolation',regPL,'viridis',hi_lim)],[-10,10,-5,5])
    # Lifetime analysis on six independently measured optical decays.
    coords=np.genfromtxt(d/'PL_brightness_label_coords.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    cols=coords['PL_x_col'].astype(float);rows=coords['PL_y_row'].astype(float)
    taus=[];trace_rows=[];fig,axs=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for i,ax in enumerate(axs.ravel()):
        typ=coords['type'][i];j=i+1 if i<3 else i-2
        file=d/f'{typ}{j}_640nm_histogram_data.txt'
        res,t,y,pr=fit_trace(file,900+i);res={'label':str(coords['label'][i]),'row':float(rows[i]),'col':float(cols[i]),**res};trace_rows.append(res);taus.append(res['mean_lifetime_ns_helper_axis'])
        ax.plot(t,y,'.',ms=2,alpha=.45,label='measured');ax.plot(t,pr,lw=1.5,label='fit');ax.set(yscale='log',xlabel='Time (ns, helper axis)',ylabel='Counts',title=f"{coords['label'][i]} {typ}: mean {taus[-1]:.1f} ns");ax.legend(fontsize=8)
    fig.savefig(out/'05_lifetime_decay_fits.png',dpi=170);plt.close(fig)
    tau=np.array(taus);sd=np.array([r['fit_sd_ns'] for r in trace_rows])
    # Candidate lifetime predictors kept deliberately low dimensional.
    LB={'constant':np.zeros((1,*N)), 'timing':feat[[4]],'timing_morphology':feat[[4,0]],'timing_shift_morphology':feat[[4,6,0]]}
    if extra:
        LB['raw_transient_dip']=feat[[names.index('temporal_dip')]]
        LB['raw_transient_early_late']=feat[[names.index('temporal_early'),names.index('temporal_late')]]
    lv=[];lpred={}
    for kind,lb in LB.items():
        LA=lifetime_design(lb,mu,p,cols,rows,.6)
        # Intensity map uses PL intensity observations only, never lifetime labels.
        lpr=[]
        for i in range(6):
            test=np.arange(6)==i;mask=~test
            lm,_=lifetime_fit(lb,LA,tau,mask,3.)
            lpr.append(lifetime_design(lm[None],mu,p,cols[i:i+1],rows[i:i+1],.6)[0,0])
        lpr=np.array(lpr);lpred[kind]=lpr
        lv.append({'model':kind,'n':6,**score(tau,lpr)})
    lkind=min([s for s in LB if s!='constant'],key=lambda m:score(tau,lpred[m])['rmse'])
    lb=LB[lkind];LA=lifetime_design(lb,mu,p,cols,rows,.6)
    lm,_=lifetime_fit(lb,LA,tau,np.ones(6,dtype=bool),3.)
    rng=np.random.default_rng(991);life=[]
    # Coordinate discrepancy sensitivity: Zenodo text vs more precise GitHub helper positions.
    altrows=np.array([11,11,14,14,4,8]);altcols=np.array([12,24,32,14,17,31])
    for i in range(draws):
        ix=rng.choice(6,6,replace=True); q=p+rng.normal(0,[.16,.16,.7]);fwhm=rng.uniform(.4,.9)
        rr=(rows if i%3 else altrows)+rng.normal(0,.3,6);cc=(cols if i%3 else altcols)+rng.normal(0,.3,6)
        lA=lifetime_design(lb,E[i%len(E)],q,cc,rr,fwhm,weighted=bool(i%2))
        lmap,_=lifetime_fit(lb,lA[ix],(tau+rng.normal(0,sd))[ix],np.ones(6,dtype=bool),rng.uniform(2,5));life.append(lmap)
    life=np.array(life);lmean=life.mean(0);lsd=life.std(0,ddof=1);ll,lh=np.quantile(life,[.05,.95],axis=0)
    lrmse=score(tau,lpred[lkind])['rmse']
    # The constant mean is the scientifically preferred fallback when AFM does not improve LOO.
    constant_lifetime=np.full(N,tau.mean())
    # Place six decay sites in registered AFM coordinates; these are sparse calibration targets.
    lx,ly=transform((cols-19.5)*.5,(rows-10.5)*.5,p)
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    im=ax.imshow(lmean,origin='lower',extent=[-10,10,-5,5],cmap='plasma');fig.colorbar(im,ax=ax,label='Predicted effective lifetime (ns, helper axis)')
    ax.scatter(lx,ly,facecolors='none',s=90,edgecolors='white',linewidths=1.8)
    for i in range(6): ax.text(lx[i]+.22,ly[i]+.18,f"{coords['label'][i]}: {tau[i]:.1f}",color='white',fontsize=9,bbox={'facecolor':'black','alpha':.55,'pad':2,'edgecolor':'none'})
    ax.set(xlabel='x (µm)',ylabel='y (µm)',title='Exploratory lifetime map and six optical reference sites')
    fig.savefig(out/'10_lifetime_sites.png',dpi=170);plt.close(fig)
    fig_maps(out/'06_PL_lifetime_prediction.png',[('Predicted effective lifetime (ns, helper axis)',lmean,'plasma',None),('Lifetime ensemble SD (ns)',lsd,'magma',None),('Conservative uncertainty (SD + LOO error)',np.sqrt(lsd**2+lrmse**2),'magma',None)],[-10,10,-5,5])
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
    for kind in LB:
        ax.scatter(tau,lpred[kind],label=kind)
    lim2=[min(tau.min(),min(v.min() for v in lpred.values()))-5,max(tau.max(),max(v.max() for v in lpred.values()))+5]
    ax.plot(lim2,lim2,'k--');ax.set(xlabel='Measured fitted mean lifetime (ns)',ylabel='LOO predicted lifetime (ns)',title='Six optical trace sites • leave-one-out');ax.legend(fontsize=8)
    fig.savefig(out/'07_lifetime_LOO.png',dpi=170);plt.close(fig)
    for i,r in enumerate(trace_rows):r['loo_prediction_ns']=float(lpred[lkind][i]);r['loo_constant_ns']=float(lpred['constant'][i])
    writecsv(out/'intensity_cv.csv',metrics);writecsv(out/'registration_cv.csv',foldparams);writecsv(out/'intensity_interval_coverage.csv',cov);writecsv(out/'lifetime_fits.csv',trace_rows);writecsv(out/'lifetime_cv.csv',lv)
    # Numeric maps retain units, grid and masks. Display coordinate minus/plus centered.
    np.savez_compressed(out/'registered_and_predicted_maps.npz',x_um=X,y_um=Y,pl_roi_counts=pl,pl_raw_counts=raw,pl_registered_counts=regPL,topography_m=topo,height_flat_nm=flatten(topo)*1e9,tfp_us=tfp,shift_hz=shift,kpfm_height_m=kr[0],kpfm_amplitude=kr[1],kpfm_phase=kr[2],kpfm_potential_V=kr[3],pl_intensity_counts=mu,pl_nominal_counts=map0,pl_std_counts=std,pl_p05_counts=lo,pl_p95_counts=hi,pl_reblurred_counts=pred,pl_optical_valid_mask=vm,pl_cv_core=CORE,pl_oof_counts=oof[selected],pl_oof_predictive_sd_counts=oof_std,pl_multimodal_counts=full_alt,pl_model_disagreement_counts=model_delta,pl_spatial_counts=alternatives['spatial'],pl_topography_counts=alternatives['topography'],pl_hybrid_counts=alternatives['hybrid'],afm_optical_support_mask=support,pl_lifetime_constant_ns_helper_axis=constant_lifetime,pl_lifetime_ns_helper_axis=lmean,pl_lifetime_std_ns=lsd,pl_lifetime_p05_ns=ll,pl_lifetime_p95_ns=lh,pl_lifetime_conservative_sd_ns=np.sqrt(lsd**2+lrmse**2),lifetime_label_row=rows,lifetime_label_col=cols,lifetime_measured_ns=tau,registration_pl_to_afm=p,registration_afm_to_kpfm=kp,ensemble_registration_psf=params)
    for name,im in [('PL_intensity_counts',mu),('PL_intensity_std_counts',std),('PL_multimodal_counts',full_alt),('PL_model_disagreement_counts',model_delta),('PL_lifetime_ns_helper_axis',lmean),('PL_lifetime_conservative_sd_ns',np.sqrt(lsd**2+lrmse**2)),('registered_PL_counts',regPL)]:
        np.savetxt(out/(name+'.csv'),im,delimiter=',',fmt='%.6g')
    summary={'source':'Zenodo 24968106','grid_shape_yx':list(N),'pixel_pitch_nm':DX*1000,'optical_crop_shape':list(pl.shape),'optical_pixel_pitch_um':.5,'nominal_psf_fwhm_um':.6,'psf_range_um':[.4,.9],'raw_recreation_transform_col_row_deg':rp.tolist(),'raw_recreation_rmse_counts':float(np.sqrt(np.mean((rfit-pl)**2))),'raw_recreation_corr':corr(rfit,pl),'kpfm_transform_afm_to_kpfm_tx_ty_deg':kp.tolist(),'kpfm_height_corr':kcorr,'pl_transform_roi_to_afm_tx_ty_deg':p.tolist(),'pl_registration_corr':pcorr,'unregistered_height_corr_core':corr(observe(flatten(topo),[0,0,0])[CORE],pl[CORE]),'valid_optical_pixels':int(vm.sum()),'cv_core_pixels':int(CORE.sum()),'intensity_model':selected,'intensity_cv':{m:score(pl[CORE],oof[m][CORE]) for m in all_models},'intensity_in_sample_reblurred':score(pl[vm],pred[vm]),'intensity_latent_std_median_counts':float(np.median(std)),'intensity_cv_90_interval_coverage':float(np.average([r['coverage_90'] for r in cov],weights=[r['n_test'] for r in cov])),'lifetime_model':lkind,'lifetime_constant_mean_ns':float(tau.mean()),'lifetime_recommended_model':min(LB,key=lambda m:score(tau,lpred[m])['rmse']),'lifetime_LOO':{m:score(tau,lpred[m]) for m in LB},'lifetime_range_measured_ns_helper_axis':[float(tau.min()),float(tau.max())],'lifetime_map_std_median_ns':float(np.median(lsd)),'full_temporal_features_used':len(names)>12,'temporal_features_metadata':json.loads((d/'temporal_features.json').read_text()) if extra and (d/'temporal_features.json').exists() else None,'registered_channel_names':names,'notes':['No experimental nanoscale PL ground truth; held-out metrics evaluate diffraction-limited consistency only.','PSF assumed; not directly calibrated.','Six lifetime labels only; map exploratory; helper time-axis must be verified with instrument calibration.','Ensemble spread is model sensitivity, not a calibrated high-resolution credible interval.']}
    # Synthetic test with known high-resolution truth: same forward optical measurement and held-out metrics.
    syntruth=1700+85*feat[0]-38*feat[4]+22*feat[6]+25*feat[0]*feat[4]+25*np.sin(X/2)*np.cos(Y/2)
    rng=np.random.default_rng(4);synpl=observe(syntruth,p,.6)+rng.normal(0,22,pl.shape)
    synA=design(B['hybrid'],p,.6);synmap,_=fit_map(B['hybrid'],synA,synpl,vm,10.)
    synbase=interp_to_afm(synpl,p);mask=np.isfinite(synbase)&(abs(X)<8)&(abs(Y)<3.5)
    summary['synthetic_benchmark']={'afm_guided_hr':score(syntruth[mask],synmap[mask]),'bilinear_hr':score(syntruth[mask],synbase[mask]),'truth_construction':'feature-driven favorable simulation, not independent experimental evidence'}
    # Negative-control stress test: add a nanoscale component independent of measured AFM.
    # No optical method can uniquely recover such a component once blurred.
    nuisance=ndi.gaussian_filter(rng.normal(size=N),.65);nuisance=55*nuisance/nuisance.std()
    stress=syntruth+nuisance
    stresslr=observe(stress,p,.6)+rng.normal(0,22,pl.shape)
    stressm,_=fit_map(B['hybrid'],synA,stresslr,vm,10.)
    stressbase=interp_to_afm(stresslr,p)
    summary['synthetic_unobserved_detail_stress']={'afm_guided_hr':score(stress[mask],stressm[mask]),'bilinear_hr':score(stress[mask],stressbase[mask]),'independent_nanoscale_component_sd_counts':55.}
    fig_maps(out/'11_synthetic_unobserved_detail.png',[('Truth with AFM-independent detail',stress,'viridis',None),('Predicted from blurred PL and AFM',stressm,'viridis',None),('Unrecovered detail (prediction − truth)',stressm-stress,'coolwarm',(-140,140))],[-10,10,-5,5])
    fig_maps(out/'08_synthetic_benchmark.png',[('Known simulated nanoscale truth',syntruth,'viridis',None),('Bilinear optical interpolation',synbase,'viridis',None),('Recovered AFM-guided synthetic map',synmap,'viridis',None),('Guided error',synmap-syntruth,'coolwarm',(-120,120))],[-10,10,-5,5],cols=2)
    with open(out/'summary.json','w') as f:json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=pathlib.Path,default=pathlib.Path('data'));ap.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results'));ap.add_argument('--draws',type=int,default=36);ap.add_argument('--full-temporal',action='store_true');a=ap.parse_args();main(a.data,a.out,a.draws,a.full_temporal)
