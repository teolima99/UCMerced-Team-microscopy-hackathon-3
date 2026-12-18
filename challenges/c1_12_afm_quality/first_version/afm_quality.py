import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.registration import phase_cross_correlation
from skimage.metrics import structural_similarity

def quality(trace, retrace, reference_width=None, current_width=None, double_tip_probability=0):
    a,b=map(lambda x:np.asarray(x,dtype=float),(trace,retrace))
    if a.shape!=b.shape or a.ndim!=2 or min(a.shape)<16 or not np.isfinite([a,b]).all(): raise ValueError('Supply finite, matching 2D images of at least 16 pixels per side')
    y,x=np.indices(a.shape); X=np.stack([x.ravel(),y.ravel(),np.ones(a.size)],axis=1)
    def level(z): return z-(X@np.linalg.lstsq(X,z.ravel(),rcond=None)[0]).reshape(z.shape)
    a,b=level(a),level(b)
    delta=phase_cross_correlation(a,b,upsample_factor=10)[0]
    b=shift(b,delta,order=1,mode='constant',cval=np.nan)
    valid=np.isfinite(b); rows,cols=np.where(valid); sl=np.s_[rows.min():rows.max()+1,cols.min():cols.max()+1]; a,b=a[sl],b[sl]
    s=(a+b)/2; n=(a-b)/2; eps=1e-20
    if min(s.shape)<7 or np.var(s)<eps: raise ValueError('Insufficient overlapping surface signal')
    snr=10*np.log10((np.var(s)+eps)/(np.var(n)+eps))
    ac=np.fft.ifft2(abs(np.fft.fft2(s-s.mean()))**2).real; ac/=max(ac[0,0],eps)
    fa=np.fft.fft2(a); fb=np.fft.fft2(b); cross=np.real(fa*fb.conj()); freq=np.hypot(*np.meshgrid(np.fft.fftfreq(s.shape[1]),np.fft.fftfreq(s.shape[0]))); mask=(freq>.05)&(freq<.45)
    q={'reproducibility':max(0,structural_similarity(a,b,data_range=max(np.ptp([a,b]),eps))), 'snr':1/(1+np.exp(np.clip(-(snr-10)/5,-700,700))), 'coherence':np.clip(np.mean([ac[0,1],ac[1,0]]),0,1), 'line_integrity':np.exp(-5*np.sqrt(np.mean(np.median(np.diff(s,axis=0),axis=1)**2))/(s.std()+eps)), 'frequency_fidelity':np.clip(2*cross[mask].sum()/(np.sum(abs(fa[mask])**2+abs(fb[mask])**2)+eps),0,1)}
    w=dict(zip(q,[.25,.20,.15,.15,.10]))
    if reference_width is not None and current_width is not None:
        q['tip_integrity']=np.exp(-abs(np.log(current_width/reference_width))-2*double_tip_probability); w['tip_integrity']=.15
    return {'score':float(100*sum(w[k]*q[k] for k in q)/sum(w.values())), 'metrics':{k:float(v) for k,v in q.items()},'metric_coverage':sum(w.values()),'snr_db':float(snr)}

if __name__=='__main__':
    rng=np.random.default_rng(42); s=gaussian_filter(rng.normal(size=(128,128)),2); s/=s.std()
    for noise in [.05,.3,1,3]:
        print(noise,quality(s+rng.normal(0,noise,s.shape),s+rng.normal(0,noise,s.shape))['score'])
