"""Exploratory Nanosurf NHF AFM quality scoring.

Reads native HDF5 trace/retrace topography, computes a transparent baseline quality
score, and exports diagnostic figures. Scores are provisional and are not a
validated rating of the tip condition or true physical fidelity.
"""
import argparse, csv, glob, json, os
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from afm_quality import quality


def extract_nhf(path):
    with h5py.File(path) as f:
        group=next(g for g in f.values() if isinstance(g,h5py.Group) and g.attrs.get('group_type')=='image_line_based')
        meta={k: (v.tolist() if hasattr(v,'tolist') else v) for k,v in group.attrs.items() if k in ('rect_axis_range','scan_line_rate','measurement_mode','measurement_name','spm_probe_model_name','spm_probe_uuid','scan_direction')}
        scans={}
        channels={}
        for sub in group.values():
            if not isinstance(sub,h5py.Group) or 'segment_id' not in sub.attrs: continue
            segment=str(sub.attrs['segment_id'])
            shape=tuple(int(v) for v in sub.attrs['rect_axis_size'][::-1])
            channels[segment]=[str(ds.attrs['signal_name']) for ds in sub.values() if isinstance(ds,h5py.Dataset) and ds.size==np.prod(shape) and 'signal_name' in ds.attrs]
            for ds in sub.values():
                if isinstance(ds,h5py.Dataset) and ds.attrs.get('signal_id')=='Topography' and ds.size==np.prod(shape):
                    scans[segment]=np.array(ds[:],dtype=float).reshape(shape)
        if 'scan_forward' not in scans or 'scan_backward' not in scans: raise ValueError('Missing trace/retrace topography')
        return scans['scan_forward'], scans['scan_backward'], meta, channels

def plane_level(a):
    y,x=np.indices(a.shape)
    X=np.stack([x.ravel(),y.ravel(),np.ones(a.size)],axis=1)
    return a-(X@np.linalg.lstsq(X,a.ravel(),rcond=None)[0]).reshape(a.shape)

def robust_display(a):
    q=np.percentile(a,[2,98]); return q

def analyze_one(path):
    a,b,meta,channels=extract_nhf(path)
    r=quality(a,b)
    a,b=plane_level(a),plane_level(b)
    corr=np.corrcoef(a.ravel(),b.ravel())[0,1]
    nm=1e9
    difference=a-b
    row_bias=np.median(np.diff((a+b)*.5,axis=0),axis=1)
    row_discontinuity=np.sqrt(np.mean(row_bias**2))*nm
    rms_signal=np.std((a+b)*.5)*nm
    rms_noise=np.std(difference*.5)*nm
    output={'file':Path(path).name.removesuffix('.bin'), 'subject':Path(path).name.split('_')[0], 'condition':Path(path).name.split('_')[1], 'quality_score_provisional':round(r['score'],3), 'snr_db':round(r['snr_db'],3), 'trace_retrace_levelled_corr':round(float(corr),6),'signal_rms_nm':round(float(rms_signal),4),'noise_rms_nm':round(float(rms_noise),4),'rms_interline_change_nm':round(float(row_discontinuity),4),'scan_size_x_um':meta['rect_axis_range'][0]*1e6, 'scan_size_y_um':meta['rect_axis_range'][1]*1e6,'scan_rate_hz':meta.get('scan_line_rate'),'probe_model':meta.get('spm_probe_model_name'),'measurement_mode':meta.get('measurement_mode'),'metric_coverage':r['metric_coverage'],**{'q_'+k:round(v,4) for k,v in r['metrics'].items()}}
    return output, a*nm,b*nm, channels, meta

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',nargs='?',default='data',help='folder with the Nanosurf files');p.add_argument('--out',default='nanosurf_results');args=p.parse_args()
    os.makedirs(args.out,exist_ok=True)
    paths=sorted(glob.glob(os.path.join(args.directory,'*.nhf*')))
    rows=[]; images={}; channel_summary={}; meta_all={};errors={}
    for path in paths:
        try:
            r,a,b,channels,meta=analyze_one(path)
            rows.append(r); images[r['file']]=(a,b);channel_summary[r['file']]=channels; meta_all[r['file']]=meta
            print(r['file'],r['quality_score_provisional'],'SNR',r['snr_db'],flush=True)
        except Exception as ex:errors[path]=repr(ex);print('ERROR',path,ex,flush=True)
    if not rows: raise RuntimeError('No valid image pairs')
    rows.sort(key=lambda r:r['quality_score_provisional'],reverse=True)
    with open(os.path.join(args.out,'image_scores.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with open(os.path.join(args.out,'dataset_metadata.json'),'w') as f:json.dump({'channels':channel_summary,'metadata':meta_all,'errors':errors,'scoring_warning':'Provisional image metrics, not externally calibrated; tip integrity unmeasured'},f,indent=2)
    best=rows[:3];worst=rows[-3:]; display=[*best,*worst]
    fig,axs=plt.subplots(3,4,figsize=(17,12),layout='constrained')
    for i,r in enumerate(display):
        a,b=images[r['file']]
        ax=axs[i//2,(i%2)*2]; ax2=axs[i//2,(i%2)*2+1]
        low,high=np.percentile((a+b)*.5,[2,98])
        ax.imshow(a,cmap='gray',vmin=low,vmax=high,interpolation='nearest'); ax2.imshow(b,cmap='gray',vmin=low,vmax=high,interpolation='nearest')
        ax.set_title(f"{r['file']} | trace | score {r['quality_score_provisional']:.1f}",fontsize=10)
        ax2.set_title(f"{r['file']} | retrace",fontsize=10)
        for ax_ in (ax,ax2):ax_.set_axis_off()
    fig.suptitle('Nanosurf experimental AFM images: highest / lowest provisional scores',fontsize=16)
    fig.savefig(os.path.join(args.out,'experimental_examples.png'),dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained')
    names=[r['file'] for r in rows[::-1]]; scores=[r['quality_score_provisional'] for r in rows[::-1]]
    ax.bar(range(len(rows)),scores)
    ax.set_xticks(range(len(rows)),names,rotation=90,fontsize=7)
    ax.set_ylabel('Provisional quality score / 100');ax.set_ylim(0,100)
    ax.grid(axis='y',alpha=.2)
    fig.savefig(os.path.join(args.out,'quality_ranking.png'),dpi=165);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for subject in sorted(set(r['subject'] for r in rows)):
        rr=[r for r in rows if r['subject']==subject]
        axs[0].scatter([r['snr_db'] for r in rr],[r['quality_score_provisional'] for r in rr],label=subject,alpha=.8)
        axs[1].scatter([r['noise_rms_nm'] for r in rr],[r['quality_score_provisional'] for r in rr],label=subject,alpha=.8)
        axs[2].scatter([r['q_line_integrity'] for r in rr],[r['quality_score_provisional'] for r in rr],label=subject,alpha=.8)
    axs[0].set_xlabel('Trace/retrace estimated SNR (dB)');axs[1].set_xlabel('Difference-derived noise RMS (nm)');axs[2].set_xlabel('Line integrity metric')
    for a in axs:a.set_ylabel('Provisional score');a.grid(alpha=.2)
    axs[0].legend()
    fig.savefig(os.path.join(args.out,'feature_comparison.png'),dpi=140);plt.close(fig)
    scores=np.array(scores)
    print('\nSUMMARY',json.dumps({'count':len(rows),'min':float(scores.min()),'median':float(np.median(scores)),'max':float(scores.max()),'errors':errors,'best':[(r['file'],r['quality_score_provisional']) for r in best],'worst':[(r['file'],r['quality_score_provisional']) for r in worst]},indent=2))
if __name__=='__main__':main()
