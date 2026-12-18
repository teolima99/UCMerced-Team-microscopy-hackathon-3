"""Temperature calibration on disjoint synthetic-corruption patches; optional maps.

These uncertainties relate to the model's synthetic corruption classifier, not
probabilities of true experimental noise or uncertainty in physical AFM features.
"""
from pathlib import Path
import json,glob
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.special import softmax
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_artifact_cnn import CNN,Corruptions,open_nhf,LABELS

torch.set_num_threads(4)
import argparse
_ap=argparse.ArgumentParser();_ap.add_argument('directory',nargs='?',default='data',help='folder with the Nanosurf files');_ap.add_argument('--out',default='nanosurf_results',help='folder of the results of train_artifact_cnn.py');_args=_ap.parse_args()
DATA=Path(_args.directory)
DIR=Path(_args.out)
checkpoint=torch.load(DIR/'synthetic_artifact_cnn.pt',map_location='cpu',weights_only=True)
model=CNN();model.load_state_dict(checkpoint['state_dict']);model.eval()
files=sorted(glob.glob(str(DATA/'Diana_*.nhf.bin')))
# A and B for calibration, C for evaluation. Group-level split avoids sharing raw image patches.
cal=[f for f in files if Path(f).name.split('_')[1] in ('A','B')]
eval=[f for f in files if Path(f).name.split('_')[1]=='C']

def logits_for(files):
    ds=Corruptions(files,repeats=12,training=False)
    out=[];truth=[]
    with torch.no_grad():
        for xx,yy in DataLoader(ds,batch_size=128,shuffle=False):
            out.append(model(xx).numpy());truth.extend(yy.numpy().tolist())
    return np.vstack(out),np.array(truth)
cal_logits,cal_y=logits_for(cal)
eval_logits,eval_y=logits_for(eval)
def nll(T):
    p=softmax(cal_logits/T,axis=1)
    return -np.log(np.maximum(p[np.arange(len(cal_y)),cal_y],1e-12)).mean()
sol=minimize_scalar(nll,bounds=(.2,10),method='bounded')
T=float(sol.x)
def ece(logits,y,T,bins=10):
    p=softmax(logits/T,axis=1);pred=np.argmax(p,axis=1);conf=np.max(p,axis=1);correct=pred==y
    score=0;items=[]
    for l,h in zip(np.linspace(0,1,bins+1)[:-1],np.linspace(0,1,bins+1)[1:]):
        inbin=(conf>=l)&((conf<h) if h<1 else (conf<=h));n=int(inbin.sum())
        if n:
            acc=float(correct[inbin].mean());avg=float(conf[inbin].mean());score+=(n/len(y))*abs(avg-acc)
            items.append({'count':n,'mean_confidence':avg,'accuracy':acc})
    return float(score),items,float(correct.mean())
raw,binsraw,acc=ece(eval_logits,eval_y,1)
calibrated,binscal,acc2=ece(eval_logits,eval_y,T)
obj={'model_task':'classification of synthetic modifications on measured AFM image patches','calibration_groups':'Diana A+B','evaluation_group':'Diana C','calibration_files':list(map(lambda p:Path(p).name,cal)),'evaluation_files':list(map(lambda p:Path(p).name,eval)),'temperature':T,'test_accuracy':acc,'ece_uncalibrated':raw,'ece_temperature_scaled':calibrated,'note':'Expected calibration error applies to synthetic-corruption classification, not to experimental AFM image quality or physical-fidelity uncertainty.'}
(DIR/'uncertainty_calibration.json').write_text(json.dumps(obj,indent=2))
print(json.dumps(obj,indent=2),flush=True)
fig,ax=plt.subplots(figsize=(5.5,5.5));ax.plot([0,1],[0,1],'k--',label='Ideal');
for items,label in [(binsraw,'Before scaling'),(binscal,'After scaling')]:
    ax.plot([x['mean_confidence'] for x in items],[x['accuracy'] for x in items],'.-',label=label)
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean classification confidence',ylabel='Observed synthetic-class accuracy',title='Reliability on held-out Diana C images');ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(DIR/'calibration_reliability.png',dpi=170);plt.close(fig)

def map_image(path):
    a=open_nhf(path)[0]
    side=64; stride=24
    heat=np.zeros((5,*a.shape));count=np.zeros(a.shape)
    with torch.no_grad():
        patches=[];positions=[]
        for y in range(0,a.shape[0]-side+1,stride):
            for x in range(0,a.shape[1]-side+1,stride):
                crop=a[y:y+side,x:x+side].copy();crop-=np.median(crop)
                crop=np.clip(crop/max(np.std(crop),.02),-7,7)
                patches.append(crop[None]);positions.append((y,x))
        pp=[]
        for j in range(0,len(patches),128):
            xx=torch.tensor(np.array(patches[j:j+128],dtype=np.float32))
            pp.extend(softmax(model(xx).numpy()/T,axis=1))
        for prob,(y,x) in zip(pp,positions):
            heat[:,y:y+side,x:x+side]+=prob[:,None,None];count[y:y+side,x:x+side]+=1
    count=np.maximum(count,1);heat/=count
    entropy=-(heat*np.log(np.maximum(heat,1e-12))).sum(axis=0)/np.log(len(LABELS))
    # The variable is named synthetic-artifact likelihood rather than physical artifact probability.
    synthetic_artifact=1-heat[0]
    return a,synthetic_artifact,entropy

cases=['Bob_A_1.nhf.bin','Clara_C_8.nhf.bin']
fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
for i,name in enumerate(cases):
    img,artifact,ent=map_image(str(DATA/name))
    for ax,arr,title,cmap,vmin,vmax in [
        (axs[i,0],img,'Plane-corrected measured topography (nm)','gray',*np.percentile(img,[2,98])),
        (axs[i,1],artifact,'Synthetic-artifact classifier response','viridis',0,1),
        (axs[i,2],ent,'Normalized predictive entropy','magma',0,1)]:
        im=ax.imshow(arr,cmap=cmap,vmin=vmin,vmax=vmax);ax.set_title(name+'\n'+title,fontsize=10);ax.axis('off');fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
fig.suptitle('Exploratory neural diagnostics: NOT calibrated to real tip or physical artifacts',fontsize=14)
fig.savefig(DIR/'exploratory_uncertainty_maps.png',dpi=140);plt.close(fig)
