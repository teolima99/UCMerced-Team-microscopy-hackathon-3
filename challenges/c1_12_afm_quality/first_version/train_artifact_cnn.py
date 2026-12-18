"""Small demonstrator CNN trained to classify synthetic AFM corruptions.

The source patches are real Nanosurf AFM scans. Corruption labels are synthetic;
results are NOT validation against human AFM quality labels or physical tip truth.
Hold out all Diana files to avoid same-scan leakage.
"""
from pathlib import Path
import json, glob, random, argparse, time
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter, shift as ndshift
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import confusion_matrix,classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS=['unmodified','added_random_noise','added_line_offsets','synthetic_blur','synthetic_double_tip']
SEED=2026
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
torch.set_num_threads(4)

def plane(x):
    yy,xx=np.indices(x.shape)
    cols=np.stack([xx.ravel(),yy.ravel(),np.ones(x.size)],axis=1)
    return x-(cols@np.linalg.lstsq(cols,x.ravel(),rcond=None)[0]).reshape(x.shape)

def open_nhf(path):
    with h5py.File(path) as f:
        g=f['group_0000']
        a=[]
        for k in ('subgroup_0000','subgroup_0001'):
            sg=g[k];ds=next(x for x in sg.values() if isinstance(x,h5py.Dataset) and x.attrs.get('signal_id')=='Topography')
            img=ds[:].reshape(500,500)*1e9
            a.append(plane(img).astype(np.float32))
        return a

class Corruptions(Dataset):
    def __init__(self,files,repeats=12,size=64,training=True):
        self.scans=[scan for p in files for scan in open_nhf(p)]
        self.repeats=repeats;self.size=size;self.training=training
    def __len__(self): return len(self.scans)*self.repeats*len(LABELS)
    def __getitem__(self,index):
        label=index%len(LABELS);z=index//len(LABELS);base=self.scans[z//self.repeats]
        rng=np.random.default_rng((random.randrange(2**31) if self.training else SEED+index))
        side=self.size
        y=int(rng.integers(0,base.shape[0]-side)); x=int(rng.integers(0,base.shape[1]-side));crop=base[y:y+side,x:x+side].copy()
        # Patch-scale normalization standardizes differences in absolute roughness.
        crop-=np.median(crop); scale=max(np.std(crop),0.02);crop=np.clip(crop/scale,-7,7)
        strength=float(rng.uniform(.35,.85))
        if label==1: crop+=rng.normal(0,strength,crop.shape)
        if label==2:
            offsets=rng.normal(0,strength,(side,1))
            offsets=gaussian_filter(offsets,(1.1,0))
            crop+=offsets
        if label==3:crop=gaussian_filter(crop,float(rng.uniform(1.0,2.6)))
        if label==4:
            dy=int(rng.choice([-1,1])*rng.integers(3,9));dx=int(rng.choice([-1,1])*rng.integers(3,9))
            displaced=np.roll(np.roll(crop,dy,axis=0),dx,axis=1)
            crop=.65*crop+.35*displaced
        return torch.from_numpy(np.clip(crop,-7,7)[None].astype(np.float32)),label

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(c,d):return nn.Sequential(nn.Conv2d(c,d,3,padding=1),nn.BatchNorm2d(d),nn.ReLU(),nn.MaxPool2d(2))
        self.layers=nn.Sequential(block(1,12),block(12,24),block(24,48),block(48,64),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,5))
    def forward(self,x):return self.layers(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',default='data',help='folder with the Nanosurf files');ap.add_argument('--out',default='nanosurf_results');ap.add_argument('--epochs',type=int,default=7);args=ap.parse_args()
    files=sorted(glob.glob(args.directory+'/*.nhf.bin'))
    train=[p for p in files if Path(p).name.split('_')[0]!='Diana'];test=[p for p in files if Path(p).name.split('_')[0]=='Diana']
    train_data=Corruptions(train,repeats=10,training=True);test_data=Corruptions(test,repeats=12,training=False)
    loader=DataLoader(train_data,batch_size=128,shuffle=True,num_workers=0)
    test_loader=DataLoader(test_data,batch_size=128,shuffle=False,num_workers=0)
    net=CNN();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=1e-4);loss=nn.CrossEntropyLoss()
    history=[]
    for epoch in range(args.epochs):
        net.train();sumloss=0
        for xx,yy in loader:
            opt.zero_grad();pred=net(xx);l=loss(pred,yy);l.backward();opt.step();sumloss+=float(l.item())*len(yy)
        net.eval();actual=[];predicted=[]
        with torch.no_grad():
            for xx,yy in test_loader:
                predicted.extend(net(xx).argmax(1).numpy().tolist());actual.extend(yy.numpy().tolist())
        acc=float(np.mean(np.array(actual)==np.array(predicted)))
        history.append({'epoch':epoch+1,'train_cross_entropy':sumloss/len(train_data),'heldout_accuracy':acc})
        print('EPOCH',epoch+1,'loss',round(history[-1]['train_cross_entropy'],3),'heldout accuracy',round(acc,3),flush=True)
    cm=confusion_matrix(actual,predicted,labels=list(range(5)))
    report=classification_report(actual,predicted,labels=list(range(5)),target_names=LABELS,output_dict=True,zero_division=0)
    dest=Path(args.out);dest.mkdir(exist_ok=True)
    torch.save({'state_dict':net.state_dict(),'labels':LABELS,'model':'CNN','heldout_subject':'Diana','seed':SEED,'epochs':args.epochs,'training_protocol':'synthetic corruptions of experimental AFM patches; not experimental annotation','normalization':'per clean patch standard deviation'},dest/'synthetic_artifact_cnn.pt')
    (dest/'cnn_evaluation.json').write_text(json.dumps({'protocol':'Held-out Diana subject; synthetic perturbations only','train_source_files':len(train),'test_source_files':len(test),'history':history,'classification_report':report,'confusion_matrix':cm.tolist(),'labels':LABELS},indent=2))
    fig,ax=plt.subplots(figsize=(7,6));ax.imshow(cm,cmap='Blues');ax.set(xticks=np.arange(5),yticks=np.arange(5),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted synthetic corruption',ylabel='Injected synthetic corruption',title='Held-out subject: Diana')
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    for i in range(5):
        for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='black',fontsize=10)
    fig.tight_layout();fig.savefig(dest/'synthetic_cnn_confusion_matrix.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot([v['epoch'] for v in history],[v['heldout_accuracy'] for v in history],marker='o');ax.set(xlabel='Epoch',ylabel='Held-out accuracy',ylim=(0,1),title='Synthetic corruption recognition, held-out subject');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'synthetic_cnn_training.png',dpi=180)
    print('FINAL HELDOUT ACCURACY',acc,flush=True)
if __name__=='__main__':main()
