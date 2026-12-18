"""Offline measured-vs-equilibrium dynamics audit. Never invoked during acquisition."""
import argparse,csv,sys,json
from pathlib import Path
import numpy as np
from reconstruct import csv_write
from benchmark import rmse
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tipvoxel-dir',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
 p.add_argument('--runs',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 sys.path.insert(0,str(a.tipvoxel_dir.resolve()))
 from TipVoxel_1_1 import CleanDataReader
 scores=[]
 with CleanDataReader(a.data) as data:
  for run in a.runs:
   raw=list(csv.DictReader((run/'measurements.csv').open()));obs=list(csv.DictReader((run/'target_observations.csv').open()))
   ts=np.array([float(r['time_s']) for r in raw]);loc=np.array([[float(r[f'actual_est_{c}_a']) for c in 'xyz'] for r in raw])
   c=[];n=[]
   for o in obs:
    if o['valid']!='True':continue
    i=int(np.argmin(abs(ts-float(o['t_s']))))
    v=np.array([data.point(*q)['FrequencyShift'] for q in loc[i-2:i+1]])
    c.append(float(o['corrected_df_hz'])-np.dot([1/6,4/6,1/6],v))
    n.append(float(o['naive_df_hz'])-v[-1])
   r=dict(run=run.name,valid_targets=len(c),corrected_measurement_rmse_hz=rmse(np.array(c),0),raw_pll_rmse_hz=rmse(np.array(n),0))
   scores.append(r);print(json.dumps(r),flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);csv_write(a.out,scores)
if __name__=='__main__':main()
