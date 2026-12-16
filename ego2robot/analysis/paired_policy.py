"""Paired inference on a fixed set of tasks, crossing seeds with reset draws."""
import json,csv
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]/'results'
def export():
 rec=[]
 for folder in sorted((R/'exp5_runs/bc').iterdir()):
  for p in sorted(folder.glob('test_*.json')):
   for trial in json.loads(p.read_text()):
    rec.append(dict(episode_id=folder.name,**{k:trial[k]for k in ['regime','seed','test_seed','task_success','motion_valid_success','final_error_m','ik_success_rate']}))
 assert len(rec)==3000
 with (R/'policy_trials.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,list(rec[0]));w.writeheader();w.writerows(rec)
def compare():
 records=list(csv.DictReader((R/'policy_trials.csv').open()))
 axes=['episode_id','seed','test_seed','regime']
 ids=[sorted({r[k] for r in records})for k in axes]; shape=tuple(map(len,ids))
 assert shape==(5,3,50,4) and len(records)==np.prod(shape)
 data=np.full((*shape,2),np.nan)
 for r in records:
  ix=tuple(a.index(r[k])for a,k in zip(ids,axes))
  data[ix]=[int(r[k].lower()in ('1','true'))for k in ('task_success','motion_valid_success')]
 assert np.isfinite(data).all()
 rng=np.random.default_rng(20261216)
 # Preserve the shared test randomization and all pairings across regimes.
 # Tasks are fixed. Resample the crossed policy and reset seeds separately.
 draws=np.zeros((10000,4,2));tests=rng.integers(0,50,(10000,1,50))
 for x in data:
  draws+=x[rng.integers(0,3,(10000,3,1)),tests].mean(axis=(1,2))/5.
 rows=[]
 for m,target in enumerate(['task','motion_valid']):
  for j,label in enumerate(['corrected − direct','10 − 1','25 − 10']):
   a=data[:,:,:,j,m];b=data[:,:,:,j+1,m]
   l,h=np.quantile(100*(draws[:,j+1,m]-draws[:,j,m]),[.025,.975])
   rows.append(dict(outcome=target,change=label,from_regime=j,to_regime=j+1,n=a.size,gained=int((b>a).sum()),lost=int((a>b).sum()),delta_pp=round((b-a).mean()*100,4),lo_pp=round(l,4),hi_pp=round(h,4),resamples=len(draws)))
 with (R/'policy_contrasts.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 if (R/'exp5_runs/bc').is_dir():export()
 compare()
