"""Source-frame agreement on the 34 visible-sponge transfers.
Measure one midpoint per unique source frame. Use no nearest-neighbor time search.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv,csv,json,time,os,hashlib
R=Path(__file__).resolve().parents[2];S=Path(os.getenv('E2R_EXPANDED',R/'motion'))
out=R/'results/study12/scale';out.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.tolist()))
def table(p,rows):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cv.setNumThreads(1)
def yellow(img):
 mask=cv.inRange(cv.cvtColor(img,cv.COLOR_BGR2HSV),(23,104,65),(39,255,255))
 mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((5,5),np.uint8))
 n,_,stats,cent=cv.connectedComponentsWithStats(mask)
 if n==1:return (None,0)
 j=np.argmax(stats[1:,4])+1
 return cent[j],int(stats[j,4])
def score(t):
 k=t['id'];p=S/k;z=np.load(p/'motion.npz');f=z['source_frame_idx'];ix,first,counts=np.unique(f,return_index=True,return_counts=True)
 sel={int(a+(b-1)//2)for a,b in zip(first,counts)};desk=read(p/'view_fit.json').get('reference',-99)if t['family']=='Loaded tray'else -99
 if not isinstance(desk,int):desk=-99
 if k=='return':desk=int(f[222])
 streams=[cv.VideoCapture(str(p/(tag+'.mp4')),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])for tag in ['human','robot_reconstructed']]
 h,w=540,960;norm=np.hypot(w,h);data=[];anchor=None
 for i in range(t['frames']):
  assert all(s.grab()for s in streams)
  if i not in sel:continue
  ims=[s.retrieve()[1] for s in streams];assert all(a.shape[:2]==(h,w)for a in ims)
  (x,aa),(y,bb)=[yellow(a) for a in ims]
  if anchor is None and bb>=1200:anchor=y
  core=bool(min(abs(int(f[i])-j)for j in (int(f[0]),int(f[-1]),desk))>3)
  ok=bool(min(aa,bb)>=1200 and anchor is not None)
  data.append(dict(id=k,group=t['family'],robot_frame=i,source_frame=int(f[i]),interior=core,eligible=ok,source_area=aa,render_area=bb,source_x=x[0]if x is not None else None,source_y=x[1]if x is not None else None,robot_x=y[0]if y is not None else None,robot_y=y[1]if y is not None else None,error_pct_diag=np.linalg.norm(x-y)/norm*100 if ok else None,frozen_pct_diag=np.linalg.norm(x-anchor)/norm*100 if ok else None))
 for v in streams:v.release()
 assert len(data)==len(ix)
 return data
def describe(rows):
 use=[r for r in rows if r['eligible']];a,b=np.array([[r['error_pct_diag'],r['frozen_pct_diag']]for r in use]).T
 return dict(available=len(rows),visible=len(use),episodes=len(set(r['id']for r in use)),median_pct=np.median(a),p90_pct=np.percentile(a,90),fixed_pct=np.median(b),mean_pct=np.mean(a),mean_fixed_pct=np.mean(b),below5_pct=float(np.mean(a<5)*100))
def from_measurements(items):
 """Recompute timing, visibility, and errors from archived two-view image measurements."""
 import gzip
 with gzip.open(Path(__file__).with_name('observations.csv.gz'),'rt')as f:raw=list(csv.DictReader(f))
 all_data=[];norm=np.hypot(960,540)
 for t in items:
  k=t['id'];p=S/k;z=np.load(p/'motion.npz');f=z['source_frame_idx']
  ix,first,counts=np.unique(f,return_index=True,return_counts=True)
  sel=(first+(counts-1)//2).tolist()
  desk=read(p/'view_fit.json').get('reference',-99)if t['family']=='Loaded tray'else -99
  if not isinstance(desk,int):desk=-99
  if k=='return':desk=int(f[222])
  sample=[x for x in raw if x['id']==k];assert [int(x['robot_frame'])for x in sample]==sel
  anchor=None;data=[]
  for r in sample:
   i=int(r['robot_frame']);assert int(f[i])==int(r['source_frame'])
   aa,bb=[int(r[y])for y in ['source_area','render_area']]
   x=np.array([float(r['source_'+a])for a in 'xy'])if aa else None
   y=np.array([float(r['robot_'+a])for a in 'xy'])if bb else None
   if anchor is None and bb>=1200:anchor=y
   core=bool(min(abs(int(f[i])-j)for j in (int(f[0]),int(f[-1]),desk))>3)
   ok=bool(min(aa,bb)>=1200 and anchor is not None)
   data.append(dict(id=k,group=t['family'],robot_frame=i,source_frame=int(f[i]),interior=core,eligible=ok,source_area=aa,render_area=bb,source_x=x[0]if x is not None else None,source_y=x[1]if x is not None else None,robot_x=y[0]if y is not None else None,robot_y=y[1]if y is not None else None,error_pct_diag=np.linalg.norm(x-y)/norm*100 if ok else None,frozen_pct_diag=np.linalg.norm(x-anchor)/norm*100 if ok else None))
  all_data.append(data)
 return all_data
def main():
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--decode',action='store_true',help='Re-extract observations from the exact paired RGB source streams in each clip directory.')
 args=parser.parse_args()
 t0=time.time();m=read(S/'manifest.json');items=[x for x in m['tasks'] if x['family']in ('Two objects','Loaded tray')]
 if args.decode:
  with ThreadPoolExecutor(max_workers=2) as pool:measurements=list(pool.map(score,items))
 else:measurements=from_measurements(items)
 rows=sum(measurements,[]);table(out/'points.csv',rows)
 data=[dict(id=d[0]['id'],group=d[0]['group'],**describe(d))for d in measurements]
 table(out/'clips.csv',data)
 result=dict(total=describe(rows),interior=describe([r for r in rows if r['interior']]),groups={g:describe([r for r in rows if r['group']==g])for g in ('Two objects','Loaded tray')})
 result['improved_clips']=sum(x['mean_pct']<x['mean_fixed_pct'] for x in data)
 result['elapsed_s']=time.time()-t0;result['recordings']=2
 result['threshold_sweep']=[dict(min_area=a,**describe([{**r,'eligible':r['eligible']and min(r['source_area'],r['render_area'])>=a}for r in rows]))for a in (1200,1800,2400)]
 dump(out/'visual.json',result);print(result)
if __name__=='__main__':main()
