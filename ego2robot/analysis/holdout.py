"""Six frames disjoint from the initial twelve. No review position enters the primary fit."""
import sys,csv,json,time,hashlib
from pathlib import Path
import numpy as np,cv2 as cv
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';sys.path.insert(0,str(ROOT))
from agent.astra_client import dump
from agent.keyframe_distiller import read_frames
from sim.selective_renderer import stabilize
cv.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def write(p,rows):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def episode(r):
 eid=r['episode_id'];o=R/'native/episodes'/eid;g=read(o/'scene_plan.json');m=read(o/'task_analysis.json')
 a=read(R/'inference/review'/(eid+'.json'));prop=read(R/'inference/max'/(eid+'.json'));req=a['request'];held=req['test_frames']
 assert len(set(held))==6 and not (set(held)&set(prop['request']['frame_indices']))
 assert g['source_signature']==a['main_signature']==prop['signature'] and a['call_ids']==g['review_ids']
 assert g['ref']==req['reference_frame']
 mobile=g['dynamic'];clip=ROOT/'corpus'/r['local_path'];ref=g['ref']
 w,h=int(r['width']),int(r['height']);scale=min(1,540/w);W,H=round(scale*w),round(scale*h)
 fs=read_frames(clip,[ref,*held])
 if not mobile:
  imgs=[cv.cvtColor(cv.resize(x,(W,H),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB) for x in fs]
  _,bad,transforms=stabilize(imgs,reject_drift=True)
 with np.load(o/'replay.npz')as data:
  x=data['source_frame'];points=data['object_xyz']
  xyz=(points-m['eye'])@np.asarray(m['world_to_camera_rotation']).T
  u=xyz@np.asarray(m['K']).T
  uv=u[:,:2]/u[:,2,None]
 out=[];sec=any(d.get('secondary') for d in g.get('fixtures',[]))
 v=a['review']['verify']
 for j,frame in enumerate(held):
  k,du,dv,vis=v[j];ok=bool(du is not None and dv is not None and float(vis or 0)>.5 and int(k)==frame and 0<=du<=1000 and 0<=dv<=1000)
  if not ok:du=dv=0
  pred=np.array([np.interp(frame,x,col)for col in uv.T]);refuv=uv[0]
  target=np.array([du*w/1000,dv*h/1000])
  registered=mobile or (bad[j+1]==0).mean()>.1
  if not mobile and registered:
   target=cv.perspectiveTransform(np.float64([[target*[W/w,H/h]]]),transforms[j+1])[0,0]*[w/W,h/H]
  visible=ok;ok=ok and registered
  def err(pt):return float(100*np.linalg.norm(pt-target)/np.hypot(w,h))if ok else None
  out.append(dict(episode_id=eid,recording=hashlib.sha256(r['source_url'].encode()).hexdigest()[:16],mobile=int(mobile),frame=frame,visible=int(visible),aligned=int(registered),compared=int(ok),error_pct=err(pred),first_point_pct=err(refuv),secondary=int(sec),component_count=len(g['parts'])))
 return out
def cluster(v,seed=20261216):
 d=defaultdict(list)
 for k,value in v:d[k].append(value)
 data=[np.array(x,float)for x in d.values()];rng=np.random.default_rng(seed)
 draws=[]
 for idx in rng.integers(0,len(data),(3000,len(data))):
  a=np.concatenate([data[i]for i in idx]);draws.append(np.r_[np.median(a,axis=0),np.median(a[:,1])-np.median(a[:,0])])
 return np.percentile(draws,[2.5,97.5],axis=0).T.tolist()
def aggregate(allrows):
 q=[r for r in allrows if r['compared']];subset=lambda flag:[r['error_pct']for r in q if r['mobile']==flag]
 groups=[(r['recording'],[r['error_pct'],r['first_point_pct']])for r in q];intervals=cluster(groups)
 err=np.array([r['error_pct'] for r in q]);first=np.array([r['first_point_pct']for r in q])
 return dict(n=len(allrows),visible=sum(x['visible']for x in allrows),comparable=len(q),episodes=len({x['episode_id']for x in q}),recordings=len(set(x['recording'] for x in q)),secondary_episodes=len({x['episode_id']for x in allrows if x['secondary']}),median_pct=np.median(err),p90_pct=np.percentile(err,90),static_pct=np.median(subset(0))if subset(0)else None,mobile_pct=np.median(subset(1))if subset(1)else None,pck5_pct=100*(err<=5).mean(),baseline_median_pct=np.median(first),baseline_pck5_pct=100*(first<=5).mean(),interval_pct=intervals[0],baseline_interval_pct=intervals[1],difference_interval_pct=intervals[2],bootstrap_reps=3000,mean_parts=float(np.mean([x['component_count']for x in allrows])))
if __name__=='__main__':
 t=time.time();rows=list(csv.DictReader((ROOT/'corpus/manifest.csv').open()));dest=R/'holdout_records'
 with ProcessPoolExecutor(2) as pool:
  todo={r['episode_id']:r for r in rows}
  while todo:
   done=[(k,r)for k,r in todo.items() if (R/'native/episodes'/k/'validation.json').is_file()]
   for k,r in done:
    p=dest/(k+'.json')
    if p.exists() and p.stat().st_mtime>(R/'native/episodes'/k/'validation.json').stat().st_mtime:del todo[k];continue
    try:
     result=pool.submit(episode,r).result()
     dump(p,result);del todo[k];print(k,sum(x['compared']for x in result),flush=True)
    except Exception as e:print('ERROR',k,type(e).__name__,str(e),flush=True)
   if '--watch'not in sys.argv or not todo:break
   time.sleep(10)
 allrows=sum([read(dest/(r['episode_id']+'.json'))for r in rows if (dest/(r['episode_id']+'.json')).exists()],[])
 if allrows:
  write(R/'holdout.csv',allrows);stats=aggregate(allrows);stats.update(wall_s=time.time()-t)
  dump(R/'holdout.json',stats);print(stats)
