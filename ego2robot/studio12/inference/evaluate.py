"""Apply the spatial residual of each generated program to the same physical task.
Routing is a counterfactual selection from matched calls. Identical controls are memoized.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from matched import *
sys.path.insert(0,str(R/'studio12/robust'))
from stress import Scene
from compensate import Correction
from score import evaluate
from collections import Counter
def table(p,data):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def geometry(t,calib,pr,fix=False):
 k=t['id'];p=S/k
 cam=read(p/'camera.json');K=np.array(cam['K'],float).copy();K[1,2]-=read(p/'view_fit.json').get('vertical_reframing_px',0);U=np.array(cam['R_world_to_camera']);v=np.array(cam['t_world_to_camera_m']).reshape(3);org=-U.T@v
 def pt(uv):
  r=U.T@np.linalg.solve(K,[*uv,1.]);return (org+(calib['height']-org[2])/r[2]*r)[:2]
 pred=np.array(pr['anchor_xy_px']);x=np.array(calib['xy'])
 if fix and pr['primitive']!='bottle'and calib['yellow_candidates']:
  y=min(calib['yellow_candidates'],key=lambda a:np.linalg.norm(pred-a))
  if np.linalg.norm(pred-y)<=72:pred=np.array(y)
 delta=pt(pred)-pt(x);e=np.linalg.norm(pred-x)
 match=[a==pr[key]for a,key in zip(calib['semantic'],['primitive','initial_attribute','goal'])]
 return dict(anchor_u=pred[0],anchor_v=pred[1],error_px=float(e),dx=float(delta[0]),dy=float(delta[1]),label=int(all(match)),within24=int(e<=24 and all(match)))
def route(v):
 return v['confidence']<.90 or (v['primitive']=='bottle')!=(v['initial_attribute']in ['horizontal','upright'])
def run(t):
 k=t['id'];p=out/'trials'/(k+'.json')
 start=time.time()
 a=read(inputs/'references.json')[k];allr={e:read(inputs/'programs'/(k+'_'+e+'.json'))for e in ['medium','high','max']}
 assert all(d['image_sha256']==allr['max']['image_sha256']for d in allr.values())
 c={e:r['program']for e,r in allr.items()}
 seq={'medium':['medium'],'high':['high'],'max':['max'],'medium_router':['medium']+['max']*route(c['medium']),'high_router':['high']+['max']*route(c['high']),'local':['max']}
 s=Scene(k);u=Correction(s);cache={};rows=[]
 for mode,calls in seq.items():
  v=geometry(t,a,c[calls[-1]],mode=='local')
  xy=(v['dx'],v['dy'])
  if xy not in cache:
   delta=np.zeros((len(s.names),2));delta[:1 if s.family=='pick'else len(s.names)]=xy
   if np.linalg.norm(xy)>.08:
    result=dict(task=0,strict=0,continuous=0,peak_overlap_mm=None,failure='registration_outside_80mm')
   else:
    cmd,extra=u.adjust(delta);q,w,f,st,sup=s.roll(np.zeros_like(delta),1.,1.,cmd)
    result=evaluate(s,dict(q=q,v=w,force=f,stats=st,support=sup,**extra))
   cache[xy]=[int(result[y])for y in ['task','strict','continuous']]+[result['failure']]
  task,strict,continuous,reason=cache[xy]
  rows.append(dict(id=k,method=mode,requested='+'.join(calls),routed=int(len(calls)>1),**v,physical_task=task,physical_strict=strict,continuous=continuous,task=v['label']*task,strict=v['label']*strict,reason=reason if v['label']else 'semantic_mismatch'))
 write(p,dict(rows=rows,seconds=time.time()-start,distinct=len(cache)))
 print(k,len(cache),round(time.time()-start,2),flush=True)
def summary():
 files=[read(out/'trials'/(t['id']+'.json'))for t in sample()];data=[x for d in files for x in d['rows']];assert len(data)==180
 r=list(csv.DictReader((inputs/'receipts.csv').open()))
 metered=[v for v in r if v['total_tokens']]
 for x in data:
  calls=[v for v in metered if v['episode_id']==x['id']and v['requested_effort']in x['requested'].split('+')]
  assert sum(a['parsed']=='True'for a in calls)==len(x['requested'].split('+'))
  x['tokens']=sum(int(a['total_tokens'])for a in calls);x['usd']=sum(float(a['est_cost_usd'])for a in calls)
 totals=[]
 for method in dict.fromkeys(x['method']for x in data):
  d=[x for x in data if x['method']==method]
  totals.append(dict(method=method,n=len(d),**{k:sum(x[k]for x in d)for k in ('routed','label','within24','task','strict','tokens','usd')},median_px=float(np.median([x['error_px']for x in d])),usd_each=sum(x['usd']for x in d)/len(d)))
 table(out/'exp4.csv',data);table(out/'policies.csv',totals)
 summary=dict(attempts=len(r),metered=len(metered),successful=sum(v['parsed']=='True'for v in r),**{k:sum(float(v[k])for v in metered) for k in ('total_tokens','uncached_input_tokens','cached_input_tokens','output_tokens','est_cost_usd')},policies=totals,distinct=sum(d['distinct']for d in files),evaluations=len(data),simulation_seconds=sum(d['seconds']for d in files))
 write(out/'summary.json',summary);print(totals)

def integrity():
 for line in (inputs/'SHA256SUMS').read_text().splitlines():
  digest,filename=line.split('  ',1)
  assert hashlib.sha256((inputs/filename).read_bytes()).hexdigest()==digest,filename
 jobs=sample()
 assert len(jobs)==len(set(t['id']for t in jobs))==30
 assert set(read(inputs/'references.json'))==set(t['id']for t in jobs)
 for t in jobs:
  for effort in ('medium','high','max'):
   d=read(inputs/'programs'/(t['id']+'_'+effort+'.json'))
   assert d['id']==t['id'] and d['effort']==effort
 return jobs

def verify():
 actual=list(csv.DictReader((out/'exp4.csv').open()))
 expected=list(csv.DictReader((inputs/'expected.csv').open()))
 assert len(actual)==len(expected)==180
 for a,b in zip(actual,expected):
  assert a.keys()==b.keys()
  for key in a:
   if a[key]==b[key]:continue
   if key in ['anchor_u','anchor_v','error_px','dx','dy','usd'] and math.isclose(float(a[key]),float(b[key]),rel_tol=1e-8,abs_tol=1e-8):continue
   raise ValueError((a['id'],a['method'],key,a[key],b[key]))
 print('Verified all 180 matched decisions against the published rows.')

if __name__=='__main__':
 import argparse
 from concurrent.futures import ProcessPoolExecutor
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--workers',type=int,default=2)
 p.add_argument('--verify-only',action='store_true',help='Check a completed replay without repeating physics.')
 args=p.parse_args()
 jobs=integrity()
 if not args.verify_only:
  (out/'trials').mkdir(exist_ok=True,parents=True)
  with ProcessPoolExecutor(args.workers)as pool:list(pool.map(run,jobs))
  summary()
 verify()
