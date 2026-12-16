"""All-frame fixed-clock transfer, symmetric-hand replanning, and XY registration shift.
Call from project root or pass --source and --out. See README.md."""
import os,sys
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json,time,ctypes as ct,tempfile,hashlib,subprocess,shutil,argparse,itertools
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import mujoco as mj
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
SOURCE=Path(os.environ.get('E2R_EXPANDED',ROOT/'motion'))
from sim.embodiments import REGISTRY,compose_scene
read=lambda p:json.loads(p.read_text())
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.tolist()))
def table(p,rows):
 with p.open('w')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@lru_cache
def library():
 path=Path(mj.__file__).resolve().parent
 apple=sys.platform=='darwin'
 dll=sorted(path.glob('libmujoco.*.dylib' if apple else 'libmujoco.so*'))[0]
 with tempfile.TemporaryDirectory() as tmp:
  dst=Path(tmp)/'solve.so'
  subprocess.run([shutil.which('c++'),*(['-dynamiclib']if apple else ['-shared','-fPIC']),'-std=c++17','-ffp-contract=off','-O3','-I'+str(path/'include'),'-Wl,-rpath,'+str(path),str(HERE/'solve.cc'),str(dll),'-o',str(dst)],check=True)
  lib=ct.CDLL(str(dst))
 assert lib.version()==mj.mj_version()
 lib.project.argtypes=[ct.c_void_p]+[ct.c_int]*3+[ct.c_void_p]*8+[ct.c_int]*2+[ct.c_double]*2
 lib.project.restype=ct.c_int
 return lib
@lru_cache(maxsize=12)
def load(robot,na,cal):
 name=('paired_'if na==2 else '')+robot
 REGISTRY[name]=replace(REGISTRY[robot],arms=na)
 mounts=[]
 for c in json.loads(cal):
  r=Rot.from_matrix(c['R_world_from_base'])
  if robot=='ur5e':r=r*Rot.from_euler('z',np.pi)
  mounts.append(dict(pos=c['t_world_from_base_m'],quat=np.roll(r.as_quat(),1)))
 s=compose_scene(name,dict(table=True,table_pos=(.4,0,-.036),table_size=(1,1,.036),base_mounts=mounts))
 m=s.model
 # Match the published source site exactly on Panda and iiwa (same stock Panda hand).
 if robot in ('panda','iiwa'):
  for site in s.sites:m.site(site).pos[2]=.1029
 assert m.nq==m.nv==m.njnt and np.array_equal(m.jnt_qposadr,np.arange(m.njnt))
 assert all('adapter' not in m.body(i).name for i in range(m.nbody))
 return s
class Clip:
 def __init__(self,p):
  self.p=p;self.k=p.name
  self.meta=read(p/'task_analysis.json')
  self.hz=self.meta['hz'];self.na=len(self.meta['arms'])
  self.z=dict(np.load(p/'motion.npz',allow_pickle=False))
  cam=read(p/'camera.json')['arm_mounts']
  M=[cam[k]for k in self.meta['arms']]
  self.cal=json.dumps(M);self.base=np.array([c['t_world_from_base_m']for c in M])
  self.xyz=self.z['eef_xyz_world_m'];self.n=len(self.xyz)
  self.R=Rot.from_quat(self.z['eef_quat_xyzw_world'].reshape(-1,4)).as_matrix().reshape(self.n,self.na,3,3)
  self.anchor=self.z['objects_xyz_world_m'][:,0]
  self.hash=digest(p/'motion.npz')
  assert np.allclose(self.z['timestamp_s'],np.arange(self.n)/self.hz,atol=1e-7)
 def use(self,robot):
  self.robot=robot;s=self.s=load(robot,self.na,self.cal);m=s.model
  self.sites=np.array([m.site(k).id for k in s.sites],np.int32)
  self.ji=np.array([s.indices(a)for a in s.arms],np.int32)
  fi=np.array([s.indices(f)for f in s.fingers])
  q=np.tile(s.home,(self.n,1))
  width=self.z['gripper_width_m']
  if robot in ('panda','iiwa'):
   q[:,fi]=self.z['finger_qpos_m'].clip(0,.04)
   if robot=='panda':q[:,self.ji]=self.z['joints_rad']
  elif robot=='ur5e':
   a=np.clip(np.arccos(np.clip((width-.0114)/np.hypot(.074,.088),-1,1))-np.arctan2(.088,.074),0,.8)
   q[:,fi]=a[...,None]*np.array([1,-1,1,-1]*2)
  else:
   opened=np.array([.04,.28,.18,.17,0,.27,.20,.18,-.03,.23,.21,.19,1.26,.69,.72,.47])
   closed=np.array([.04,.61,.64,.52,0,.58,.64,.56,-.03,.61,.64,.53,1.39,.86,.92,.67])
   q[:,fi]=opened+(closed-opened)*np.clip((.08-width)/.05,0,1)[...,None]
  mask=m.jnt_limited.astype(bool)
  q[:,mask]=np.clip(q[:,mask],*m.jnt_range[mask].T)
  self.q=q
 def run(self,goal,rot,mode=2,q0=None,precision=False):
  m=self.s.model;q=(self.q if q0 is None else q0).copy()
  xyz=np.empty(goal.shape);R=np.empty(rot.shape);gap=np.empty(self.n)
  pts=np.ascontiguousarray(goal);axes=np.ascontiguousarray(rot)
  arr=[self.sites,self.ji,pts,axes,q,xyz,R,gap]
  rc=library().project(m._address,self.n,self.na,self.ji.shape[1],*[v.ctypes.data for v in arr],mode,20 if mode==1 else 54,2e-6 if precision else .0001,2e-5 if precision else .001)
  assert rc==0
  return q,xyz,R,gap
 def assess(self,observed,goal,rot,scale=1.):
  q,x,r,gap=observed
  dx=np.linalg.norm(x-goal,axis=-1)
  dr=Rot.from_matrix((r.swapaxes(-1,-2)@rot).reshape(-1,3,3)).magnitude().reshape(dx.shape)
  tracked=(dx<=.001)&(dr<=.01)
  rr=np.linalg.norm(x-self.base,axis=-1)
  rate=self.hz/scale
  v=np.linalg.norm(np.diff(x,axis=0),axis=-1).max()*rate
  w=Rot.from_matrix((r[1:]@r[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().max()*rate
  j=np.abs(np.diff(q[:,self.ji],axis=0)).max()*rate
  limits=self.s.model.jnt_range;mask=self.s.model.jnt_limited.astype(bool)
  lo,hi=limits[mask].T
  limits_ok=((q[:,mask]>=lo-1e-8)&(q[:,mask]<=hi+1e-8)).all()
  z=(x-self.base)[:,:,2].min()
  checks=dict(ik=tracked.all(),speed=v<=.6 and w<=1.5 and j<=2.175,limits=limits_ok,geometry=gap.max()<=.001,workspace=rr.min()>=.25 and rr.max()<=.8 and z>=.01)
  return dict(motion_pass=all(checks.values()),all_ik=bool(checks['ik']),failures='|'.join(k for k,v in checks.items()if not v),tracked_arm_frames=int(tracked.sum()),max_tcp_mm=1000*dx.max(),rms_tcp_mm=1000*np.sqrt((dx**2).mean()),max_angle_rad=dr.max(),max_speed_m_s=v,max_omega_rad_s=w,max_joint_rad_s=j,overlap_frames=int((gap>.001).sum()),max_overlap_mm=1000*gap.max(),min_radius_m=rr.min(),max_radius_m=rr.max(),min_height_m=z)

def info(c):
 return dict(id=c.k,category=c.meta['family'],mode=c.meta['mode'],arms=c.na,frames=c.n,hz=c.hz,motion_sha256=c.hash,camera_sha256=digest(c.p/'camera.json'))
def shift(c,index):
 c.use('panda')
 nom=c.run(c.xyz,c.R,0)
 assert np.max(np.abs(nom[1]-c.xyz))<1e-7 and np.max(np.abs(nom[2]-c.R))<1e-6
 records=[]
 offset=c.xyz-c.anchor[:,None]
 rand=np.random.default_rng(62000+index)
 for i in range(30):
  d=np.r_[rand.uniform(-.010,.010,2),0.]
  goal=(c.anchor+d)[:,None]+offset
  moved=c.run(goal,c.R,1)
  for method,tr in [('fixed',nom),('retarget',moved)]:
   row=c.assess(tr,goal,c.R)
   records.append(dict(**info(c),seed=62000+index,draw=i,dx_m=d[0],dy_m=d[1],method=method,**row))
 return records
def score(row):
 return (not row['motion_pass'],-row['tracked_arm_frames'],row['overlap_frames'],
         max(row['max_speed_m_s']/.6,row['max_omega_rad_s']/1.5,row['max_joint_rad_s']/2.175),row['rms_tcp_mm'])
def evaluate(c,turns,branch='forward',start=None):
 r=c.R.copy()
 for i,a in enumerate(turns):
  if a:r[:,i,:,:2]*=-1.
 if branch=='saved':
  obs=c.run(c.xyz,r,0)
 elif branch=='reverse':
  obs=tuple(a[::-1].copy()for a in c.run(c.xyz[::-1],r[::-1],2,c.q[::-1]))
 else:
  obs=c.run(c.xyz,r,2,start)
 row=c.assess(obs,c.xyz,r)
 return row,obs,r,turns,branch
def target(c,robot,out,save):
 c.use(robot);na=c.na
 choices=[]
 if robot=='panda':
  choices.append(evaluate(c,[0]*na,'saved'))
 else:
  # A single fixed half turn swaps opposing pads on the same jaw along the entire trajectory.
  allowed=([180,0]if robot=='iiwa'else [0,180]) if robot!='dexterous_allegro'else [0]
  for a in allowed:
   choices.append(evaluate(c,[a]*na))
   if choices[-1][0]['motion_pass']:break
 fixed=min(choices,key=lambda v:score(v[0]))
 count=len(choices)
 if not fixed[0]['motion_pass'] and robot!='panda':
  allturns=list(itertools.product(allowed,repeat=na))
  for turns in allturns:
   if len(set(turns))>1:choices.append(evaluate(c,turns))
   choices.append(evaluate(c,turns,'reverse'))
   if choices[-1][0]['motion_pass']:break
  # Two fixed, deterministic null-space seeds. No arm is moved in the world.
  if robot in ('iiwa','dexterous_allegro')and not any(v[0]['motion_pass']for v in choices):
   for delta in [-.86,.86]:
    for turns in allturns:
     start=c.q.copy()
     start[:,c.ji[:,0]]+=delta
     start[:,c.ji[:,2]]-=delta
     choices.append(evaluate(c,turns,'elbow_'+str(delta),start))
     if choices[-1][0]['motion_pass']:break
    if choices[-1][0]['motion_pass']:break
 def retimed(ch):
  row,obs,r,turns,branch=ch
  factor=max(1.,row['max_speed_m_s']/.6,row['max_omega_rad_s']/1.5,row['max_joint_rad_s']/2.175)
  if factor>1. and factor<=1.5 and row['failures']=='speed':
   scale=min(1.5,factor*1.001)
   return c.assess(obs,c.xyz,r,scale),obs,r,turns,branch,scale
  return (*ch,1.)
 plans=[retimed(ch)for ch in choices]
 # Preserve the original candidate when it already passes.
 replanned=(*fixed,1.) if fixed[0]['motion_pass'] else min(plans,key=lambda v:(not v[0]['motion_pass'],v[-1],score(v[0])))
 if save:
  data={}
  for label,choice in [('fixed',fixed),('replan',replanned)]:
   for key,a in zip(('qpos','fk','rotation','overlap'),choice[1]):data[f'{label}_{key}']=a
  np.savez_compressed(out/'states'/f'{c.k}_{robot}.npz',**data)
 result=[]
 for protocol,(row,obs,r,turns,branch,scale),n in [('fixed',(*fixed,1.),count),('replan',replanned,len(choices))]:
  result.append(dict(**info(c),robot=robot,reference=robot=='panda',protocol=protocol,
    pad_deg='|'.join(str(k) for k in turns),branch=branch,clock_factor=scale,candidates=n,**row))
 return result
def job(args):
 source,out,k,i,run,save=args
 t0=time.perf_counter();c=Clip(source/k)
 A=shift(c,i)if run!='target' else []
 B=[]
 if run!='shift':
  for robot in ['panda','iiwa','ur5e','dexterous_allegro']:
   B.extend(target(c,robot,out,save))
 sec=time.perf_counter()-t0
 print(c.k,round(sec,2),sum(v['motion_pass']for v in A[1::2]),''.join(str(int(v['motion_pass']))for v in B),flush=True)
 return A,B,dict(id=c.k,elapsed_s=sec)
def group(rows):
 return dict(n=len(rows),passed=sum(r['motion_pass']for r in rows),ik=sum(r['all_ik']for r in rows),frames=sum(r['frames']for r in rows),arm_samples=sum(r['frames']*r['arms']for r in rows),tracked=sum(r['tracked_arm_frames']for r in rows),median_rms_mm=np.median([r['rms_tcp_mm']for r in rows]),fail={k:sum(k in r['failures'].split('|')for r in rows)for k in ['ik','speed','workspace','limits','geometry']})
def summary(A,B):
 result={}
 if A:
  fixed,shifted=A[::2],A[1::2]
  assert all(i['id']==j['id']and i['draw']==j['draw'] and i['dx_m']==j['dx_m']for i,j in zip(fixed,shifted))
  gain=np.array([int(j['motion_pass'])-int(i['motion_pass'])for i,j in zip(fixed,shifted)]).reshape(-1,30).mean(1)
  sample=np.random.default_rng(31047).choice(gain,(10000,len(gain)),replace=True).mean(1)
  result['sensitivity']=dict(fixed=group(fixed),retarget=group(shifted),gain_pp=100*gain.mean(),episode_bootstrap_ci95=np.percentile(100*sample,[2.5,97.5]))
 if B:
  for p in ['fixed','replan']:
   tests=[b for b in B if b['protocol']==p]
   result[p]={robot:group([t for t in tests if t['robot']==robot]) for robot in ('panda','iiwa','ur5e','dexterous_allegro')}
   result[p]['changed']=group([t for t in tests if not t['reference']])
   result[p]['changed_single']=group([t for t in tests if not t['reference']and t['arms']==1])
   result[p]['changed_dual']=group([t for t in tests if not t['reference']and t['arms']==2])
   result[p]['changed_jaws']=group([t for t in tests if t['robot']in ('iiwa','ur5e')])
   result[p]['retimed']=sum(t['clock_factor']>1 for t in tests)
  result['gains']={k:sum((not b['motion_pass'])and r['motion_pass']and r['clock_factor']==1 for b,r in zip(B[::2],B[1::2])if b['robot']==k)for k in ('panda','iiwa','ur5e','dexterous_allegro')}
 return result
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--source',type=Path,default=SOURCE)
 parser.add_argument('--out',type=Path,default=ROOT/'results/study12/transfer')
 parser.add_argument('--workers',type=int,default=3)
 parser.add_argument('--only',choices=['target','shift','both'],default='both')
 parser.add_argument('--save',action='store_true',help='retain raw native state traces for separate Python FK readback')
 args=parser.parse_args()
 source=args.source;out=args.out;out.mkdir(parents=True,exist_ok=True)
 if args.save:(out/'states').mkdir(exist_ok=True)
 keys=sorted(v['id'] for v in read(source/'manifest.json')['tasks'])
 assert len(set(keys))==len(keys)==59
 t=time.time()
 with ProcessPoolExecutor(max_workers=args.workers)as pool:
  reports=list(pool.map(job,[(source,out,k,i,args.only,args.save)for i,k in enumerate(keys)]))
 a=sum((x[0]for x in reports),[]);b=sum((x[1]for x in reports),[])
 if a:table(out/'registration.csv',a)
 if b:table(out/'transfer.csv',b)
 stats=summary(a,b)
 stats.update(start_epoch=t,end_epoch=time.time(),wall_s=time.time()-t,workers=args.workers,episodes=len(keys),mujoco=mj.__version__,seed_base=62000)
 table(out/'times.csv',[x[-1]for x in reports]);write(out/'summary.json',stats)
 print('wrote',out,stats['wall_s'])
if __name__=='__main__':main()
