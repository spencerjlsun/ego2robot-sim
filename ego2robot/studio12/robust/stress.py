"""Stress the released MuJoCo programs, pairing the same draws across two controllers."""
import os,sys,time,json,csv,argparse,shutil,tempfile,subprocess,ctypes as ct,hashlib
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
for s in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[s]='1'
import numpy as np,mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
ROOT=Path(__file__).resolve().parents[2]
D=Path(os.environ.get('E2R_EXPANDED',ROOT/'motion'))
OUT=ROOT/'results/study12/robust'
FAMILIES=['pick','reorient','tray']
def read(p):return json.loads(p.read_text())
def write(p,data):p.write_text(json.dumps(data,indent=2,default=lambda x:x.tolist(),allow_nan=False))
def now():return datetime.now(timezone.utc).isoformat()
def table(p,rows):
 with p.open('w',newline='')as f:
  a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def choose():
 ids=[]
 for family in FAMILIES:
  q=sorted(t['id']for t in read(D/'manifest.json')['tasks']if t['id'].startswith('hoyer_'+family+'-') and t['mode']=='New')
  ids.extend(q[i]for i in np.rint(np.linspace(0,len(q)-1,8)).astype(int))
 assert len(set(ids))==24
 return ids
@lru_cache(maxsize=1)
def library():
 path=Path(mj.__file__).resolve().parent
 src=Path(__file__).with_name('replay.c')
 apple=sys.platform=='darwin'
 libs=sorted(path.glob('libmujoco.*.dylib' if apple else 'libmujoco.so*'))
 with tempfile.TemporaryDirectory() as tmp:
  dest=Path(tmp)/'dynamics.so'
  flags=['-dynamiclib']if apple else ['-shared','-fPIC']
  args=[shutil.which('cc'),*flags,'-O3','-ffp-contract=off','-std=c11','-I'+str(path/'include'),'-Wl,-rpath,'+str(path),str(src),str(libs[0]),'-o',str(dest),'-lm']
  subprocess.run(args,check=True)
  lib=ct.CDLL(str(dest))
 lib.run.argtypes=[ct.c_void_p]*8+[ct.c_int]*3+[ct.c_void_p]*5
 lib.run.restype=ct.c_int
 return lib
class Scene:
 def __init__(self,k):
  p=D/k;self.k=k;self.family=k.split('-')[0].split('_')[1]
  self.z=z=dict(np.load(p/'motion.npz',allow_pickle=False))
  self.digest=hashlib.sha256((p/'scene.xml').read_bytes()+(p/'motion.npz').read_bytes()).hexdigest()
  self.m=m=mj.MjModel.from_xml_path(str(p/'scene.xml'));self.n=n=len(z['qpos'])
  assert abs(m.opt.timestep-1/960)<1e-11 and n>60
  self.arm=a=z['joints_rad'].shape[1]
  self.w=z['gripper_setpoint_m'];self.ph=z['phase']
  self.q=z['joints_rad'].reshape(n,-1)
  # The qpos samples are *evaluated* at t = i*32/960 Hz. The spline
  # used knot times i/30, which differ by floating-point rounding. For two
  # contact-sensitive transfers, restore the pre-spline arm knots.
  restore=Path(__file__).with_name(k+'_knots.npz')
  if restore.exists():
   correction=np.load(restore,allow_pickle=False)
   assert self.digest==str(correction['hash'])
   ix=tuple(correction['indices'].T)
   assert np.max(np.abs(self.q[ix]-correction['values']))<3e-15
   self.q=self.q.copy()
   self.q[ix]=correction['values']
  self.width=8*a;self.joints=np.arange(7)[None,:]+9*np.arange(a)[:,None]
  self.lim=m.jnt_range[self.joints];self.mount=np.asarray([m.body(b+'link0').pos.copy() for b in (['']if a==1 else ['left_','right_'])])
  self.targets=[next(iter(set(l)-{''})) for l in z['contact_object'].T]
  self.target=np.array([m.body(name).id for name in self.targets],np.int32)
  self.pads=np.array([m.geom(b+h+'_pad').id for b in (['']if a==1 else ['left_','right_'])for h in ['left','right']],np.int32)
  self.names=dict(pick=['obj_sponge','obj_tube'],tray=['obj_tray','obj_sponge','obj_tube'],reorient=['obj_bottle'])[self.family]
  self.support='obj_bin' if self.family=='pick'else 'obj_basket'
  self.obj=np.array([m.body(b).id for b in self.names+[self.support]],np.int32)
  self.base_mass=m.body_mass.copy();self.base_inertia=m.body_inertia.copy();self.base_friction=m.geom_friction[:,0].copy()
  self.mask=['finger'in m.body(b).name for b in m.geom_bodyid]
  self.hz=960;self.steps=(n-1)*32+1;self.knots=np.arange(n)/30;self.dt=np.arange(self.steps)/960 if a==1 else np.arange(self.steps)*(1/960)
  self.cmd=self.paths(self.q)
  self.plan=read(p/'plan.json') if self.family=='tray' else None
  self.raw_regions=read(p/'gate.json')['metrics']
 def paths(self,q):
  fn=CubicSpline(self.knots,np.column_stack([q,self.w]),bc_type='clamped')
  return [np.ascontiguousarray(fn(self.dt,i),dtype=np.float64)for i in range(3)]
 def roll(self,delta,mass,friction,cmd=None):
  m=self.m;d=mj.MjData(m);a=self.arm;count=len(self.names)
  if cmd is None:cmd=self.cmd
  m.body_mass[self.obj[:-1]]=self.base_mass[self.obj[:-1]]*mass
  m.body_inertia[self.obj[:-1]]=self.base_inertia[self.obj[:-1]]*mass
  m.geom_friction[self.mask,0]=self.base_friction[self.mask]*friction
  mj.mj_setConst(m,d);mj.mj_resetData(m,d)
  d.qpos[:]=self.z['qpos'][0];d.qpos[self.joints]=cmd[0][0,:a*7].reshape(a,7)
  for j in range(count):
   ix=9*a+j*7;d.qpos[ix:ix+2]+=delta[j]
   assert m.jnt_qposadr[m.body_jntadr[self.obj[j]]]==ix
  mj.mj_forward(m,d)
  q=np.empty((self.n,m.nq));v=np.empty((self.n,m.nv))
  force=np.zeros((self.steps,a,2));stats=np.zeros(3);supp=np.zeros((self.n,count),np.int32)
  status=library().run(m._address,d._address,*(x.ctypes.data for x in [*cmd,self.pads,self.target,self.obj]),a,self.steps,count,*(x.ctypes.data for x in [q,v,force,stats,supp]))
  assert not status and np.isfinite(q).all() and np.isclose(d.time,self.steps/960),(self.k,status)
  return q,v,force,stats,supp
def draws(s,seed):
 rng=np.random.default_rng(seed)
 for i in range(30):
  dx=rng.uniform(-.01,.01,(2 if s.family=='pick' else 1,2));mass=rng.uniform(.8,1.2);fr=rng.uniform(.65,1.4)
  if s.family=='tray':dx=np.repeat(dx,3,axis=0)
  yield dx,mass,fr
def collect(job):
 from stress import choose,Scene,OUT,read,write,draws
 index,mode=job
 k=choose()[index];s=Scene(k)
 dest=OUT/'raw'/mode/k;dest.mkdir(exist_ok=True,parents=True)
 def save(j,dx,m,f,cmd=None,extra=None):
  p=dest/('%02d.npz'%j)
  if p.exists():
   with np.load(p) as prev:assert np.array_equal(prev['dx'],dx) and prev['mass']==m and prev['friction']==f
   return
  t=time.monotonic()
  q,v,force,stats,supp=s.roll(dx,m,f,cmd)
  force=force.reshape(len(force),-1)
  np.savez(p,q=q,v=v,force=force.astype('float32'),stats=stats,support=supp,dx=dx,mass=m,friction=f,elapsed_s=time.monotonic()-t,**(extra or {}))
 q,v,force,stats,supp=s.roll(np.zeros((len(s.names),2)),1,1)
 error=abs(q-s.z['qpos']).max()
 print(k,mode,'parity',error,flush=True)
 assert error<1.e-5,(k,error)
 write(dest/'parity.json',dict(id=k,sha256=s.digest,qpos_max_delta=error,qvel_max_delta=abs(v-s.z['qvel']).max(),peak_overlap_mm=1000*stats[0],steps=s.steps,n=s.n))
 if mode=='fixed':
  np.savez(dest/'nominal.npz',q=q,v=v,force=force.reshape(len(force),-1).astype('float32'),stats=stats,support=supp,dx=np.zeros((len(s.names),2)),mass=1.,friction=1.,elapsed_s=0.)
 if mode=='shifted':
  from compensate import Correction
  val=Correction(s)
 for j,(dx,mass,fr)in enumerate(draws(s,5000+index)):
  if mode=='shifted' and j>=5:break
  if mode=='fixed':save(j,dx,mass,fr)
  else:
   cmd,extra=val.adjust(dx)
   save(j,dx,mass,fr,cmd,extra)
  if j%10==9 or mode=='shifted' and j==4:print(now(),k,mode,j,flush=True)
 return k
