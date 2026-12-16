"""25 Hz command targets from the dynamics experiments, compiled into native 20 Hz arm paths."""
from env8 import *
from agent.timeline import RATE,track,maximum_filter1d,gaussian_filter1d
from agent.fit import REGISTRY,compose_scene,solve_ik,rot
from scipy.spatial.transform import Rotation,Slerp
from scipy.interpolate import interp1d
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from render import csvdump
import time,csv
def audit(row):
 k=row['episode_id'];r=row['primary_embodiment'];spec=REGISTRY[r];arms=spec.arms
 folder=ROOT/'results/exp1_episodes'/k
 cmd=read(folder/'commands.json');w=read(folder/'world_spec.json')
 n=len(cmd);t=np.arange(n)/25
 xyz=np.array([a['positions'] for a in cmd]).reshape(n,arms,3)
 R=np.array([np.broadcast_to(a['rotations'],(arms,3,3)) for a in cmd])
 rotations=[Slerp(t,Rotation.from_matrix(R[:,j]))for j in range(arms)]
 base=np.array([a.get('base',[0.,0.,0.]) for a in cmd])
 jaw=np.array([np.broadcast_to(a.get('jaw',.04),(arms,)) for a in cmd])
 floor=.75 if spec.mobile else w['table_z']
 mounts=w.get('base_mounts',[[0.,(.31-j*.62) if arms==2 else 0.,floor]for j in range(arms)])
 s=compose_scene(r,dict(precision_tool='jaw',base_mounts=mounts,table_z=w['table_z'],table=not spec.mobile))
 X=np.linspace(0,t[-1],round(t[-1]*RATE)+1)
 def velocity_ok(m):return m['max_speed_m_s']<=.60 and m['max_angular_rad_s']<=1.5 and m['max_joint_rad_s']<=2.175
 def passed(m):
  return velocity_ok(m) and m['ik_rate']==1 and m['joint_limits_ok'] and not m['arm_contact_frames'] and m['native_radius_m'][0]>=.25 and m['native_radius_m'][1]<=.80 and m['native_z_m'][0]>=.01
 for it in range(6):
  def interp(a):return interp1d(t,a,axis=0,assume_sorted=True)(X)
  B=interp(base);Y=rot(np.rad2deg(B[:,2]));shift=np.c_[B[:,:2],np.zeros(len(X))]
  target=interp(xyz);axis=np.stack([a(X).as_matrix() for a in rotations],axis=1)
  f=SimpleNamespace(g=dict(eid=k),r=r,spec=spec,floor=floor,X=X,meta=dict(fps=25),base=B,brot=Y,shift=shift,
    goals=(target-shift[:,None])@Y,axes=Y.transpose(0,2,1)[:,None]@axis)
  fingers=np.repeat(np.clip(interp(jaw),0,.08)/2,2,axis=1)
  if r=='ur5e':
   a=np.clip(np.arccos(np.clip((interp(jaw)[:,0]-.0114)/np.hypot(.074,.088),-1,1))-np.arctan2(.088,.074),0,.8)
   fingers=np.stack([a,-a,a,-a]*2,axis=1)
  if r=='dexterous_allegro':fingers=interp(np.array([a.get('fingers',[0.]*16)for a in cmd]))
  q=[];err=[];prev=None
  for i in range(len(X)):
   z=solve_ik(s,target[i],axis[i],previous=prev,base=B[i],fingers=fingers[i],max_iter=45,tol=.00035,angle_tol=.003)
   prev=z.qpos;q.append(prev);err.append([z.err_m,z.err_rad])
  q=np.asarray(q);err=np.asarray(err)
  m,speeds,actual,orient,*_=track(s,f,q,err)
  if it==0:pre=m.copy()
  fac=(speeds/np.array([[.565],[1.405],[1.97]])).max(0)
  if it==5 or fac.max()<1.04 or m['ik_rate']<.90:break
  dur=np.maximum(1,gaussian_filter1d(maximum_filter1d(fac,size=5),1.35))
  edge=np.r_[0,np.cumsum(dur)]
  if edge[-1]>1800:break
  X=np.interp(np.linspace(0,edge[-1],int(np.ceil(edge[-1]))+1),edge,X)
 np.savez_compressed(OUT/'scale'/(k+'.npz'),time_s=np.arange(len(X))/RATE,control_time_s=X,qpos=q,tcp_actual=actual,tcp_goal=f.goals,base=B,orientation=orient,axes=f.axes,error=err,mounts=mounts)
 return dict(episode_id=k,robot=r,family=row['task_family'],primitive=w['task_family'],initial_frames=pre['frames'],frames=len(X),ik_ok=m['ik_ok'],ik_rate=m['ik_rate'],before_speed_ok=velocity_ok(pre),speed_ok=velocity_ok(m),initial_pass=passed(pre),passed=passed(m),iterations=it,speed=m['max_speed_m_s'],angular=m['max_angular_rad_s'],joint=m['max_joint_rad_s'],contact_frames=m['arm_contact_frames'],joint_limits_ok=m['joint_limits_ok'],rmin=m['native_radius_m'][0],rmax=m['native_radius_m'][1],zmin=m['native_z_m'][0])
if __name__=='__main__':
 (OUT/'scale').mkdir(parents=True,exist_ok=True)
 t=time.monotonic()
 with ProcessPoolExecutor(int(os.environ.get('WORKERS',2))) as pool:
  rows=[]
  for row in pool.map(audit,csv.DictReader(open(ROOT/'corpus/manifest.csv'))):
   rows.append(row);print(len(rows),row['episode_id'],row['passed'],flush=True)
 csvdump(ROOT/'results/native_scale.csv',rows)
 write(ROOT/'results/native_scale.json',dict(wall_s=time.monotonic()-t,n=len(rows),**{k:int(sum(x[k]for x in rows)) for k in ['initial_frames','frames','ik_ok','before_speed_ok','speed_ok','initial_pass','passed']}))
