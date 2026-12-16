from .fit import *
from scipy.ndimage import maximum_filter1d
RATE=20
def velocity(P,R,q):
 speed=np.linalg.norm(np.diff(P,axis=0),axis=-1)
 w=np.swapaxes(R[1:],-1,-2)@R[:-1]
 omega=Rotation.from_matrix(w.reshape(-1,3,3)).magnitude().reshape(w.shape[:-2])
 return np.max(speed,1)*RATE,np.max(omega,1)*RATE,np.max(abs(np.diff(q,axis=0)),axis=1)*RATE
def track(s,f,q,err):
 N=len(f.X);a=f.spec.arms
 ap=np.zeros((N,a,3));ar=np.zeros((N,a,3,3));touch=[]
 for i,qi in enumerate(q):
  d=s.data(qi)
  for j,k in enumerate(s.sites):ap[i,j]=d.site(k).xpos;ar[i,j]=d.site(k).xmat.reshape(3,3)
  for c in d.contact:
   if c.dist>-.001:continue
   names=tuple(s.model.body(int(s.model.geom_bodyid[x])).name for x in c.geom)
   if all(k.startswith('arm') for k in names) or ('world' in names and any(k.startswith('arm')for k in names)):
    touch.append((i,*names,round(c.dist*1000,3)))
 R=f.brot[:,None];gp=f.goals@np.swapaxes(f.brot,1,2)+f.shift[:,None]
 ga=R@f.axes
 np0=(ap-f.shift[:,None])@f.brot
 na0=np.swapaxes(R,-2,-1)@ar
 joint=q[:,s.indices(sum(s.arms,[]))]
 z=velocity(gp,ga,joint);y=velocity(ap,ar,joint);w=velocity(f.goals,f.axes,joint);u=velocity(np0,na0,joint)
 speeds=np.maximum.reduce([z,y,w,u])
 mounts=np.array(s.world['base_mounts']);rad=np.linalg.norm(np0-mounts,axis=-1);dr=np.linalg.norm(f.goals-mounts,axis=-1)
 Q=np.array([s.model.joint(n).range for n in sum(s.arms,[])])
 ok=(err[:,0]<=.001)&(err[:,1]<=.01)
 def rg(x):return [float(x.min()),float(x.max())]
 metrics=dict(eid=f.g['eid'],robot=f.r,frames=N,fps=RATE,arms=a,source_start=int(f.X[0]),source_end=int(f.X[-1]),source_fps=f.meta['fps'],ik_ok=int(ok.sum()),ik_rate=float(ok.mean()),native_error_mm=float(err[:,0].max()*1e3),native_error_rad=float(err[:,1].max()),max_speed_m_s=float(speeds[0].max()),max_angular_rad_s=float(speeds[1].max()),max_joint_rad_s=float(speeds[2].max()),native_radius_m=rg(rad),target_radius_m=rg(dr),native_z_m=rg(np0[:,:,2]-f.floor),target_z_m=rg(f.goals[:,:,2]-f.floor),joint_limits_ok=bool(np.all((joint>=Q[:,0]-1e-6)&(joint<=Q[:,1]+1e-6))),duration_s=N/RATE,base_path_m=float(np.linalg.norm(np.diff(f.base[:,:2],axis=0),axis=1).sum()),arm_contact_frames=len(set(i[0]for i in touch)),contacts=touch[:6],min_target_spacing_m=(float(np.linalg.norm(np.diff(gp,axis=1),axis=-1).min())if a==2 else None))
 return metrics,speeds,np0,na0,gp,ga,ap,ar
def plan(g,m):
 x=times(g,m,RATE)
 s,f,q,e,trials,j=solve(g,m,x);info=trials[j]
 g=f.g;roll=info.get("yaw_flip",0)
 raw=None
 for it in range(8):
  d=track(s,f,q,e);p,speeds=d[:2]
  if raw is None:raw=p.copy()
  factor=(speeds/np.array([[.565],[1.405],[1.97]])).max(0)
  if factor.max()<1.04 or it==7 or p['ik_rate']<.9:break
  dur=np.maximum(1,gaussian_filter1d(maximum_filter1d(factor,size=5),1.35))
  edge=np.r_[0,np.cumsum(dur)]
  if edge[-1]>1800:break
  x=np.interp(np.linspace(0,edge[-1],int(np.ceil(edge[-1]))+1),edge,x)
  f=SceneFit(g,m,x,info['reach'],info['lateral'],info['scale'])
  q,e=attempt(s,f,info['incline'],range(len(x)),roll)
 p.update(retiming_passes=it,source_duration_s=(g['end']-g['start'])/m['fps'],pre_retime_maxima=[raw[k]for k in ('max_speed_m_s','max_angular_rad_s','max_joint_rad_s')])
 return s,f,q,e,d,trials,j

def safe_plan(g,m):
 """Try bounded camera / grasp refinements only when dense verification fails."""
 from copy import deepcopy
 best=None;tested=[]
 two=g['robot'] in ('dual_panda','mobile_bimanual') and 'rim_plan' not in g
 for step in range(10 if two else 6):
  index=step if step<6 else [0,1,3,5][step-6]
  v=deepcopy(g)
  if step>=6:
   # When both hands converge on fabric, keep the palm meshes apart
   # without lengthening a finger or removing the modeled hand.
   v['half_hand_clearance']=.123
   v['splay']=0
  if index:
   v['azimuth']=[0,0,-18,16,0,0][index]
   v['span']*= [1,.93,.83,.74,.69,.61][index]
   v['tilt']=max(v['tilt'],[0,55,61,65,70,76][index])
   v['incline']=[0,10,5,0,8,0][index]
   v['splay']=min(v.get('splay',0),5)
   v['clearance']+=min(.048,.012*index)
   v['grip_yaw_keys']=np.array(v['grip_yaw_keys']).copy()
   v['grip_yaw_keys'][:,1]*=[1,.85,.5,.25,0,0][index]
   v['approach_m']*=.86
   if index>=3 and 'goals_keys'in v:
    v.pop('goals_keys');v['separation']=np.clip(v['separation'],.22,.385);v['grip_local']=[0,0,0]
  try:ans=plan(v,m)
  except ValueError as exc:
   if 'No admissible interval' not in str(exc):raise
   tested.append(dict(index=step,issue='workspace'));continue
  p=ans[4][0]
  score=(p['ik_ok']!=p['frames'],(p['native_radius_m'][0]<.25 or p['native_radius_m'][1]>.8 or p['native_z_m'][0]<.01 or not p['joint_limits_ok']),p['arm_contact_frames']>0,p['max_speed_m_s']>.6 or p['max_angular_rad_s']>1.5 or p['max_joint_rad_s']>2.175,1-p['ik_rate'],p['arm_contact_frames'])
  tested.append(dict(index=step,ik=p['ik_rate'],contacts=p['arm_contact_frames'],max_speed=p['max_speed_m_s'],max_joint=p['max_joint_rad_s']))
  if not best or score<best[0]:best=score,ans,step
  if not any(score):break
 if not best:raise ValueError('No mount found for '+g['eid'])
 best[1][1].g.update(fit_attempts=tested,fit_index=best[2])
 from .sightline import choose
 return choose(best[1],m,plan)
