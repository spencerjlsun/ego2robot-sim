"""Recenter observed grasps in world XY. No mass, friction or outcome enters IK."""
from stress import np,Rot,mj
def smooth(t):return t**3*(10+t*(-15+6*t))
def pulse(n,first,last):
 # approach from the archived starting pose. Remove correction while carrying.
 ix=np.arange(n)
 return smooth(np.clip(ix/first[-1],0,1))*(1-smooth(np.clip((ix-last[0]+1)/len(last),0,1)))
def fk(s,q,jac=False):
 # Compute TCP pose from the rigid hand transform. No collision or dynamics step.
 m=s.m;d=mj.MjData(m);n=s.n;a=s.arm
 body=np.array([m.site(k).bodyid[0]for k in (['tcp']if a==1 else ['left_tcp','right_tcp'])])
 site=np.array([m.site(k).id for k in (['tcp']if a==1 else ['left_tcp','right_tcp'])])
 off=m.site_pos[site]
 local=Rot.from_quat(np.roll(m.site_quat[site],-1,axis=1)).as_matrix()
 ids=s.joints.ravel()
 p=np.empty((n,a,3));R=np.empty((n,a,3,3))
 if jac:
  axes=np.empty((n,7*a,3));anchors=np.empty_like(axes)
 for i,row in enumerate(q):
  d.qpos[ids]=row
  mj.mj_kinematics(m,d)
  p[i]=d.xpos[body];R[i]=d.xmat[body].reshape(a,3,3)
  if jac:axes[i]=d.xaxis[ids];anchors[i]=d.xanchor[ids]
 p+=np.einsum('naij,aj->nai',R,off)
 R=np.einsum('naij,ajk->naik',R,local)
 if not jac:return p,R
 ax=axes.reshape(n,a,7,3);ab=anchors.reshape(n,a,7,3)
 jp=np.cross(ax,p[:,:,None,:]-ab)
 J=np.concatenate([jp,ax],axis=-1).transpose(0,1,3,2)
 return p,R,np.linalg.pinv(J,rcond=1e-9)
class Correction:
 def __init__(self,s):
  self.s=s;z=s.z
  self.p,self.R,self.G=fk(s,s.q,True)
  assert np.max(np.abs(self.p-z['eef_xyz_world_m']))<1e-7
  assert np.max(np.abs(self.R-Rot.from_quat(z['eef_quat_xyzw_world'].reshape(-1,4)).as_matrix().reshape(s.n,s.arm,3,3)))<1e-7
  self.scale=np.zeros((s.n,s.arm,1))
  first=np.flatnonzero(s.ph=='approach')
  for a,k in enumerate(s.targets):
   if s.family=='reorient':last=np.flatnonzero(np.isin(s.ph,['turn','carry']))
   else:last=np.flatnonzero(s.ph==('transfer' if s.family=='tray'else k[4:]+'_transfer'))
   self.scale[:,a,0]=pulse(s.n,first,last)
 def adjust(self,delta):
  s=self.s;dy=np.array([delta[s.names.index(t)]for t in s.targets])
  desired=self.p.copy();desired[:,:,:2]+=dy[None]*self.scale
  def solve(error):return np.einsum('naij,naj->nai',self.G,error).reshape(s.n,-1)
  target=desired-self.p
  q=s.q+solve(np.concatenate([target,np.zeros_like(target)],axis=-1))
  # Two residual iterations with the nominal pose Jacobian. Check the result at every frame.
  for _ in range(2):
   xyz,r=fk(s,q)
   rr=np.einsum('naij,nakj->naik',self.R,r)
   rot=Rot.from_matrix(rr.reshape(-1,3,3)).as_rotvec().reshape(s.n,s.arm,3)
   q+=solve(np.concatenate([desired-xyz,rot],-1))
  xyz,r=fk(s,q)
  rr=np.einsum('naij,nakj->naik',self.R,r)
  tr=np.einsum('naij,nakj->naik',r[:-1],r[1:])
  linear=np.linalg.norm(np.diff(xyz,axis=0),axis=-1).max()*30
  angular=Rot.from_matrix(tr.reshape(-1,3,3)).magnitude().max()*30
  err=np.linalg.norm(xyz-desired,axis=-1).max();angle=Rot.from_matrix(rr.reshape(-1,3,3)).magnitude().max()
  h=np.linalg.norm(xyz-s.mount,axis=-1)
  cmd=s.paths(q);Q=cmd[0][:,:7*s.arm].reshape(-1,s.arm,7)
  speed=np.abs(cmd[1][:,:7*s.arm].reshape(-1,s.arm,7)).max(axis=0)
  valid=bool(err<=.0005 and angle<=.002 and angular<=1.5 and linear<=.6 and (speed<=[2.175]*4+[2.61]*3).all()and np.all(Q>=s.lim[:,:,0])and np.all(Q<=s.lim[:,:,1])and h.min()>=.25 and h.max()<=.8 and xyz[:,:,2].min()>=.01)
  return cmd,dict(kinematic=valid,max_fk_error_mm=1000*err,max_fk_error_rad=angle,max_joint_rad_s=speed.max(),max_linear_m_s=linear,max_angular_rad_s=angular)
