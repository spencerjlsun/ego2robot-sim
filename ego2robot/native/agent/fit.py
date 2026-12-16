"""Calibrated evidence keyframes -> typed scene -> bounded embodiment repair.
World coordinates use +x forward, +y left, +z up. Body mesh coordinates
are arranged right, forward, up in the horizontal plane.
"""
import json,math
from pathlib import Path
import numpy as np
import cv2, mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from sim.embodiments import compose_scene,BASE,REGISTRY
from sim.kinematics import solve_ik,synergy,DOWN
from core.agent.scene_compiler import calibration
B=np.array([[0.,1,0],[-1,0,0],[0,0,1.]])
def rot(a,axis='z'):return Rotation.from_euler(axis,a,degrees=True).as_matrix()
def interp(keys,X,smooth=0):
 data=np.array(keys,float);i=np.argsort(data[:,0],kind='stable');data=data[i]
 data=data[np.r_[np.diff(data[:,0])>0,True]]
 if len(data)==1:return np.tile(data[0,1:],(len(X),1))
 y=PchipInterpolator(data[:,0],data[:,1:],axis=0)(np.clip(X,*data[[0,-1],0]))
 if smooth:y=gaussian_filter1d(y,smooth,axis=0,mode='nearest')
 return y
def path(g,X,M,default):return interp(g[M],X)[:,0] if M in g else np.full(len(X),default)
def times(g,meta,rate=20):
 n=round((g['end']-g['start'])/meta['fps']*rate)+1
 return np.linspace(g['start'],g['end'],max(8,n))
class SceneFit:
 def __init__(self,g,meta,X,dx=.48,dy=0,span_factor=1):
  self.g=g;self.meta=meta;self.X=X;self.r=g['robot'];self.spec=s=REGISTRY[self.r];self.floor=.75 if s.mobile else 0.
  ar=meta['height']/meta['width'];self.ar=ar
  self.span=g['span']*span_factor
  self.tilt=np.deg2rad(g['tilt']);self.f=g.get('lens',1.68); self.focus=self.f*self.span
  self.center=np.array([dx,dy,self.floor+g.get('focus_z',np.median(np.array(g['keys'])[:,3]))]);self.azimuth=g.get('azimuth',0.);self.eye=self.center+rot(self.azimuth)@np.array([-np.cos(self.tilt),0,np.sin(self.tilt)])*self.focus
  self.cam=dict(pos=self.eye,target=self.center,fovy=np.rad2deg(2*np.arctan(.5*ar/self.f)),landmarks=[])
  cal=calibration(self.cam,(meta['width'],meta['height']))
  self.V=cal['world_to_camera'][:,:3]
  self.K=np.array(cal['K'])
  self.base=interp(g.get('mobile',[[0,0,0,0]]),X,1.5);self.brot=rot(self.base[:,2]);self.base[:,2]*=math.pi/180
  self.shift=np.c_[self.base[:,:2],np.zeros(len(X))]
  self.a=interp(g['keys'],X,1.15)
  self.angle=self.a[:,3];self.grip=np.clip(self.a[:,4],0,1)
  self.sizes=path(g,X,'size_keys',g['size'])
  self.grasp=self.lift(self.a[:,:3]);self.goal=self.grasp.copy()
  self.orient=rot(self.angle+self.azimuth)@B
  self.goal+=self.orient@np.array(g.get('offset',[0.,0.,0.]))
  if 'grip_local' in g:
   p0,r0=self.object()
   self.goal=p0+r0@np.asarray(g['grip_local'])
  if 'rail' in g:
   # Determine the one allowed rail axis from the registered support frame.
   # Moving the chassis before acquisition must not move the slider in the world.
   a=g['rail'];start,end=a['first'],a['last']
   kdata=interp(g['keys'],[start,end],0)
   begin,finish=self.lift(kdata[:,:3]);basis=rot(kdata[0,3]+self.azimuth)@B
   axis=basis@a['axis'];length=(finish-begin)@axis
   length=length if abs(length)>.0005 else .0005
   dist=np.clip((self.grasp-begin)@axis/length,0,1)
   dist[X<=start]=0;dist[X>=end]=1
   self.slider_world=begin+dist[:,None]*length*axis
   self.slider_rotation=basis
   slider=(self.brot.transpose(0,2,1)@(self.slider_world-self.shift)[:,:,None])[:,:,0]
   weight=np.clip(np.minimum((X-start+5)/5,(end+5-X)/5),0,1)
   self.goal+=weight[:,None]*(slider-self.grasp)
  self.goals=self.goal[:,None,:]
  if s.arms==2:
   sep=path(g,X,'separation_keys',g.get('separation',.31))
   self.goals=self.goals+(self.orient[:,:,0]*sep[:,None]/2)[:,None,:]*np.array([[[-1],[1]]])
   if 'grip_offsets' in g:self.goals=self.goal[:,None,:]+np.asarray(g['grip_offsets'])@np.swapaxes(self.orient,1,2)
   if 'goals_keys' in g:
    self.goals=np.stack([self.lift(interp(ks,X,1)[:,:3])for ks in g['goals_keys']],1)
  self.yaws=self.angle+g.get('grip_yaw',0.)
  if 'grip_yaw_keys' in g:self.yaws=interp(g['grip_yaw_keys'],X,1.15)[:,0]
  self.yaws+=self.azimuth
  self.jaws=np.tile(self.sizes[:,None],(1,s.arms))
  if 'sizes' in g:self.jaws[:]=np.asarray(g['sizes'])
  self.closures=np.tile(self.grip[:,None],(1,s.arms))
  if 'grip_keys' in g:self.closures=np.stack([interp(ks,X,1)[:,0] for ks in g['grip_keys']],1)
  if 'secondary_contact' in g:
   sec=next(o for o in g['fixtures'] if o.get('secondary'))
   position,_=self.object(sec)
   cue,blend=interp(g['secondary_contact'],X,.65).T
   blend=np.clip(blend,0,1);cue=np.clip(cue,0,1)
   self.goals[:,0]=self.goals[:,0]*(1.-blend[:,None])+position*blend[:,None]
   self.grip=self.closures[:,0]=self.grip*(1.-blend)+cue*blend
   self.jaws[:,0]=self.jaws[:,0]*(1.-blend)+g['secondary_gap_m']*blend
  if g['mode']!='tool':self.jaws+=(np.minimum(.08,self.jaws+.037)-self.jaws)*(1-self.closures)
  if 'clearance' in g:
   # Give both native wrists a clear approach. Separation is enforced in the task plane.
   h=self.goals[:,:,2]-self.floor
   self.goals[:,:,2]=self.floor+np.clip(h+(1-np.clip(self.closures,0,1))*g['approach_m'],g['clearance'],.355)
   if self.spec.arms==2:
    ctr=self.goals[:,:,1].mean(1)
    half=np.clip((self.goals[:,0,1]-self.goals[:,1,1])*.5,g.get('half_hand_clearance',.087),.30)
    self.goals[:,:,1]=ctr[:,None]+half[:,None]*[1,-1]
  if 'rim_plan' in g:
   from plans import rim
   rim.apply(self)
  self.native=self.goals
  self.fingers=[]
  for i,v in enumerate(self.jaws):
   if self.r=='ur5e':
    dd=np.clip(np.arccos(np.clip((v[0]-.0114)/np.hypot(.074,.088),-1,1))-np.arctan2(.088,.074),0,.8)
    self.fingers.append([dd,-dd,dd,-dd]*2)
   elif self.r=='dexterous_allegro':
    # partial finger curl keeps a cylindrical channel between the opposing pads
    self.fingers.append(g.get('dex_open',[.04,.28,.18,.17,0,.27,.20,.18,-.03,.23,.21,.19,1.26,.69,.72,.47])+np.subtract(g.get('dex_closed',[.04,.61,.64,.52,0,.58,.64,.56,-.03,.61,.64,.53,1.39,.86,.92,.67]),g.get('dex_open',[.04,.28,.18,.17,0,.27,.20,.18,-.03,.23,.21,.19,1.26,.69,.72,.47]))*self.grip[i])
   else:self.fingers.append(np.repeat(np.clip(v,0,.08)/2,2))
 def lift(self,uvz):
  a=np.asarray(uvz,float);z=a[...,2]+self.floor
  d=np.stack([(a[...,0]-.5)/self.f,(a[...,1]-.5)*self.ar/self.f,np.ones_like(z)],axis=-1)@self.V
  return self.eye+d*((z-self.eye[2])/np.minimum(-.04,d[...,2]))[...,None]
 def project(self,xyz):
  rel=(np.array(xyz)-self.eye)@self.V.T;xy=rel[...,:2]/rel[...,2,None]*self.f
  return xy/[1,self.ar]+.5
 def object(self,entry=None):
  g=self.g;X=self.X
  if entry and entry.get('registered_container'):
   a=interp(g['object_keys'],np.minimum(X,entry['until']),1.15)
   p=self.lift(a[:,:3]);p[:,2]-=entry['seat_height']
   return p,rot(np.zeros(len(X))+self.azimuth)@B
  if entry is None and hasattr(self,'slider_world'):
   back=self.brot.transpose(0,2,1)
   return (back@(self.slider_world-self.shift)[:,:,None])[:,:,0],back@self.slider_rotation
  if entry is None:
   a=interp(g['object_keys'],X,1.15) if 'object_keys' in g else self.a.copy()
   if g['mode']=='carry' and 'object_keys' not in g:
    on=np.where(self.grip>.94)[0]
    if len(on):a[:on[0]]=a[on[0]];a[on[-1]+1:]=a[on[-1]]
  elif 'keys' in entry:a=interp(entry['keys'],X,1.15)
  else:a=np.tile(entry['at'],(len(X),1))
  mat=rot(a[:,3]+self.azimuth)@B
  tilt=(entry or g).get('tilt_keys')
  if tilt is not None:mat=mat@Rotation.from_euler('xyz',interp(tilt,X,1),degrees=True).as_matrix()
  return self.lift(a[:,:3]),mat
 def world(self,i,v):return np.asarray(v)@self.brot[i].T+self.shift[i]
 def camera_at(self,i):return self.world(i,self.eye),self.V@self.brot[i].T
 def config(self):
  dist=self.g.get('base_separation',max(.27,min(.65,self.g.get('separation',.28)+.27)))
  ms=[(0,dist/2,self.floor),(0,-dist/2,self.floor)]if self.spec.arms==2 else [(0.,0.,self.floor)]
  return {'base_mounts':ms,'camera_pose':self.cam,'precision_tool':'jaw','table':not self.spec.mobile,'table_pos':(.47,0,-.036),'table_size':(.76,.82,.036)}
def angles(f,tau,extra=0):
 from importlib import import_module
 g=f.g;splay=g.get('splay',0);roll=g.get('roll',0)+extra
 if 'native_module' in g:
  cb=getattr(import_module(g['native_module']),'matrices',None)
  if cb is not None:
   value=cb(f,tau,splay,roll)
   if value is not None:return np.asarray(value)
 if f.r=='iiwa':roll+=180
 Y=[f.yaws]*f.spec.arms
 if 'yaw_keys_per_arm' in g:Y=[interp(ks,f.X,1)[:,0] for ks in g['yaw_keys_per_arm']]
 return np.stack([rot(yaw)@rot(-splay if j==0 else splay,'x')@rot(-tau,'y')@rot(roll)@DOWN for j,yaw in enumerate(Y)],axis=1)
def attempt(scene,f,theta,ids,extra=0):
 Mat=angles(f,theta,extra);f.axes=Mat;qp=[];errs=[];Q=None;bad=0
 for i in ids:
  # Solve in body coordinates, then set base pose. Orientation respects chassis yaw.
  ik=solve_ik(scene,f.native[i],Mat[i],previous=Q,fingers=f.fingers[i],base=np.zeros(3),max_iter=55 if 'tcp_tolerance_m' in f.g else 45,tol=f.g.get('tcp_tolerance_m',.00035),angle_tol=.003)
  Q=ik.qpos.copy()
  if f.spec.mobile:Q[scene.indices(BASE)]=f.base[i]
  qp.append(Q);errs.append([ik.err_m,ik.err_rad])
  if ik.err_m>.003 or ik.err_rad>.025:bad+=1
  if bad>=2 and not isinstance(ids,range):break
 return np.array(qp),np.array(errs)
def mount_options(g,meta,X):
 # Retain shape and contact axes, then search camera-to-base registration.
 if g['robot']=='dexterous_allegro':
  yield g['reach'],g['lateral'],1
 r=g['robot'];x0=g.get('reach',.53 if r in ('ur5e','iiwa') else .46)
 for sf in [1,.92,.84]:
  t=SceneFit(g,meta,X,.50,0,sf);ms=np.array(t.config()['base_mounts'])
  a=t.goals-ms[None]
  shift=-np.median(a[:,:,1])
  for reach,dy in [(x0,g.get('lateral',0.)),(x0,shift),(.39,shift),(.545,shift),(.335,shift),(.48,shift-.1),(.48,shift+.1)]:
   rest=(a[:,:,1]+dy)**2+a[:,:,2]**2
   if rest.max()>=.79**2:continue
   hi=(np.sqrt(.79**2-rest)-a[:,:,0]).min()
   lo=max(.16-a[:,:,0].min(),(np.sqrt(np.maximum(.255**2-rest,0))-a[:,:,0]).max())
   if lo>hi:continue
   dx=np.clip(reach-(.5 if dy!=shift or reach==x0 and g.get('reach') is not None else np.median(a[:,:,0])),lo,hi)
   yield .5+dx,dy,sf
def penetrating(s,qi):
 d=s.data(qi)
 for c in d.contact:
  if c.dist>-.001:continue
  names=tuple(s.model.body(int(s.model.geom_bodyid[x])).name for x in c.geom)
  if all(k.startswith('arm') for k in names) or ('world' in names and any(k.startswith('arm')for k in names)):return True
 return False
def solve(g,meta,X):
 r=g['robot'];trial=[];best=None;mincost=np.inf
 ids=np.unique(np.r_[np.linspace(0,len(X)-1,15,dtype=int),np.searchsorted(X,np.array(g['keys'])[:,0]).clip(0,len(X)-1)])
 if len(ids)>32:ids=ids[np.linspace(0,len(ids)-1,32,dtype=int)]
 s=None;reached=set();a=g.get('incline',12);b=g.get('splay',0)
 options=list(mount_options(g,meta,X))
 for sf in (1,.92,.84):
  for t0,s0,flip in [(a,b,0),(a,b,180),(a*.54,.78*b,0),(0,b*.47,0),(0,b*.47,180),(-7,0,0)]:
   for dx,dy,scale in options:
    if sf!=scale:continue
    tok=tuple(np.round([dx,dy,scale,t0,s0,flip],5))
    if tok in reached:continue
    reached.add(tok)
    h={**g,'splay':s0}
    f=SceneFit(h,meta,X,dx,dy,scale)
    if s is None:s=compose_scene(r,f.config())
    q,e=attempt(s,f,t0,ids,flip)
    jump=float(np.max(np.abs(np.diff(q[:,s.indices(sum(s.arms,[]))],axis=0)),initial=0))
    fail=np.count_nonzero((e[:,0]>.00085)|(e[:,1]>.008))
    collision=sum(penetrating(s,qi)for qi in q) if not fail else 0
    radius=np.linalg.norm(f.goals-np.array(s.world['base_mounts']),axis=2)
    bounds=1000*(max(0,radius.max()-.797)+max(0,.253-radius.min())+max(0,.01+f.floor-f.goals[:,:,2].min()))
    cost=bounds+100*(len(ids)-len(q))+fail*20+float(e[:,0].max()*200+e[:,1].max()*5)+max(0,jump-.75)+collision*2
    trial.append(dict(incline=t0,splay=s0,yaw_flip=flip,reach=dx,lateral=dy,scale=scale,sample_count=len(q),contacts=collision,max_error_m=float(e[:,0].max()),cost=cost))
    if cost<mincost:mincost=cost;best=(s,f,t0,flip,len(trial)-1)
    if cost<.26:break
   if mincost<.26:break
  if mincost<.26:break
 if best is None:raise ValueError('No admissible interval for '+g['eid'])
 s,f,t,flip,j=best
 q,e=attempt(s,f,t,range(len(X)),flip)
 return s,f,q,e,trial,j
