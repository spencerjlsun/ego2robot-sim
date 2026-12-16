"""Convert an observed multi-view scene program to source and robot coordinates."""
from copy import deepcopy
import numpy as np,math,re
from .scene_compiler import REGISTRY,rz
def hexcolor(c):
 if isinstance(c,list):return '#'+bytes(np.clip(c[:3],0,255).astype('uint8')).hex()
 c=str(c).lstrip('#')
 return '#'+c if re.fullmatch('[A-Fa-f0-9]{6}',c) else '#9b9080'
def seq(x,w,stop):
 d={}
 for row in x or []:
  if not isinstance(row,list) or len(row)<min(w,4):continue
  try:v=list(map(float,(row+[0]*w)[:w]))
  except (TypeError,ValueError):continue
  f=int(np.clip(round(v[0]),0,stop))
  d[f]=[f,*v[1:]]
 return np.array([d[k]for k in sorted(d)],float).reshape(-1,w)
def metric(v,lo=-1.5,hi=1.5):
 return np.clip(np.broadcast_to(np.array(v,float),(3,))/1000,lo,hi)
def parse(raw,m):
 a=deepcopy(raw['observation']);robot=raw['request']['robot'];s=REGISTRY[robot]
 last=m['total_frames']-1;w,h=m['resolution'];aspect=h/w
 t=seq(a['track'],8,last);assert len(t)>1
 if t[0,0]!=0:t=np.vstack([t[0],t]);t[0,0]=0
 if t[-1,0]!=last:t=np.vstack([t,t[-1]]);t[-1,0]=last
 t[:,1:3]=np.clip(t[:,1:3]/1000,.01,.99)
 t[:,3]=np.clip(t[:,3]/1000,.001,.46);t[:,5]=np.clip(t[:,5],0,1)
 for j in (4,6,7):t[:,j]=np.rad2deg(np.unwrap(np.deg2rad(t[:,j])))
 hands=seq(a.get('hands'),9,last)
 if len(hands):
  hands[:,[1,2,3,5,6,7]]/=1000
  hands[:,[4,8]]=hands[:,[4,8]].clip(0,1)
 base=seq(a.get('base'),4,last)
 if len(base)==0:base=np.array([[0.,0.,0.,0.]])
 base[:,1:]-=base[0,1:].copy()
 base[:,3]=np.rad2deg(np.unwrap(np.deg2rad(base[:,3])))
 parts=[]
 for p in a['parts']:
  kind=p[0] if p[0]in ('cyl','ring','box','ellipsoid','capsule')else 'box'
  size=metric(p[2],.0005,2.5);wall=min(size[:2])*.044 if kind=='ring' else None
  transparent=any(x in a['subject'].lower() for x in ('clear','glass','transparent'))
  parts.append([kind,metric(p[1]),size,hexcolor(p[3]),p[4] if len(p)>4 else [0]*3,wall,.49 if transparent and kind in ('ring','cyl','box') else 1.])
 dims=metric(a['dims'],.002,2.5);grasp=metric(np.asarray(a['grasp'],float).reshape(-1,3).mean(axis=0))
 span=float(np.clip(a['span'],.29,2.6));pitch=float(np.clip(a['pitch'],32,84))
 masks=[]
 for poly in a.get('remove',[]) or []:
  try:v=np.asarray(poly,float).reshape(-1,2)/1000
  except (ValueError,TypeError):continue
  if len(v)>=3:masks.append(np.clip(v,0,1))
 return dict(robot=robot,track=t,parts=parts,span=span,pitch=pitch,masks=masks,hands=hands,base=base,dims=dims,grasp=grasp,ref=int(np.clip(a['ref'],0,last)),aspect=aspect)
def make_spec(r,raw,m):
 a=raw['observation'];d=parse(raw,m);robot=d['robot'];bot=REGISTRY[robot];biman=bot.arms==2
 t=d['track'];base=d['base'];hands=d['hands'];end=base[-1,1:].copy();end[2]=np.deg2rad(end[2])
 subject=a['subject'];kind=a['kind'];mode=a['mode'];travel=float(a.get('travel') or 0)
 dims=d['dims'];mass=np.clip(float(a.get('mass')or 75)/1000,.005,7.)
 span=d['span'];pitch=math.radians(d['pitch']);ar=d['aspect'];z0=.75 if bot.mobile else 0
 h0=float(np.median(t[:,3]));f=1.36;center=np.array([.48,0,z0+h0])
 eye=center+f*span*np.array([-np.cos(pitch),0,np.sin(pitch)])
 def xyz(u,v,z):
  return np.array([.48+((.5-v)*ar*span-np.cos(pitch)*(z-h0))/np.sin(pitch),(.5-u)*span,z+z0])
 lm=[dict(world_xyz_m=xyz(u,v,z),normalized_xy=[u,v])for _,u,v,z,*_ in t]
 c=dict(cam_pos_m=eye,cam_target_m=center,fovy_deg=np.rad2deg(2*np.arctan(ar/(2*f))),**{'2D_landmarks':lm})
 pos=xyz(*t[0,1:4]);goal=xyz(*t[-1,1:4])
 if bot.mobile:
  goal=rz(np.degrees(end[2]))@np.clip(goal,[.355,-.15,.79],[.56,.15,1.06])+np.r_[end[:2],0.]
 objkind=kind
 label=r['task_label'].lower()
 # Resolve the benchmark's contact fixture from the visually identified mechanism.
 if bot.precision:
  objkind='collar' if 'bore' in label or 'grind' in label or 'polish' in label else 'socket'
 elif kind=='threaded_cap' or ('twist' in label and 'cap' in label):objkind='threaded_cap'
 elif 'drawer' in label:objkind='drawer'
 elif 'hinged cabinet' in label or 'hinged box' in label:objkind='door'
 elif 'eraser' in label:objkind='wiping_board'
 elif bot.arms==2:objkind='tray' if kind=='tray' else 'box'
 elif kind in ('collar','socket'):objkind='box'
 if objkind=='drawer':
  travel=(travel/1000 if abs(travel)>1 else travel) or .135
  pos[0]=np.clip(pos[0]+.5*dims[1],.52,.66)
 if objkind=='door':travel=travel or (-70 if 'close' in label else 75)
 if objkind=='wiping_board':subject='board'
 if objkind=='cup' and 'reorient' in label:mass=min(mass,.045)
 if 'reorient' in label and 'cup' in label:objkind='cup'
 if objkind=='threaded_cap' or bot.precision:pos[:2]=np.clip(pos[:2],[.39,-.1],[.52,.1])
 if objkind=='wiping_board':dims=metric((a.get('fixture')or {}).get('dims',[240,320,22]),.03,1.)
 axis=[1,0,0]if 'flap'in label else [0,0,1]if objkind=='door' else [-1,0,0]
 o=dict(name=subject,role='articulated' if objkind in ('door','drawer','threaded_cap') else 'manipuland',shape_primitive=objkind,est_pos_world_m=pos,est_size_m=dims,mass_kg=mass,friction_prior=.97,joint_travel_m_or_deg=travel,joint_axis=axis)
 objs=[o];fx=a.get('fixture')or {}
 if fx and not bot.mobile and objkind not in ('door','drawer','wiping_board','socket','collar','threaded_cap'):
  name=str(fx.get('name','fixture'));receiver=fx.get('shape')=='bin' or any(z in name.lower()for z in ('basket','bin','receptacle'))
  size=metric(fx.get('dims',[180,185,60]),.005,1.5)
  at=xyz(fx.get('u',500)/1000,fx.get('v',500)/1000,size[2]*.5)
  objs.append(dict(name=name,shape_primitive='bin'if receiver else 'box',role='target_container'if receiver else 'fixture',est_pos_world_m=at,est_size_m=size))
 for x in (a.get('obstacles')or []):
  sz=metric(x.get('dims',[50]*3),.005,.8);name=str(x.get('name','obstacle'))
  at=xyz(x.get('u',500)/1000,x.get('v',500)/1000,sz[2]/2)
  objs.append(dict(name='glass'if 'glass'in name.lower()else name,shape_primitive='box',role='context',est_pos_world_m=at,est_size_m=sz))
 tr=[]
 for i,(fr,u,v,z,yaw,cl,*_)in enumerate(t):
  b=np.array([np.interp(fr,base[:,0],col)for col in base[:,1:].T]);b[2]=np.deg2rad(b[2])
  if len(hands) and biman:
   hand=np.array([np.interp(fr,hands[:,0],col) for col in hands[:,1:].T]).reshape(2,4)
   pts=np.array([xyz(*p[:3])for p in hand]);gr=hand[:,3]
  else:
   pts=xyz(u,v,z)+(np.array([[0,.14,0],[0,-.14,0]]) if biman else np.zeros((1,3)));gr=np.full(bot.arms,cl)
  tr.append(dict(frame=int(fr),hands_xyz_m=pts@rz(np.degrees(b[2])).T+np.r_[b[:2],0],yaw_deg=yaw+np.degrees(b[2]),aperture_m=.08-gr*.06,base_xyyaw=b))
 boxes=[[float(x)for x in np.r_[p.min(0),p.max(0)]]for p in d['masks']if np.prod(np.ptp(p,axis=0))<.25]
 delta=float(t[-1,4]-t[0,4]);angle=(delta+180)%360-180
 plan=dict(subject=subject,task='reach' if mode=='reach' else 'move',target_xyz_m=goal,base_end=end,grasp_offset_m=np.zeros(3),lift_m=float(np.clip(np.ptp(t[:,3])+.046,.138,.19)),speed_scale=float(np.clip(8.0/m['duration_s'],.83,1.13)),insert_depth_m=.012,yaw_deg=np.clip(angle,-55,55),closure=.98,cycles=5)
 graph=[]
 for i,(fr,*_) in enumerate(t[:-1]):
  phase='manipulate' if t[i,5]>.5 else ('release' if np.max(t[:i+1,5])>.5 else 'approach')
  graph.append(dict(phase=phase,source_frame_range=[int(fr),int(t[i+1,0])]))
 return dict(episode_id=r['episode_id'],schema='egorobot.v8.source.1',signature=raw['signature'],observation=a,selective_partition=dict(active_3d_objects=objs,camera_fit=c,foreground_boxes=[boxes for _ in range(5)]),event_graph=graph,plan=plan,source_track=tr,limitations=[a.get('uncertainty','Monocular scale')],embodiment_adaptations=[dict(adaptation_strategy=mode+'_registered_'+robot)])
