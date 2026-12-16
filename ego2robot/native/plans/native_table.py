"""Assign native grippers to the observed tabletop tasks."""
import numpy as np
from agent.fit import rot,interp,B,DOWN
from scipy.spatial.transform import Rotation

def tune(g,meta):
 k=g['eid']
 if 'reorient' in k:
  left=k.endswith('04860')
  g.update(dxgrip=.036 if left else -.050 if k.endswith('03780') else -.005,flat=-85 if left else 65,splay=-90 if left else 90,lateral=-.36 if left else .36,robot='dexterous_allegro',dex_open=[0,.385,.31,.3,0,.36,.32,.31,0,.385,.31,.30,1.18,.76,.59,.43],
   dex_closed=[-.055,.656,.638,.471,0,.68,.624,.5,.055,.656,.638,.471,1.382,.79,1.05,.69],incline=0,roll=0,reach=.32 if left else .445 if k.endswith("03780") else .345 if k.endswith("00900") else .36)
  if k.endswith(('01260','00900')):g['grip_yaw_keys']=[[g['start'],0],[g['end'],0]]
  g['notes']='A coordinated Allegro finger closure surrounds the clear bottle body. The stabilized basket and label azimuth provide orientation cues.'
 elif k.startswith('hoyer_pick'):
  first=k.endswith('03060');tube=g['fixtures'][0];a=g['object_keys'];b=tube['keys']
  # The original left and right grasps overlap. Serialize on the existing single arm in this case.
  st=g['start'];end=g['end'];span=end-st
  goals=[];objs=[[],[]];width=[]
  pose=[a[0][1:],b[0][1:]]
  def add(t,contact,j,dx=0,dy=0,z=None):
   n=round(st+t*span,2);u,v,h,yaw=pose[j]
   goals.append([n,u+dx,v+dy,h if z is None else z,yaw-(180 if first and j else 0),contact])
   for obj,row in zip(objs,pose):obj.append([n,*row])
   width.append([n,[.060,.021][j]])
  for ix,(j,dest) in enumerate([(0,a[6]),(1,b[6]),(1,b[0]),(0,a[0])]):
   t=[0,.241,.525,.764][ix];moving=dest[1:]
   add(t,0,j,0,-.05,.131);add(t+.043,0,j);add(t+.060,1,j)
   pose[j]=[pose[j][0],pose[j][1]-.096,.131,pose[j][3]];add(t+.105,1,j)
   pose[j]=[moving[0],moving[1]-.096,.131,moving[3]];add(t+.157,1,j)
   pose[j]=moving;add(t+.196,1,j);add(t+.206,0,j);add(t+.231,0,j,0,-.058,.126)
  g.update(lateral=-.36 if first else .365,keys=goals,object_keys=objs[0],size_keys=width,robot='panda',incline=12,reach=.32 if first else .36)
  tube['keys']=objs[1]
  for item in ['goals_keys','sizes','yaw_keys_per_arm','separation']:g.pop(item,None)
  g['notes']='The two human grasps are serialized on the single Panda. The ordering on the mat, both insertions and both removals are retained.'
  g['action']='Place the sponge, place the tube, then return each item to its side of the mat.'
 elif k.startswith('galafinger'):
  g.update(robot='panda',size=.052,incline=23,lateral=.302,reach=.448,action='Follow the moving rows and close on the first accessible cup stack at the end of the video.',
    keys=[[151,.571,.842,.151,0,0],[217,.557,.835,.15,0,0],[237,.563,.819,.148,0,0],[251,.592,.691,.139,5,0],[260,.604,.602,.097,15,0],[265,.597,.597,.073,21,.15],[269,.595,.594,.073,21,1]])
 else:
  g.update(robot='panda',size=.012,offset=[.083,0,.01],roll=90,incline=12,splay=-32,notes='One near-rim grip replaces two-handed support. The lower shelf behind the hands is a photographic approximation.')
 return g
def matrices(f,tilt,splay,roll):
 if f.r!='dexterous_allegro':return None
 z=f.yaws
 angles=interp(f.g['tilt_keys'],f.X,1)[:,0]
 r=abs(angles)/90; offset=f.g.get('shift_hand',.014)
 R=rot(z)@B@rot(angles,'x')@rot(splay*(1-r)+r*f.g.get('flat',splay*.63))@np.array([[-1.,0,0],[0,0,1],[0,1,0]])@rot(-tilt,'x')@rot(roll)
 f.native=f.goals=f.goal[:,None,:]-(R@np.array([f.g.get("dxgrip",.012),-offset,-.062]))[:,None,:]
 f.goals[:,:,2]+= (r*f.g.get('release_clearance',.0))[:,None]
 return R[:,None]
