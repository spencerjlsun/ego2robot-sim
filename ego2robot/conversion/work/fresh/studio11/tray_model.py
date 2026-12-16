"""Measured station landmarks and dual-Panda contact rolls for the tray clips."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
from tray_scan import *
import sys,math,time
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
LEGACY=ROOT.parents[1]/'outputs/expansion/09_dual'
sys.path.insert(0,str(LEGACY))
import dual as B,tasks as T
OUT=ROOT/'results/expanded/episodes'
# Four rim corners clockwise from far left, two foot corners L/R, tray top centre,
# observed tray rim slope in pixels (right minus left) and tray length across image.
PIX={
'00150':[369,69,616,64,653,181,366,193,392,244,611,235,478,371,-15,203],
'00540':[340,78,599,72,634,194,336,207,366,257,590,247,515,356,-47,202],
'00960':[377,90,623,77,662,191,375,210,404,260,621,246,480,342,34,201],
'01350':[375,65,630,55,669,175,371,191,400,243,620,233,537,355,1,202],
'01740':[387,97,634,80,670,194,383,214,415,264,630,250,481,337,18,202],
'02130':[361,84,611,81,644,197,357,205,385,256,601,250,537,372,-47,205],
'02910':[384,100,626,103,656,218,372,217,398,270,614,267,504,376,-50,204],
'03300':[447,109,687,127,712,238,433,221,450,274,658,288,486,372,-62,200],
'03690':[414,72,670,87,696,211,397,199,420,251,646,261,507,386,-40,207],
'04080':[265,91,518,66,558,179,262,219,307,266,529,234,520,365,1,205],
'04470':[309,42,580,44,608,169,297,174,336,231,565,225,506,326,-54,205],
'04860':[395,42,661,48,690,175,385,173,411,227,634,225,466,368,49,213],
'05250':[362,11,639,11,673,142,355,149,391,205,626,201,509,285,-6,210],
'05640':[405,85,659,91,690,214,394,208,417,260,641,263,489,362,-20,204]}
# Tray in-basket plan-view yaw estimates at the source endpoints; lateral pickup
# offsets in millimetres from the basket centre. Desk yaw is recovered below.
BASKET={'00150':(-9,5,-2),'00540':(3,-4,1),'00960':(4,1,0),'01350':(2,7,-4),
 '01740':(3,-1,3),'02130':(-4,1,-4),'02910':(-4,-2,4),'03300':(-8,12,-2),
 '03690':(-7,5,0),'04080':(-2,4,-7),'04470':(3,3,0),'04860':(-5,4,5),
 '05250':(5,10,3),'05640':(2,8,0)}
def camera(k):
 pix=np.array(PIX[k][:12]).reshape(6,2)
 world=np.array([[.681,.17,.09],[.681,-.17,.09],[.459,-.17,.09],[.459,.17,.09],[.459,.15,0],[.459,-.15,0]])
 def params(v):
  u,b,y,p,roll,f,z=v
  y,p,roll=np.deg2rad([y,p,roll])
  s,c=np.sin(y),np.cos(y)
  R=Rot.from_rotvec([0,0,roll]).as_matrix()@np.array([[s,-c,0],[-c*np.sin(p),-s*np.sin(p),-np.cos(p)],[c*np.cos(p),s*np.cos(p),-np.sin(p)]])
  K=np.array([[f,0,479.5],[0,f,269.5],[0,0,1.]])
  return K,R,np.linalg.solve(K,[u,b,1])*z-R@[.57,0,.09]
 def err(v):
  K,R,t=params(v);a=(world@R.T+t)@K.T
  return np.r_[(a[:,:2]/a[:,2:]-pix).ravel(),(v-init)/[9,9,4,3.,4,46,.067]]
 init=np.array([*pix[:4].mean(0),3,51,0,595,.77])
 v=least_squares(err,init).x
 K,R,t=params(v)
 def xy(p,z=.038):
  eye=-R.T@t;vec=R.T@np.linalg.solve(K,[*p,1]);return (eye+vec*((z-eye[-1])/vec[-1]))[:2]
 u,b,slope,w=PIX[k][12:];left=xy([u-w/2,b-slope/2]);right=xy([u+w/2,b+slope/2])
 yaw=np.degrees(np.arctan2(*(right-left)*[1,-1]))
 desk=np.r_[xy([u,b]),yaw]
 return dict(K=K,R=R,t=t,size=[960,540],reference=CASES[k][1],donor=CASES[k][0],
             basket_landmarks_px=pix,desk_measurement_uv=[u,b],desk_fit_xy_yaw=desk,corner_rms_px=float(np.sqrt(np.mean(err(v)[:12].reshape(-1,2)**2)*2)))
def get_source(k,i):
 p=DST/(k+'_'+str(i)+'.png')
 return cv.imread(str(p)) if p.exists() else read(k,i)
def sgn(k):return -1 if int(k)<=2910 else 1
def source_pose(k,ref):
 im=get_source(k,ref);hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
 mask=cv.inRange(hsv,(19,105,52),(39,255,255));mask[:,:270]=0;mask[:,695:]=0
 _,_,box,z=cv.connectedComponentsWithStats(mask);j=1+np.argmax(box[1:,4])
 return z[j]
def spec(k,fac=1.,yawfac=1.):
 cal=camera(k);dy,off,last=BASKET[k]
 home=np.array([.57,off*.001*fac,dy*fac]);end=np.array([.57,0.,last*fac])
 d=cal['desk_fit_xy_yaw'].copy()
 d[:2]=np.clip(d[:2],[.248,-.103],[.364,.112]);d[2]=np.clip(d[2]*yawfac,-26,27)
 return home,d,end
def model(k,home):
 mounts=T.mounts(.32,.56)
 r=B.two_arms(mounts)
 r.find('compiler').set('meshdir',str((LEGACY.parent/'panda/model/assets').resolve()))
 w=r.find('worldbody')
 x,y,yaw=home
 T.tray_objects(w,[x,y,.006]);tray=w.find("body[@name='obj_tray']")
 for g in list(tray.findall('geom')):
  if g.get('name','').startswith('ear_'):tray.remove(g)
 axis=Rot.from_euler('z',yaw,degrees=True)
 tray.set('quat',B.fmt(B.quat(yaw)))
 side=sgn(k)
 for tag,loc in [('sponge',[0.,side*.021,.025]),('tube',[.005 if side>0 else -.009,-side*(.041 if k in ('02910','04080') else .050),.019])]:
  body=w.find("body[@name='obj_"+tag+"']")
  body.set('pos',B.fmt(np.array([x,y,.006])+axis.apply(loc)))
  body.set('quat',B.fmt(B.quat(yaw)))
 B.ET.indent(r)
 text=B.ET.tostring(r,encoding='unicode')
 return B.mj.MjModel.from_xml_string(text),mounts,text
def grasp(yaw):
 right=np.asarray(yaw)>90
 return (Rot.from_euler('z',yaw-180.*right,degrees=True)*Rot.from_euler('x',np.where(right,-12.,12.),degrees=True)*Rot.from_euler('z',180.*right,degrees=True)*Rot.from_euler('x',np.pi)).as_quat()
B.goal_quat=grasp
def timeline(k,poses,low=.034,fast=1.,height=.154):
 a,b,c=CASES[k]
 home,desk,end=poses;g=.0016
 def pose(at,z,grip=.016,side=.096):
  x,y,yaw=at;M=Rot.from_euler('z',yaw,degrees=True).as_matrix()[:2,:2]
  return [[*(np.array([x,y])+M@[dx,dy]),z,ang+yaw,grip]for dx,dy,ang in [(.052,side,0),(-.049,-side,180)]]
 def step(tag,n,fr,*args):t.go(tag,max(1,round(n*fast)),int(round(fr)),*pose(*args))
 def carry_frames(x,y):
  span=np.linalg.norm(x[:2]-y[:2])+np.radians(abs(x[2]-y[2]))*.115
  return max(39,round(span*132))+(16 if k in ("02910","04080") else 0)
 start=[.37,0.,0.]
 t=B.Timeline(*pose(start,.162,.016,.205),start=a)
 frame=lambda frac:a+frac*(b-a)
 step('approach',36,frame(.19),home,.15)
 step('descend',26,frame(.25),home,low+.006)
 step('grasp',14,frame(.35),home,low+.006,g)
 step('lift',26,frame(.46),home,height,g)
 step('transfer',carry_frames(home,desk),frame(.61),desk,height,g)
 step('lower',26,frame(.72),desk,low-.0017,g)
 step('release',14,frame(.81),desk,low-.0017)
 step('withdraw',24,frame(.92),desk,.139)
 if c-b<20:
  step('retreat',32,c,start,.163,.016,.199)
  return t
 step('separate',21,b,start,.15,.016,.17)
 r=lambda frac:b+(c-b)*frac
 step('pre_grasp',21,r(.15),desk,.14)
 step('descend_again',25,r(.23),desk,low)
 step('regrasp',14,r(.33),desk,low,g)
 step('lift_again',26,r(.39),desk,height,g)
 step('return',carry_frames(desk,end),r(.53),end,height,g)
 step('seat',26,r(.72),end,low+.0043,g)
 step('release_again',14,r(.82),end,low+.0043)
 step('rise',25,r(.89),end,.15)
 step('retreat',36,c,start,.162,.016,.205)
 return t
def test(k,fac=1.,yawfac=1.,speed=1.,lift=.154,low=.034,save=True,rigid=True):
 if not rigid and save:raise ValueError("Ablations cannot overwrite a reconstruction")
 tic=time.perf_counter()
 poses=spec(k,fac,yawfac);m,mounts,text=model(k,poses[0])
 tl=timeline(k,poses,low=low,fast=speed,height=lift)
 phase,src,tcp=tl.samples();q=[];meta={}
 # Maintain the same material contact points along the full nonlinear SE(2)
 # sweep. Independent straight-line wrist interpolation shortens the baseline.
 for tag,i,j in [('transfer',0,1),('return',1,2)]:
  if not rigid:continue
  ids=np.flatnonzero(np.array(phase)==tag)
  if not len(ids):continue
  u=np.arange(1,len(ids)+1)/len(ids)
  h=u**3*(10-15*u+6*u*u)
  center=poses[i][:2]+h[:,None]*(poses[j][:2]-poses[i][:2])
  R=Rot.from_euler('z',tcp[ids,0,3],degrees=True).as_matrix()[:,:2,:2]
  for side,off in enumerate([[.052,.096],[-.049,-.096]]):
   tcp[ids,side,:2]=center+R@off
 for i,side in enumerate(B.SIDES):
  qi,stats=B.solve(m,side,tcp[:,i]);q.append(qi)
  meta[side]=B.kinematics(m,side,tcp[:,i],qi,stats,mounts[side])
 old=B.mj.mj_step
 audit=dict(minimum=0.,names=[],count=0)
 def observe(m,d):
  old(m,d)
  audit['count']+=1
  if d.ncon:
   dist=d.contact.dist
   i=int(np.argmin(dist))
   if dist[i]<audit['minimum']:
    audit.update(minimum=float(dist[i]),names=[m.geom(g).name for g in d.contact.geom[i]],substep=audit['count']-1)
 B.mj.mj_step=observe
 try:
  rows,frames,physics,forces=B.simulate(m,phase,src,tcp,q,mounts,{s:['obj_tray']for s in B.SIDES},30)
 finally:B.mj.mj_step=old
 KEYS={name:i for i,name,_,_ in tl.key}
 obj=lambda key:np.array([f['objects'][key]['pos_xyz_world']for f in frames])
 tray=obj('obj_tray')
 M=Rot.from_quat([f['objects']['obj_tray']['quat_xyzw_world']for f in frames])
 yaw=M.as_euler('xyz',degrees=True)[:,2]
 trip='seat' in KEYS
 checks={side+'_'+k:bool(v)for side in B.SIDES for k,v in meta[side]['checks'].items()}
 checks.update(solver_clock=audit['count']==(len(frames)-1)*32+1,
   overlap=-audit['minimum']<=.003,no_unexpected_contact=not physics['unexpected_robot_contact_count'],
   no_arm_arm=not physics['arm_arm_contacts'],released=all(not row[arm]['contact_flag']for row in rows[-8:]for arm in B.SIDES),
   upright=M.as_matrix()[:,2,2].min()>np.cos(np.radians(8)))
 metrics=dict(max_substep_overlap_m=-audit['minimum'],substeps=audit['count'],physics_hz=960,overlap_pair=audit['names'],motion_s=len(rows)/30,frames=len(rows))
 def check_support(prefix,indices,kind,target):
  pair=tuple(sorted(('obj_tray',kind)))
  checks[prefix+'_supported']=all(any(tuple(p)==pair for p in frames[i]['object_contacts'])for i in indices)
  xy_d=max(np.linalg.norm(tray[i,:2]-target[:2])for i in indices)
  angle=max(abs(yaw[i]-target[2])for i in indices)
  metrics[prefix+'_xy_m']=xy_d;metrics[prefix+'_angle_deg']=angle
  checks[prefix+'_pose']=xy_d<.009 and angle<4
 check_support('initial',range(5,13),'obj_basket',poses[0])
 check_support('desk',range(KEYS['withdraw']-10,KEYS['withdraw']+1),'table',poses[1])
 if trip:check_support('seated',range(len(frames)-12,len(frames)),'obj_basket',poses[2])
 checks['at_rest']=max(np.linalg.norm(f['objects']['obj_tray']['linear_velocity_world_m_s'])for f in frames[-8:])<.01
 for key in ['obj_sponge','obj_tube']:
  local=M.inv().apply(obj(key)-tray)
  metrics[key+'_max_drift_m']=np.linalg.norm(local-local[0],axis=1).max()
  checks[key+'_retained']=np.all(abs(local[:,:2])<[.058,.077])and np.all((local[:,2]>.012)&(local[:,2]<.038))
  checks[key+'_supported']=all(any(tuple(p)==tuple(sorted((key,'obj_tray')))for p in f['object_contacts'])for f in frames[-8:])
 for key in ['transfer']+(['return']if trip else []):
  j=KEYS[key]
  ii=next(l for l,x in enumerate(phase) if x==key)
  metrics[key+'_min_height_m']=tray[ii:j+1,2].min()
  metrics[key+'_min_pad_N']=np.min(forces[ii*32:j*32+1])
  checks[key+'_clears_rim']=metrics[key+'_min_height_m']>.092
  checks[key+'_force_on_all_pads']=metrics[key+'_min_pad_N']>.01
 checks={k:bool(v)for k,v in checks.items()}
 gate=dict(passed=all(checks.values()),checks=checks,metrics=metrics)
 decisions=dict(solve_s=time.perf_counter()-tic,settings=[fac,yawfac,speed,lift,low],poses=poses,trip=trip)
 print(k,'PASS' if gate['passed']else 'FAIL',round(decisions['solve_s'],2),len(rows),[key for key,v in checks.items()if not v],str(physics['unexpected_pairs'])[:170],'over',round(-audit['minimum']*1e3,3),'table',round(metrics['desk_xy_m'],4),'final',round(metrics.get('seated_xy_m',0),4),flush=True)
 if save:
  tmp=DST/k;tmp.mkdir(parents=True,exist_ok=True)
  path=tmp/('coupled_'+str(fac)+'_'+str(yawfac)+'_'+str(speed)+'.json')
  B.write(path,dict(gate=gate,physics=physics,meta=meta,plan=decisions))
  if gate['passed']:
   path=OUT/('hoyer_tray-'+k);path.mkdir(parents=True,exist_ok=True)
   (path/'scene.xml').write_text(text)
   for f,v in [('eef_trajectory',rows),('object_states',frames),('gate',gate),('physics',physics),('kinematics',meta),('waypoints',tl.key),('mount',mounts),('camera',camera(k)),('plan',decisions)]:B.write(path/(f+'.json'),v)
   np.savez_compressed(path/'state.npz',qpos=np.array([f['qpos']for f in frames]),qvel=np.array([f['qvel']for f in frames]),contact_N=forces)
 return gate
if __name__=='__main__':
 for key in (sys.argv[1:]or CASES):
  try:
   for fac in (1.,.5,0.):
    if test(key,fac=fac,lift=.145)['passed']:break
  except Exception as e:print(key,'error',e,flush=True)
