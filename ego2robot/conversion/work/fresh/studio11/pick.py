"""Calibrated free-body transfers for the Hoyer tabletop packing clips."""
from pick_fit import *
import time,math
sys.path.insert(0,str(R/'studio10'))
import pack_trial as ref
B,T,D=ref.B,ref.T,ref.D
OUT=R/'results/expanded/episodes'
# Local contact/placement landmarks, observed sponge and barrel directions at rest,
# range along the bin width, and primary approach side. Axes are unoriented modulo 180.
# [close, first at bin, second at bin, retract, sponge yaw, tube yaw, sponge y, tube y, first body]
events={
156:(45,62,70,79, 0,-19,.043,.046,0),
510:(71,86,94,102, -1,-12,.039,.051,0),
900:(33,56,63,73, 2,-29,.041,.045,0),
1260:(176,193,207,218, 4,-22,.041,.037,0),
1620:(33,51,64,75, 81,-13,.032,.057,0),
1980:(53,68,81,89, -2,23,.046,.040,1),
2340:(177,201,213,222, -55,61,.029,.044,1),
2700:(140,158,172,181,-88,60,.026,.037,1),
3450:(76,93,105,114,-66,51,.032,.037,1),
3810:(84,101,109,115,-18,61,.034,.041,1),
4140:(124,143,149,156,-64,57,.038,.048,1),
4500:(53,76,82,87,-84,75,.038,.048,1),
4860:(158,176,184,191,-57,46,.033,.046,1),
5250:(190,207,215,222,86,-12,.039,.035,1),
5640:(188,204,211,217,65,-22,.037,.041,1),
6000:(130,147,155,164,72,-18,.036,.041,1),
6360:(22,41,50,60,-8,2,.044,.057,1),
6720:(53,70,77,85,88,-16,.037,.054,1)}
def eid(k):return f'hoyer_pick-{k:05d}'
def folder(k):return OUT/eid(k)
def params(k):
 g=fit(k)
 scale=.91 if k>=3810 and k != 4860 else (.84 if k>=3810 else .91)
 cx=g['cx'];org=np.array([cx,0,0])
 g['t']=scale*(g['t']+g['R']@org)-g['R']@org
 # Fit one fixed scale per workspace and back-project each top face at its true height.
 for j,obj in enumerate(['sponge','tube']):
  xyz=invert(g['K'],g['R'],g['t'],g[obj]['box'],[.037,.021][j])
  g[obj]['xy']=xyz.mean(0)
 # The rear sponge in 05640 has a foreshortened long edge. Its dark layer identifies the front face.
 if k==5640:g['sponge']['yaw']=58.
 # Clear the measured rim without enlarging or moving the robot hand.
 if k==156:g['tube']['xy']+=[-.010,.005]
 # Keep the barrel at the measured center. Shift the grasp along the tube to
 # clear the rim. Marker centers differ from the cylinder centerline in depth.
 if k==900:
  g['tube']['xy']+=[.008,-.003]
  g['axial_m']=-.016
 if k==6360:g['tube']['xy']+=[.009,-.003]
 if k==3810:g.update(drop_xy=(.002,.029),drop_m=.129)
 g.update(hx=.081*scale-.003,hy=.109*scale-.003,hz=.065*scale)
 g['projected_bin_quad']=project(g['K'],g['R'],g['t'],[[cx+i*.081*scale,j*.109*scale,g['hz']]for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]])
 return g
def scene(k,g,out):
 mx=.4 if k>=3810 else .386
 mounts=T.mounts(mx,.558);r=B.two_arms(mounts)
 r.find('compiler').set('meshdir',str((D.parent/'panda/model/assets').resolve()))
 w=r.find('worldbody');T.tray_objects(w,[.3,0,0])
 for name in ['obj_tray','obj_basket']:w.remove(w.find("body[@name='%s']"%name))
 for name,h in [('sponge',.019),('tube',.013)]:
  loc=g[name]
  w.find("body[@name='obj_%s']"%name).attrib.update(pos=B.fmt([*loc['xy'],h]),quat=B.fmt(B.quat(loc['yaw'])))
 b=B.new_object(w,'bin',(g['cx'],0,0),free=False)
 x,y,z=[g[t]for t in ('hx','hy','hz')]
 def panel(tag,pos,size):
  geom=B.geometry(b,'bin_'+tag,pos,size,(209,229,229),solref=(.004,1));geom.set('rgba','0.82 0.9 0.9 0.28')
 panel('bottom',(0,0,.002),(x+.003,y+.003,.002))
 for j,a in enumerate((-1,1)):
  panel('x'+str(j),(a*(x+.0015),0,z/2),(.0015,y+.003,z/2))
  panel('y'+str(j),(0,a*(y+.0015),z/2),(x,.0015,z/2))
 B.ET.indent(r);B.ET.ElementTree(r).write(out/'scene.xml',encoding='unicode')
 return B.mj.MjModel.from_xml_path(str(out/'scene.xml')),mounts
def plan(k,g,step=0):
 start,end=windows[k];grab,at1,at2,leave,sy,ty,smark,tmark,first=events[k];cx=g['cx']
 sign=1 if g['sponge']['xy'][1]>0 else -1
 ids=(0,1)if sign>0 else (1,0)
 seq=(first,1-first);sg=[sign,-sign]
 angles=[];ends=[]
 for j,o in enumerate(['sponge','tube']):
  a=g[o]['yaw'];b=(sy,ty)[j]
  possibles=[(a+i*180,b+l*180)for i in (-1,0,1)for l in (-1,0,1)]
  initial,final=min(possibles,key=lambda r:abs(r[0]+90*sg[j])+abs(r[1]+90*sg[j])+.54*abs(r[0]-r[1]))
  angles.append(initial);ends.append(final)
 spos=[g[x]['xy']for x in ('sponge','tube')];z0=[.02,.0193];ow=[.08,.046];cw=[.0698,.0231 if k not in (510,1260,1620,4860,5250,5640,6000,4140,4500) else .0237]
 # Short release drops avoid a rigid palm crossing the thin bin wall.
 height=[g['hz']+.022,.044 if first==1 else g['hz']+.019]
 if k in (6360,6720):height[1]=g['hz']+.018
 if k in (4140,4500,3810):tmark=.036;smark=.028
 if k in (5250,5640,6000,6720):smark=.030;tmark=.048
 if step==1:height=[g['hz']+.025,g['hz']+.019]
 if g.get('roll_deg'):height[0]=g.get('drop_m',.15)
 shift=[.0,.0]
 if k in (2700,3450,3810,4140,4500,4860):shift=[-.008,.013]
 if 'drop_xy' in g:shift[0],smark=g['drop_xy']
 targets=[(cx+shift[0],sign*smark),(cx+shift[1],-sign*tmark)]
 wait=.167
 def pose(j,xy,z,closed=False,final=False):
  angle=(ends if final else angles)[j]
  if j==1 and g.get('axial_m',0):
   xy=np.array(xy)+g['axial_m']*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
  return [*xy,z,angle,(cw if closed else ow)[j]]
 def pair(a):return [a[i]for i in ids]
 home=[pose(j,[spos[j][0],sg[j]*max(.201,abs(spos[j][1])+.019)],.15)for j in range(2)]
 t=B.Timeline(*pair(home),start=start)
 def go(name,n,anchor,p):
  prev=t.key[-1][-1];a=np.array(pair(p))
  distance=np.max(np.linalg.norm(a[:,:3]-prev[:,:3],axis=1))
  dyaw=np.max(abs(a[:,3]-prev[:,3]))
  n=max(n,math.ceil(120*distance),math.ceil(0.81*dyaw))
  if step>=2:n=round(n*1.26)
  if g.get('roll_deg') and name in ('sponge_transfer','sponge_retreat'):n=max(n,50)
  if g.get('roll_deg') and name=='sponge_release':n=8
  t.go(name,n,anchor,*a)
 go('approach',23,grab-8,[pose(0,[spos[0][0],.177],.166),pose(1,spos[1],.119)] if k in (2700,3450) else [pose(j,spos[j],.119)for j in range(2)])
 if k in (2700,3450):
  p=[pose(0,[spos[0][0],.177],.166),pose(1,spos[1],z0[1])]
  go('descend',23,grab-5,p)
  p[1]=pose(1,spos[1],z0[1],True);go('tube_grasp',14,grab-3,p)
  p[1]=pose(1,spos[1],.151,True);go('tube_lift',26,grab-2,p)
  p[1]=pose(1,[spos[1][0],-.189],.149,True);go('clearance',25,grab-1,p)
  p[0]=pose(0,spos[0],.133);go('sponge_approach',23,grab,p)
  p[0]=pose(0,spos[0],z0[0]);go('sponge_descend',28,grab+1,p)
  p[0]=pose(0,spos[0],z0[0],True);go('grasp',14,grab+2,p)
  p[0]=pose(0,spos[0],.143,True);go('lift',26,grab+6,p)
 else:
  go('descend',23,grab-3,[pose(j,spos[j],z0[j])for j in range(2)])
 # Both arms are independently timed. The leading hand closes slightly earlier.
  t.go('preload',6,grab-2,*pair([pose(j,spos[j],z0[j],False)[:-1]+[(ow[j]+cw[j])*.5 if j==first else ow[j]]for j in range(2)]))
  go('grasp',14,grab,[pose(j,spos[j],z0[j],True)for j in range(2)])
  go('lift',25,grab+5,[pose(j,spos[j],.143 if j==first else .135,True)for j in range(2)])
 p=[pose(j,[spos[j][0],sg[j]*max(.174,abs(spos[j][1]))],.145,True)for j in range(2)]
 for i,j in enumerate(seq):
  label=('sponge','tube')[j];anchor=(at1,at2)[i]
  p[j]=pose(j,targets[j],.157 if g.get('roll_deg') else .149,True,True)
  go(label+'_transfer',30,max(t.key[-1][2]+1,anchor-4),p)
  p[j]=pose(j,targets[j],height[j],True,True)
  go(label+'_lower',23,max(t.key[-1][2],anchor-2),p)
  p[j]=pose(j,targets[j],height[j],False,True)
  go(label+'_release',12,anchor,p)
  p[j]=pose(j,targets[j],.195 if g.get('roll_deg') and j==0 else .158,False,True)
  go(label+'_clear',23,min(anchor+2,leave),p)
  p[j]=pose(j,[spos[j][0]*.45+cx*.55,sg[j]*.213],.163,False,True)
  if k==3810 and j==1 and g.get('roll_deg'):
   p[j]=pose(j,[.285,-.274],.126,False,True)
  go(label+'_retreat',28,anchor+3 if i==0 else leave,p)
 go('settle',max(16,end-leave),end,p)
 for idx in range(1,len(t.key)):
  a,b,c,d=t.key[idx];prev=t.key[idx-1]
  t.key[idx]=(a,b,min(c,prev[2]+a-prev[0]),d)
 return t,ids
class Capture:
 def __init__(self,mj,m):
  self.mj=mj;self.peaks={};self.n=0;self.names=[m.geom(i).name for i in range(m.ngeom)]
 def __getattr__(self,key):return getattr(self.mj,key)
 def mj_step(self,m,d):
  self.mj.mj_step(m,d)
  for ct in d.contact:
   if ct.dist<0:
    key=' | '.join(self.names[i] for i in ct.geom)
    if key not in self.peaks or self.peaks[key]['depth_m']<-ct.dist:self.peaks[key]=dict(depth_m=-ct.dist,substep=self.n)
  self.n+=1
def orient(t,k,tilt,phase):
 # A measured exposed backing calls for a roll about the long axis at delivery.
 # Generate independent wrist orientation targets, leaving all Panda joints intact.
 def goal(yaw):
  angle=np.zeros_like(yaw)
  if tilt and np.mean(yaw)<0:
   lo=phase.index('sponge_transfer');hi=phase.index('sponge_lower')-1
   u=np.clip((np.arange(len(yaw))-lo)/(hi-lo),0,1)
   v=np.clip((np.arange(len(yaw))-phase.index('sponge_retreat'))/(phase.index('settle')-phase.index('sponge_retreat')-1),0,1)
   ease=lambda x:x**3*(10-15*x+6*x*x)
   angle=tilt*(ease(u)-ease(v))
  return (Rot.from_euler('z',yaw,degrees=True)*Rot.from_euler('x',180+angle,degrees=True)).as_quat()
 B.goal_quat=goal
def run(k,step=0,tilt=None):
 if tilt is None:tilt={2340:61,3810:62}.get(k,0)
 tic=time.perf_counter();out=LAB/str(k);out.mkdir(exist_ok=True)
 g=params(k);g['roll_deg']=tilt;t,ids=plan(k,g,step);m,mounts=scene(k,g,out)
 phase,src,poses=t.samples();q=[];meta={};obj=['obj_sponge','obj_tube']
 orient(t,k,tilt,phase)
 target={side:[obj[j]]for side,j in zip(B.SIDES,ids)}
 for i,side in enumerate(B.SIDES):
  qi,stats=B.solve(m,side,poses[:,i]);q.append(qi)
  meta[side]=B.kinematics(m,side,poses[:,i],qi,stats,mounts[side])
 mj=B.mj;cap=Capture(mj,m)
 try:
  B.mj=cap
  rows,fr,p,hist=B.simulate(m,phase,src,poses,q,mounts,target,30)
 finally:B.mj=mj
 p.update(all_contact_peaks=cap.peaks,all_contact_peak_m=max(e['depth_m'] for e in cap.peaks.values()))
 for i,row in enumerate(rows):
  for j,side in enumerate(B.SIDES):
   hand=row[side];delta=poses[i,j,4]-poses[max(i-1,0),j,4]
   hand['gripper_cmd']='open' if delta>1e-7 else 'close' if delta<-1e-7 else 'hold' if hand['opposing_contact'] else 'open'
   cam=g['R']@np.array(hand['pos_xyz_world'])+g['t']
   hand.update(pos_xyz_cam=cam,pixel_uv=(g['K']@cam)[:2]/cam[2])
 report=verify(k,m,g,fr,rows,p,hist,phase,meta,ids)
 report['elapsed_s']=time.perf_counter()-tic;report['plan_variant']=step
 for fn,data in [('eef_trajectory',rows),('object_states',fr),('physics',p),('mount',mounts),('waypoints',t.key),('gate',report),('fit',g)]:B.write(out/(fn+'.json'),data)
 np.savez_compressed(out/'state.npz',qpos=np.array([r['qpos']for r in fr]),qvel=np.array([r['qvel']for r in fr]),contact_N=hist,source_frame=src,phase=phase)
 print(k,step,len(fr),[x for x,z in report['checks'].items()if not z],*(np.round(np.r_[x['pos_xyz_world']]*1000).astype(int)for x in fr[-1]['objects'].values()),p['unexpected_pairs'],round(p['all_contact_peak_m']*1000,2),flush=True)
 return report
def verify(k,m,g,fr,rows,p,hist,phase,meta,ids):
 checks={f'{a}_{key}':ok for a,b in meta.items()for key,ok in b['checks'].items()}
 checks.update(collision_free=p['unexpected_robot_contact_count']==p['arm_arm_contacts']==0,pad_overlap=p['max_pad_penetration_m']<.001,above_table=p['minimum_sampled_pad_clearance_m']>.01,substep_depth=p['all_contact_peak_m']<=.003,overlap=p['both_arms_simultaneously_gripping_s']>1,released=hist[-B.SS*12:].max()<.01)
 metrics=dict(max_substep_overlap_m=p['all_contact_peak_m'],overlapping_grasp_s=p['both_arms_simultaneously_gripping_s'],grip_windows=p['grips'])
 for j,name in enumerate(['obj_sponge','obj_tube']):
  arm=ids.index(j);side=B.SIDES[arm];label=name[4:]
  lo=phase.index('lift')-1;hi=phase.index(label+'_release')-1
  minforce=hist[lo*B.SS:hi*B.SS+1,arm,:].min()
  obj=[q['objects'][name]for q in fr]
  xyz=np.array([q['pos_xyz_world']for q in obj]);rot=Rot.from_quat([q['quat_xyzw_world']for q in obj]).as_matrix()
  ext=np.abs(rot)@np.array([.051,.036,.019]) if j==0 else .048*np.abs(rot[:,:,0])+.013*np.sqrt(np.maximum(0,1-rot[:,:,0]**2))
  heights=xyz[:,2]-ext[:,2]
  clear=heights[np.array(phase)==label+'_transfer'].min()-g['hz']
  velocity=max(np.linalg.norm(q['linear_velocity_world_m_s'])for q in obj[-12:]);omega=max(np.linalg.norm(q['angular_velocity_body_rad_s'])for q in obj[-12:])
  rests=all(('obj_bin',name) in q['object_contacts']for q in fr[-12:])
  inner=np.min(np.array([g['hx'],g['hy']])-np.abs(xyz[-12:,:2]-np.array([g['cx'],0]))-ext[-12:,:2],axis=0)
  tilt=np.rad2deg(np.arccos(np.clip(rot[-1,2,2],-1.,1.)))
  margin=ref.soft_finger_margin(m,fr,side,name,lo,hi)if minforce>1 else -1.
  checks[label+'_carry']=minforce>1 and margin>0
  checks[label+'_continuous']=len(p['grips'][side]['opposing_contact_intervals_s'])==1
  checks[label+'_clear']=clear>.01
  checks[label+'_contained']=min(inner)>-.001 and max(heights[-12:])<g['hz'] and rests
  checks[label+'_settled']=velocity<.01 and omega<.1
  checks[label+'_table']=all((name,'table')in q['object_contacts'] for q in fr[1:6])
  checks[label+'_side']=xyz[0,1]*xyz[-1,1]>0
  metrics[name]=dict(loaded_frames_inclusive=[lo,hi],minimum_pad_N=minforce,sampled_wrench_margin=margin,entry_rim_clearance_m=clear,final_xyz_world=xyz[-1],footprint_clearance_xy_m=inner,peak_rest_linear_speed_m_s=velocity,peak_rest_angular_speed_rad_s=omega,top_normal_tilt_deg=tilt,projected_long_axis_yaw_deg=np.rad2deg(np.arctan2(rot[-1,1,0],rot[-1,0,0])))
 return dict(passed=all(checks.values()),checks=checks,metrics=metrics,arms=meta)
if __name__=='__main__':
 for k in (map(int,sys.argv[1:])if len(sys.argv)>1 else windows):
  try:run(k)
  except Exception as e:print(k,'error',str(e).replace('\n',' ')[:180],flush=True)
