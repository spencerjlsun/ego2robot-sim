"""Replan a two-arm round trip from one continuous source interval."""
from observations import A,E,source,Path,sys,json,time,np,cv
D=A/'expansion/09_dual'
sys.path.insert(0,str(D))
import tasks as T, dual as B
from run import contact_hulls
O=E/'round_trip'
O.mkdir(exist_ok=True)
def plan(x=.338,y=.085,grasp=.0016,openw=.016,home=.57,side=.096,low=.034):
 data=json.loads((E/'instructions/return.json').read_text())
 program=data['command']
 assert program['policy']=='round_trip'
 keys=[data['frame_indices'][g['cell']] for g in program['events']]
 assert len(keys)>=5 and keys[0]==40 and keys[-1]==187
 # Use the second event on the table for the regrasp. Both temporal anchors
 # are measured on the input, never on the simulator's clock.
 contact=keys[3];table=keys[2]
 def pose(x,y,z,g=openw,gap=side):return [[x+.052,y+gap,z,0,g],[x-.049,y-gap,z,180,g]]
 t=B.Timeline(*pose(.37,0,.162,gap=.205),start=keys[0])
 t.go('approach',35,54,*pose(home,0,.15))
 t.go('descend',25,58,*pose(home,0,low+.006))
 t.go('grasp',14,66,*pose(home,0,low+.006,grasp))
 t.go('lift',26,73,*pose(home,0,.157,grasp))
 t.go('transfer',40,80,*pose(x,y,.157,grasp))
 t.go('lower',26,86,*pose(x,y,low-.0017,grasp))
 t.go('release',14,92,*pose(x,y,low-.0017))
 t.go('withdraw',23,table-6,*pose(x,y,.139))
 t.go('separate',19,111,*pose(x,y,.146,gap=.18))
 t.go('pre_grasp',19,121,*pose(x,y,.139))
 t.go('descend_again',23,contact,*pose(x,y,low))
 t.go('regrasp',14,134,*pose(x,y,low,grasp))
 t.go('lift_again',26,138,*pose(x,y,.157,grasp))
 t.go('return',40,147,*pose(home,0,.157,grasp))
 t.go('seat',26,160,*pose(home,0,low+.0043,grasp))
 t.go('release_again',14,168,*pose(home,0,low+.0043))
 t.go('rise',25,174,*pose(home,0,.15))
 t.go('retreat',35,keys[-1],*pose(.37,0,.162,gap=.205))
 return t
def model():
 mounts=T.mounts(.32,.56)
 r=B.two_arms(mounts)
 r.find('compiler').set('meshdir',str((D.parent/'panda/model/assets').resolve()))
 w=r.find('worldbody')
 T.tray_objects(w,[.57,0,.006])
 for g in w.findall("body[@name='obj_tray']/geom"):
  if g.get('name','').startswith('ear_'):w.find("body[@name='obj_tray']").remove(g)
 w.find("body[@name='obj_sponge']").set('pos','.57 -.018 .031')
 w.find("body[@name='obj_tube']").set('pos','.556 .052 .025')
 basket=w.find("body[@name='obj_basket']")
 w.remove(basket);T.crate(w,(.57,0,0),height=.090)
 B.ET.indent(r)
 B.ET.ElementTree(r).write(O/'scene.xml',encoding='unicode')
 return B.mj.MjModel.from_xml_path(str(O/'scene.xml')),mounts
def grasp_orientation(yaw):
 # Tilt each wrist inwards so the outside of the palm clears the original basket rim.
 tilt=np.where(np.asarray(yaw)==0,12.,-12.)
 return (B.Rot.from_euler('x',tilt,degrees=True)*B.Rot.from_euler('z',yaw,degrees=True)*B.Rot.from_euler('x',np.pi)).as_quat()
B.goal_quat=grasp_orientation
def compute():
 started=time.perf_counter()
 m,mounts=model()
 t=plan()
 phase,src,poses=t.samples()
 q=[];meta={}
 for i,side in enumerate(B.SIDES):
  qi,stats=B.solve(m,side,poses[:,i]);q.append(qi)
  meta[side]=B.kinematics(m,side,poses[:,i],qi,stats,mounts[side])
  print(side,meta[side]['checks'],meta[side]['max_joint_rad_s'],flush=True)
 ready=time.perf_counter()
 rows,frames,phys,hist=B.simulate(m,phase,src,poses,q,mounts,{s:['obj_tray'] for s in B.SIDES},30)
 print('physics',phys['unexpected_pairs'],phys['max_pad_penetration_m'],flush=True)
 for i,name,anchor,p in t.key:
  print(i,name,anchor,np.round(frames[i]['objects']['obj_tray']['pos_xyz_world'],4),frames[i]['object_contacts'][-1:],hist[i*32].min().round(3))
 B.write(O/'eef_trajectory.json',rows);B.write(O/'object_states.json',frames);B.write(O/'mount.json',mounts)
 B.write(O/'physics.json',phys);B.write(O/'waypoints.json',t.key)
 np.savez_compressed(O/'state.npz',qpos=np.array([f['qpos'] for f in frames]),qvel=np.array([f['qvel'] for f in frames]),contact_N=hist)
 print('seconds',time.perf_counter()-started)
 return m,rows,frames,phys,hist,meta,phase,ready,started
if __name__=='__main__':compute()
