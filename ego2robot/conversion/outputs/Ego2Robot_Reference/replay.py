"""Standalone solver replay for the two new tasks. No API or original workspace."""
from pathlib import Path
import json,numpy as np
import dual as B
HERE=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def replay(k):
 p=HERE/k
 model=B.mj.MjModel.from_xml_path(str(p/'scene.xml'))
 t=B.Timeline([0]*5,[0]*5)
 t.key=[(i,n,s,np.array(v))for i,n,s,v in load(p/'waypoints.json')]
 ph,src,poses=t.samples()
 def orientation(yaw):
  yaw=np.asarray(yaw)
  if k=='pack':
   a=np.maximum(0,-yaw-52)
   return (B.Rot.from_euler('z',np.maximum(yaw,-52),degrees=True)*B.Rot.from_euler('x',180+a,degrees=True)).as_quat()
  return (B.Rot.from_euler('x',np.where(yaw==0,12.,-12.),degrees=True)*B.Rot.from_euler('z',yaw,degrees=True)*B.Rot.from_euler('x',np.pi)).as_quat()
 B.goal_quat=orientation
 sides=B.SIDES
 targets={'left':['obj_sponge'],'right':['obj_tube']}if k=='pack'else {s:['obj_tray']for s in sides}
 q=[B.solve(model,s,poses[:,i])[0]for i,s in enumerate(sides)]
 rows,frames,phys,hist=B.simulate(model,ph,src,poses,q,load(p/'mount.json'),targets,30)
 delta=np.abs(np.asarray([f['qpos']for f in frames])-np.load(p/'motion.npz')['qpos'])
 print(k,'frames',len(rows),'max absolute qpos difference',delta.max(),'unexpected contacts',phys['unexpected_robot_contact_count'])
 assert delta.max()<1e-6 and phys['unexpected_robot_contact_count']==0
if __name__=='__main__':
 for case in ['pack','return']:replay(case)
