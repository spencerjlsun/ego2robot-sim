"""Reconstitute all script-controlled object tracks at the actual frame clock."""
from env8 import *
from agent.fit import SceneFit,angles
from render import quat
from scipy.spatial.transform import Rotation
from importlib import import_module
def objects(k):
 root=OUT/'episodes'/k;motion=np.load(root/'replay.npz')
 t=read(root/'task_analysis.json');g=read(root/'scene_plan.json')
 module=import_module(g['native_module'].replace('native_',''))
 tr=read(root/'motion_correction_log.json');choice=tr['mount_candidates'][tr['choice']]
 h,w=cv.imread(str(root/'reference.jpg')).shape[:2]
 f=SceneFit(g,dict(height=h,width=w,fps=t['source_fps']),motion['source_frame'],choice['reach'],choice['lateral'],choice['scale'])
 p,mats,vis=[],[],[]
 for j,entry in enumerate([None]+list(g.get('fixtures',[]))):
  u,R=f.object(entry)
  if j==0:
   assert np.allclose(u,motion['object_xyz']) and np.allclose(R,motion['object_rotation'])
  if j and entry.get('fixed_world',False):world=u;axis=R
  else:world=np.einsum('nij,nj->ni',f.brot,u)+f.shift;axis=f.brot@R
  active=np.ones(len(u),dtype=bool)
  if j and hasattr(module,'fixture_parts'):active=np.array([module.fixture_parts(k,g,int(round(x)),entry)!=[] for x in f.X])
  p.append(world);mats.append(axis);vis.append(active)
 np.savez_compressed(root/'objects.npz',t_s=motion['time_s'],source_frame=motion['source_frame'],world_xyz=np.stack(p,1),world_quat_xyzw=quat(np.stack(mats,1)),geometry_active=np.stack(vis,1),arm_contact_request=f.closures,world_camera_xyz=f.shift+f.brot@f.eye,world_to_camera=f.V@f.brot.transpose(0,2,1))
 return dict(episode=k,transforms=len(p),total_frames=len(f.X),moving_fixture_tracks=sum('keys'in obj for obj in g.get('fixtures',[])))
if __name__=='__main__':
 write(OUT/'object_index.json',dict(layout='Frame-major. Object 0 is the primary body in scene_plan.json, body j+1 is fixtures[j]. Local meshes can also deform depending on the source frame. Visibility flags denote geometric presence before depth testing. The closing request is a normalized contact cue.',cases=[objects(k)for k in CASES]))
