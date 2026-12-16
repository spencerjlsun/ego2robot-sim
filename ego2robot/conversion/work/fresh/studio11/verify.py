"""Run against the extracted motion bundle. Requires numpy, scipy, mujoco."""
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def compare(x,y):assert np.allclose(x,y,atol=1e-8,rtol=1e-8)
def check_success(p,z):
 v=read(p/'validation.json');g=read(p/'gate.json')
 assert v['passed'] and all(v['checks'].values()) and g['passed'] and all(g['checks'].values())
 k=p.name;names=v['objects'];obj=z['objects_xyz_world_m']
 def xyz(s):return obj[:,names.index(s)]
 if (p/'substeps.json').exists():
  rec=read(p/'substeps.json');assert rec['passed']and rec['steps']==(v['frames']-1)*(960//v['hz'])+1
 if k in ('redcap','tallcap'):
  x=xyz('obj_cap');return x[-1,2]-x[0,2]>.04 and read(p/'dynamics.json')['outcome']['success']
 if k=='polish':
  d=read(p/'dynamics.json');return len(d['passes'])==2 and all(x['min_normal_N']>0 and x['travel_m']>.6 and x['missing_contact']==0 for x in d['passes'])
 if k=='erase':return z['tool_board_contact'].any() and z['board_normal_N'].max()>0
 if k=='drawer':return abs(np.linalg.norm(np.diff(xyz('drawer')[[0,-1]],axis=0))-.107)<.003 and read(p/'reference_validation.json')['outcome']['checks']['cube_supported']
 if k=='fruit':return np.linalg.norm(np.diff(xyz('fruit')[[0,-1]],axis=0))>.04 and read(p/'reference_validation.json')['passed']
 if k in ('batter_in','batter_out','eggs'):
  x=g['metrics']['opposite_neighbors_initial_final'];return x[1]-x[0]>.15 and z['tool_load_N'].max()>0 and (k!='batter_out'or z['tip_xyz_base'][-1,2]>.073)
 if 'reorient' in k:
  q=z['objects_quat_xyzw_world'][-1,0];return Rotation.from_quat(q).as_matrix()[2,2]>.99 and np.linalg.norm(xyz('obj_bottle')[-1,:2]-[.53,0])<.12 and not z['contact_flag'][-1].any() and z['bilateral_contact'].any()
 if 'tray'in k or k=='return':
  x=xyz('obj_tray');return np.max(x[:,2])-np.min(x[:,2])>.04 and z['bilateral_contact'].all(1).any()and not z['contact_flag'][-1].any()and all(np.linalg.norm(xyz(s)[-1,:2]-x[-1,:2])<.15 for s in ('obj_sponge','obj_tube'))
 if 'pick'in k or k=='pack':
  return z['bilateral_contact'].all(1).any() and not z['contact_flag'][-1].any() and all(np.linalg.norm(xyz(s)[-1,:2]-xyz('obj_bin')[-1,:2])<.135 and xyz(s)[-1,2]<.1 for s in ('obj_sponge','obj_tube'))
 raise ValueError(k)
def check(p,media=False):
 v=read(p/'task_analysis.json');hz=v['hz'];n=v['frames'];arms=v['arms'];a=len(arms);k=p.name
 z=dict(np.load(p/'motion.npz',allow_pickle=False))
 assert all(np.isfinite(x).all()for x in z.values()if x.dtype.kind=='f')
 assert np.array_equal(np.arange(n),z['frame_idx']) and np.all(np.diff(z['source_frame_idx'])>=0)
 assert (int(z['source_frame_idx'][0]),int(z['source_frame_idx'][-1]))==(v['first'],v['last'])
 compare(z['timestamp_s'],np.arange(n)/hz)
 assert check_success(p,z),k
 camera=read(p/'camera.json');R=np.asarray(camera['R_world_to_camera']);t=np.asarray(camera['t_world_to_camera_m']).reshape(3)
 m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m);names=[''if arm=='arm'else arm+'_'for arm in arms]
 sites=[m.site(x+'tcp').id for x in names];objs=[m.body(x).id for x in v['objects']]
 joint=np.array([[m.joint(x+'joint'+str(i)).id for i in range(1,8)]for x in names]);lo,hi=np.moveaxis(m.jnt_range[joint],2,0)
 j=z['qpos'][:,m.jnt_qposadr[joint]];compare(j,z['joints_rad']);assert np.all(j<=hi) and np.all(j>=lo)
 vel=z['qvel'][:,m.jnt_dofadr[joint]];compare(vel,z['joint_velocity_rad_s'])
 peak=np.maximum(abs(vel).max(axis=(0,1)),abs(np.diff(j,axis=0)).max(axis=(0,1))*hz)
 assert (peak<=[2.175]*4+[2.61]*3).all()
 xyz=np.zeros((n,a,3));ori=np.zeros((n,a,3,3));targets=np.zeros((n,len(objs),3));oq=np.zeros((n,len(objs),4))
 for i,q in enumerate(z['qpos']):
  d.qpos[:]=q;d.qvel[:]=z['qvel'][i];mj.mj_forward(m,d)
  xyz[i]=d.site_xpos[sites];ori[i]=d.site_xmat[sites].reshape(a,3,3);targets[i]=d.xpos[objs];oq[i]=d.xquat[objs]
 compare(targets,z['objects_xyz_world_m']);compare(np.roll(oq,-1,axis=-1),z['objects_quat_xyzw_world'])
 compare(xyz,z['eef_xyz_world_m']);compare(ori,Rotation.from_quat(z['eef_quat_xyzw_world'].reshape(-1,4)).as_matrix().reshape(n,a,3,3))
 cam=xyz@R.T+t;uv=cam@np.array(camera['K']).T;compare(cam,z['eef_xyz_cam_m']);compare(uv[:,:,:2]/uv[:,:,2:],z['eef_uv_px'])
 u=z['eef_quat_xyzw_base'];pos=z['eef_xyz_base_m'];rad=np.linalg.norm(pos,axis=2)
 for b,arm in enumerate(arms):
  base=d.body(names[b]+'link0');r=base.xmat.reshape(3,3)
  compare(np.einsum("ij,jk->ik",xyz[:,b]-base.xpos,r),pos[:,b]);compare(np.einsum("ij,njk->nik",r.T,ori[:,b]),Rotation.from_quat(u[:,b]).as_matrix())
 compare(np.linalg.norm(u,axis=2),np.ones((n,a)))
 speed=np.linalg.norm(np.diff(pos,axis=0),axis=2).max()*hz
 omega=2*hz*np.arccos(np.clip(np.abs((u[1:]*u[:-1]).sum(2)),0,1)).max()
 assert speed<=.6 and omega<=1.5 and rad.min()>=.25 and rad.max()<=.80 and pos[:,:,2].min()>=.01
 assert z['gripper_setpoint_m'].max()<=.08000001 and z['gripper_width_m'].max()<.08001
 frames=read(p/'eef_trajectory.json');assert len(frames)==n
 with (p/'eef_trajectory.csv').open()as f:
  it=csv.DictReader(f)
  for i,r in enumerate(frames):
   assert r['frame_idx']==i and r['source_frame_idx']==z['source_frame_idx'][i] and r['phase']==z['phase'][i]
   for h,arm in enumerate(arms):
    line=next(it);assert int(line['frame_idx'])==i and line['arm']==arm and int(line['source_frame_idx'])==r['source_frame_idx']
    x=r if a==1 else r[arm]
    for key,name in [('pos_xyz_base','eef_xyz_base_m'),('quat_xyzw_base','eef_quat_xyzw_base'),('pos_xyz_cam','eef_xyz_cam_m'),('joint_positions_rad','joints_rad')]:
     assert json.loads(line[key])==x[key]==z[name][i,h].tolist()
    assert x['contact_flag']==z['contact_flag'][i,h]
  assert next(it,None)is None
 test=read(p/'video_check.json')
 assert test['frames_read']==test['paired_count']==n and test['source_vs_synced_max_8bit']<3
 if media:
  import cv2 as cv
  for name in ['human','robot_reconstructed','comparison_orig_vs_robot']:
   f=cv.VideoCapture(str(p/(name+'.mp4')),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]);count=0
   assert abs(f.get(5)-hz)<.001
   while f.grab():count+=1
   f.release();assert count==n
 chk=read(p/'validation.json')
 assert chk['max_overlap_mm']<=3
 return dict(id=k,frames=n,hz=hz,arms=a,arm_samples=a*n,max_linear_m_s=float(speed),max_angular_rad_s=float(omega),max_joint_rad_s=float(peak.max()),max_overlap_mm=float(chk['max_overlap_mm']),min_radius_m=float(rad.min()),max_radius_m=float(rad.max()),min_height_m=float(pos[:,:,2].min()),max_width_m=float(z['gripper_width_m'].max()),max_command_m=float(z['gripper_setpoint_m'].max()),source_readback_peak=test['source_vs_synced_max_8bit'],joint_hash=hashlib.sha256(j.tobytes()).hexdigest(),passed=True)
if __name__=='__main__':
 entries=[root/o['id']for o in read(root/'manifest.json')['tasks']] if (root/'manifest.json').exists()else sorted(t.parent for t in root.glob('*/task_analysis.json'))
 assert entries
 out=[]
 for p in entries:
  try:out.append(check(p,'--media'in sys.argv))
  except Exception as e:
   import traceback
   print('FAILED',p.name,flush=True);traceback.print_exc()
 assert len(out)==len(entries)
 assert len({t['joint_hash']for t in out})==len(entries)
 (root/'verification.json').write_text(json.dumps(out,indent=2))
 with (root/'checks.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
 print('Verified',len(out),'trajectories,',sum(v['frames']for v in out),'frames,',sum(v['arm_samples']for v in out),'arm samples.')
