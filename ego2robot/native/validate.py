"""Independent readback of exported MuJoCo, motion records, and video streams."""
from env8 import *
from agent.fit import B,compose_scene,REGISTRY
from agent.timeline import velocity
from render import csvdump
from scipy.spatial.transform import Rotation
import hashlib,csv,mujoco,time
from concurrent.futures import ProcessPoolExecutor
def check_success(state):
 return bool(state['registered_model'] and state['all_videos_aligned'] and state['max_linear_m_s']<=.60 and state['max_angular_rad_s']<=1.50 and state['max_arm_joint_rad_s']<=2.175 and state['radius_min_m']>=.25 and state['radius_max_m']<=.80 and state['z_min_m']>=.01 and state['ik_rate']==1 and state['limit_violations']==0 and state['penetration_frames']==0)
def validate(k):
 root=OUT/'episodes'/k
 meta=read(root/'task_analysis.json');p=read(root/'validation.json');g=read(root/'scene_plan.json');trk=read(root/'eef_trajectory.json')
 arrays=np.load(root/'replay.npz');q=arrays['qpos'];n=len(q);a=p['arms'];r=CASES[k]['robot']
 assert len(trk)==n*a and p['frames']==n and meta['native_only'] and meta['robot']==r==g['robot']
 with (root/'eef_trajectory.csv').open()as h:csvdata=list(csv.DictReader(h))
 assert len(csvdata)==n*a
 cfg={'base_mounts':meta['mounts'],'precision_tool':'jaw','table':not REGISTRY[r].mobile,'table_pos':(.47,0,-.036),'table_size':(.76,.82,.036)}
 s=compose_scene(r,cfg)
 assert s.model.nq==q.shape[1] and [s.model.joint(i).name for i in range(s.model.njnt)]==meta['qpos_names']
 assert list(s.sites)==meta['eef_sites']
 assert all('adapter' not in s.model.body(i).name for i in range(s.model.nbody))
 pos=np.empty((n,a,3));rot=np.empty((n,a,3,3));inter=set();depth=0.
 for i,u in enumerate(q):
  d=s.data(u)
  for j,site in enumerate(s.sites):pos[i,j]=d.site(site).xpos;rot[i,j]=d.site(site).xmat.reshape(3,3)
  for c in d.contact:
   names=[s.model.body(int(s.model.geom_bodyid[x])).name for x in c.geom]
   if all(k.startswith('arm')for k in names) or ('world'in names and any(k.startswith('arm')for k in names)):
    depth=min(depth,float(c.dist))
    if c.dist<-.001:inter.add(i)
 shift=np.pad(arrays['base'][:,:2],((0,0),(0,1)));heading=Rotation.from_euler('z',arrays['base'][:,2]).as_matrix()
 local=(pos-shift[:,None,:])@heading
 R=heading.transpose(0,2,1)[:,None]@rot
 fps=p['fps'];assert fps==20
 def col(k):return np.array([row[k]for row in trk]).reshape(n,a,-1)
 assert np.allclose(local,col('pos_xyz_base'),atol=2.e-7)
 assert np.allclose(local.reshape(-1,3),np.array([json.loads(row['pos_xyz_base'])for row in csvdata]))
 assert np.allclose(col('pos_xyz_cam'),(local-meta['eye'])@np.array(meta['world_to_camera_rotation']).T)
 assert np.allclose(col('timestamp_s')[:,:,0],np.arange(n)[:,None]/fps)
 assert np.allclose(np.linalg.norm(col('quat_xyzw_base'),axis=2),1.,atol=1.e-7)
 assert np.allclose(R,Rotation.from_quat(col('quat_xyzw_base').reshape(-1,4)).as_matrix().reshape(n,a,3,3),atol=1.e-7)
 assert np.allclose(col('source_frame_idx')[:,:,0],np.rint(arrays['source_frame'][:,None]))
 assert np.all(np.diff(arrays['source_frame'])>0)
 assert np.allclose(arrays['source_frame'][[0,-1]],meta['source_interval'])
 assert abs(arrays['time_s']-np.arange(n)/fps).max()<1.e-7
 err=np.linalg.norm(local-arrays['tcp_target'],axis=2).max(1)
 theta=Rotation.from_matrix((R.transpose(0,1,3,2)@arrays['tcp_rotation']).reshape(-1,3,3)).magnitude().reshape(n,a).max(1)
 prop=((err<=.001)&(theta<=.01)).mean()
 rad=np.linalg.norm(local-np.array(meta['mounts'])[None],axis=2)
 joint=q[:,s.indices(sum(s.arms,[]))]
 limits=s.model.jnt_range[s.model.jnt_limited.astype(bool)];bounded=q[:,s.model.jnt_qposadr[s.model.jnt_limited.astype(bool)]]
 bad=((bounded<limits[:,0]-1.e-8)|(bounded>limits[:,1]+1.e-8)).sum()
 speeds=np.maximum(velocity(local,R,joint),velocity(pos,rot,joint))
 videos=[];frames=[];errs=[]
 for file in ['human','robot_reconstructed','wide','comparison_orig_vs_robot']:
  v=cv.VideoCapture(str(root/(file+'.mp4')));assert abs(v.get(5)-fps)<1.e-5
  count=0
  while True:
   ok,frame=v.read()
   if not ok:break
   if count in [0,n//2,n-1]:
    if file=='human':frames.append(frame)
    if file=='comparison_orig_vs_robot':
     x=frames.pop(0);errs.append(float(cv.absdiff(frame[:x.shape[0],:x.shape[1]],x).mean()))
   count+=1
  v.release();videos.append(count)
 assert max(errs)<4
 v=CASES[k]
 results=dict(episode=k,title=meta['title'],robot=r,registered_model=True,source_start=meta['source_interval'][0],source_end=meta['source_interval'][1],source_fps=meta['source_fps'],frames=n,fps=fps,arms=a,ik_rate=prop,ik_error_mm=float(err.max()*1000),ik_error_rad=float(theta.max()),max_linear_m_s=speeds[0].max(),max_angular_rad_s=speeds[1].max(),max_arm_joint_rad_s=speeds[2].max(),radius_min_m=rad.min(),radius_max_m=rad.max(),z_min_m=(local[:,:,2]-np.asarray(meta['mounts'])[:,2]).min(),limit_violations=int(bad),penetration_frames=len(inter),max_native_overlap_mm=abs(depth)*1000,all_videos_aligned=bool(videos==[n]*4),decoded_frames=sum(videos),mean_unmasked_plate_fraction=p['unmasked_plate_fraction'],mean_robot_fraction=p['robot_fraction'],base_path_m=p['base_path_m'],wall_s=p['wall_s'],api_tokens=0,api_usd=0)
 results['motion_check']=check_success(results)
 print(k,results['motion_check'],n,round(float(err.max()*1000),3),inter,flush=True)
 return results
if __name__=='__main__':
 t=time.time()
 with ProcessPoolExecutor(3) as pool:results=list(pool.map(validate,CASES))
 csvdump(OUT/'validation.csv',results)
 files=list(OUT.glob('run_*.json'))
 logs=[read(f)for f in files];starts=[a['start_unix']for a in logs];ends=[a['start_unix']+a['wall_s']for a in logs]
 intervals=sorted(zip(starts,ends));active=0;last=-np.inf
 for a,b in intervals:active+=max(0,b-max(last,a));last=max(last,b)
 summary=dict(protocol='Actual joint vectors loaded into fresh MuJoCo model. Evaluate both common-base and world velocities. Contact tests cover arm pairs, self and table with 1 mm threshold. Objects are scripted. All rates describe motion only.',episodes=len(results),passed=sum(int(r['motion_check'])for r in results),frames=sum(r['frames']for r in results),arm_samples=sum(r['frames']*r['arms']for r in results),decoded_frames=sum(r['decoded_frames']for r in results),decoded_videos=len(results)*4,fps=20,ik_rate_min=min(r['ik_rate']for r in results),native_first_to_last_render_s=max(ends)-min(starts),native_render_batch_union_s=active,episode_worker_s=sum(r['wall_s']for r in results),extra_conversion_api_tokens=0,extra_conversion_api_usd=0,validation_runtime_s=time.time()-t)
 for key in ['max_linear_m_s','max_angular_rad_s','max_arm_joint_rad_s','radius_max_m','ik_error_mm','ik_error_rad','max_native_overlap_mm']:summary[key]=float(max(r[key] for r in results))
 for key in ['z_min_m','radius_min_m']:summary[key]=float(min(r[key]for r in results))
 write(OUT/'verification.json',summary)
 print(summary)
