"""Read-only across all episode archives. Summarize independent geometry and alignment checks."""
from bottle_run import *
import hashlib

def report():
 results={};identities=set()
 for i,clip in enumerate(files):
  p=target(i)
  if not (p/'summary.json').exists():continue
  g=read(p/'gate.json');a=read(p/'summary.json');c=read(p/'camera.json')
  assert g['passed'] and all(g['checks'].values())
  rows=read(p/'eef_trajectory.json');state=np.load(p/'state.npz')
  q=state['qpos'];l=len(q);f=state['contact_N'];gg=g['metrics']
  sha=hashlib.sha256(q[:,:7].copy().tobytes()).hexdigest()
  assert sha not in identities
  identities.add(sha)
  grip=np.array([r['arm']['opposing_contact']for r in rows])
  src=np.array([r['source_frame_idx'] for r in rows])
  assert np.array_equal(f[::32].min(1)>.01,grip)
  dense_grip=np.flatnonzero(f.min(1)>.01)
  a0,b0=dense_grip[[0,-1]]
  pad_gaps=int(b0-a0+1-len(dense_grip))
  xyz=np.array([r['arm']['pos_xyz_world']for r in rows])
  wrist=Rot.from_quat([r['arm']['quat_xyzw_world']for r in rows])
  U=Rot.from_quat(np.roll(q[:,12:],-1,axis=1))
  axis=U.apply([0,0,1])
  rel=wrist.inv().apply(q[:,9:12]-xyz)[grip]
  slip=np.linalg.norm(rel-rel[0],axis=1).max()
  local=U.apply([0,0,.098 if i>=8 else .146])+q[:,9:12]
  grip_xyz=wrist.inv().apply(local-xyz)[grip]
  center_slip=np.linalg.norm(grip_xyz-grip_xyz[0],axis=1).max()
  turns=(wrist.inv()*U)[grip];turn=np.rad2deg((turns[0].inv()*turns).magnitude().max())
  wall=read(p/'frame_metrics.json')
  anchors=np.reshape(observations[i],(-1,2))[-2:]
  k,M,t,uv,pr,ag=fit(i)
  estimated=uv([q[0,9:12],q[0,9:12]+axis[0]*(.147 if i>=8 else L)])
  z=np.linalg.norm(anchors-estimated,axis=1)
  progress=np.rad2deg(np.arccos(np.clip(axis[-1]@axis[0],-1,1)))
  flags=dict(continuous_during_carry=bool(pad_gaps==0),
             upright=bool(axis[-1,2]>.999),axis_change=bool(abs(progress-(90 if i>=8 else 0))<1),
             contact_slip=bool(slip<.003),contact_depth=bool(gg['max_substep_overlap_m']<=.003))
  results[clip.stem]=dict(window=[int(src[0]),int(src[-1])],sha256_arm_motion=sha,frames=l,physics_samples=len(f),
    mode='quarter_turn' if i>=8 else 'upright_transfer',axis_change_deg=progress,position_drift_at_base_mm=slip*1000,position_drift_at_grasp_mm=center_slip*1000,
    relative_rotation_deg=turn,bilateral_substeps=[a0,b0],bilateral_gap_substeps=pad_gaps,source_anchor_error_px=z,source_video_max_mae=gg['max_source_frame_mae'],
    source_reference_frame=c['reference'],wall_donor_frame=c['wall_donor'],vertical_reframing_px=c['vertical_reframing_px'],
    peak_contact_overlap_mm=gg['max_substep_overlap_m']*1000,visible_fraction=gg['bottle_visible_fraction'],mean_photo_fraction=c['photographic_coverage'],
    peak_linear_m_s=gg['max_linear_m_s'],peak_angular_rad_s=gg['max_angular_rad_s'],peak_joint_rad_s=gg['max_joint_rad_s'],runtime_s=a['elapsed_s'],checks=flags)
 values=list(results.values())
 maximum={key:max(v[key]for v in values) for key in ['position_drift_at_base_mm','position_drift_at_grasp_mm','relative_rotation_deg','peak_contact_overlap_mm','source_video_max_mae','peak_linear_m_s','peak_angular_rad_s','peak_joint_rad_s']}
 aggregate=dict(accepted=len(values),distinct_arm_trajectories=len(identities),frames=sum(v['frames']for v in values),physics_samples=sum(v['physics_samples']for v in values),
   summed_processing_s=sum(v['runtime_s']for v in values),minimum_visible_fraction=min(v['visible_fraction']for v in values),
   mean_photographic_fraction=np.mean([v['mean_photo_fraction']for v in values]),mean_initial_anchor_discrepancy_px=np.mean([v['source_anchor_error_px']for v in values]),
   max_initial_anchor_discrepancy_px=np.max([v['source_anchor_error_px']for v in values]),sum_bilateral_gap_substeps=sum(v['bilateral_gap_substeps']for v in values),maximum=maximum)
 write(P/'report.json',dict(aggregate=aggregate,episodes=results,protocol=dict(
  label_texture='hoyer_reorient-03060 frame 40, extracted from the same bottle at x=518..597, y=316..345.',
  background='First frame of each selected window. A strip of the wall from the same recording fills the upward crop. A local color fit removes the moving bottle and its shadow.',
  body='Estimated empty rigid 32 g clear PET bottle. Free rigid body, no motion constraint. Finger servos use 14 N saturation. Only the seven arm joints use prescribed position, velocity, acceleration compensation and passive-force compensation.',
  basket='A fixed contact floor and four walls align to the photographed basket. The original perforated surface remains as imagery.',
  visibility='Fraction of captured frames with at least 200 visible pixels belonging to the bottle, cap or neck.',
  clocks='Temporary simulation plus rendering durations are summed across episodes and exclude external inference. Parallel wall time is shorter.')))
 print(json.dumps(aggregate,default=float,indent=2))
if __name__=='__main__':report()
