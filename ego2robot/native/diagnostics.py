"""Object-state diagnostics computed on stored world trajectories. No fitted success score."""
from env8 import *
from scipy.spatial.transform import Rotation
from scipy.signal import find_peaks
from render import csvdump
def stats(k):
 data=OUT/'episodes'/k
 m=np.load(data/'objects.npz');q=np.load(data/'replay.npz')
 x=m['world_xyz'];a=m['arm_contact_request'];t=m['t_s']
 R=Rotation.from_quat(m['world_quat_xyzw'][:,0]).as_matrix()
 z=np.rad2deg(np.arccos(np.clip(R[:,2,2],-1,1)))
 p=x[:,0]
 d=read(data/'task_analysis.json')
 start=[int(sum(np.diff(np.pad((y>.86).astype(int),(1,0)))==1))for y in a.T]
 summary=dict(episode=k,title=d['title'],body_count=x.shape[1],events_per_arm=start,primary_excursion_xyz_m=np.ptp(p,axis=0),primary_path_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),local_z_tilt_range_deg=[z.min(),z.max()],anchor='model contact point or body origin, as defined in scene_plan.json')
 if k.startswith('hoyer_pick'):
  out=np.linalg.norm(x[-1,:2]-x[0,:2],axis=1)*1000
  summary.update(final_item_displacement_mm=out,closest_xy_to_bin_mm=1000*np.linalg.norm(x[:,:2,:2]-x[:,2:3,:2],axis=2).min(0))
 if k.startswith('hoyer_reorient'):
  summary.update(closest_xy_to_basket_mm=1000.*np.linalg.norm(x[:,0,:2]-x[:,1,:2],axis=1).min(),bottle_angle_deg=[z[0],z.max(),z[-1]])
 if k in ('v6_open_drawer','galafinger_03-00000'):
  shift=p[-1]-p[0];axis=shift/np.linalg.norm(shift)
  summary.update(rail_motion_mm=1000*np.linalg.norm(shift),rail_max_lateral_residual_mm=1000*np.linalg.norm(np.cross(p-p[0],axis),axis=1).max())
  if k=='v6_open_drawer':summary['cube_relative_to_drawer_m']=(x[-1,2]-p[-1])@R[-1]
 if k=='humyn_terminal-00150':summary['final_insert_spacing_mm']=1000*np.linalg.norm(x[-1,2]-p[-1])
 if k in ('gridai_06-02220','gridai_02-06750','v6_whisk_batter','gridai_04-00720','axon_05-00090'):
  path=p[:,:2]-q['base'][:,:2]
  U,S,V=np.linalg.svd(path-path.mean(0),full_matrices=False)
  v=U[:,0]*S[0]
  summary['stroke_extrema_with_15mm_prominence']=sum(len(find_peaks(c*v,prominence=.015)[0])for c in [-1,1])
 if k=='humyn_af7435b8-00240':summary['modeled_ice_pieces']=x.shape[1]-4
 return summary
if __name__=='__main__':write(OUT/'object_diagnostics.json',[stats(k)for k in CASES])
