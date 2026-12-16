"""Adjust the mounting direction when a close elbow covers most of a camera.
Object coordinates in the source image and the native hand stay fixed.
"""
from copy import deepcopy
import numpy as np
def choose(ans,m,plan):
 from .draw import Renderer
 from plans import registered
 def occupancy(state):
  s,f,q=state[:3]
  cam=Renderer(s,f,registered,240,136)
  blank=np.zeros((136,240,3),np.uint8)
  vals=[]
  for i in np.linspace(0,len(q)-1,9,dtype=int):
   _,mask=cam.paint(s.data(q[i]),i,blank)
   vals.append(float(np.mean(mask==2)))
  return np.array(vals)
 def valid(a):
  p=a[4][0]
  return (p['ik_ok']==p['frames'] and p['native_radius_m'][0]>=.25 and p['native_radius_m'][1]<=.8 and p['native_z_m'][0]>=.01 and p['joint_limits_ok'] and p['arm_contact_frames']==0 and p['max_speed_m_s']<=.6 and p['max_angular_rad_s']<=1.5 and p['max_joint_rad_s']<=2.175)
 g=ans[1].g
 if g['robot']!='dexterous_allegro' or g.get('azimuth')!=0:return ans
 before=occupancy(ans)
 if np.quantile(before,.8)<.76:return ans
 best=ans;score=float(before.mean())
 for degrees in [27,-27,18,-18,39,-39]:
  change=deepcopy(g);change['azimuth']=degrees
  try:candidate=plan(change,m)
  except ValueError:continue
  if not valid(candidate):continue
  visible=occupancy(candidate)
  if visible.mean()<score:
   best=candidate;score=float(visible.mean())
   best[1].g['visibility_search']=dict(original_arm_fraction=float(before.mean()),new_arm_fraction=score,azimuth=degrees,probe_frames=len(before))
   if score<.48:break
 return best
