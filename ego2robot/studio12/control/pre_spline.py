"""Recover the original pre-spline IK knots from the archived contact waypoints.

Prescribed joint positions saved at integration timestamps are extremely close
to the knots. Re-fitting a cubic through already resampled positions can still
change contact outcomes after release. Always reconstruct knots first.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'legacy_controls'))
import dual_control as B
def recover(s,folder):
 tl=B.Timeline(None,None);tl.key=[(a,b,c,np.array(x))for a,b,c,x in json.loads((folder/'waypoints.json').read_text())]
 phase,src,poses=tl.samples()
 assert np.array_equal(s.ph,phase)
 assert np.array_equal(poses[:,:,4],s.w)
 tilt={'hoyer_pick-02340':61,'hoyer_pick-03810':62}.get(s.k,0)
 def orientation(yaw):
  angle=np.zeros_like(yaw)
  if tilt and np.mean(yaw)<0:
   lo=phase.index('sponge_transfer');hi=phase.index('sponge_lower')-1
   u=np.clip((np.arange(len(yaw))-lo)/(hi-lo),0,1)
   v=np.clip((np.arange(len(yaw))-phase.index('sponge_retreat'))/(phase.index('settle')-phase.index('sponge_retreat')-1),0,1)
   ease=lambda x:x**3*(10-15*x+6*x*x)
   angle=tilt*(ease(u)-ease(v))
  return (Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_euler('x',180+angle,degrees=True)).as_quat()
 orient=B.goal_quat
 try:
  B.goal_quat=orientation
  corrected=np.column_stack([B.solve(s.m,side,poses[:,j])[0]for j,side in enumerate(B.SIDES)])
 finally:B.goal_quat=orient
 assert abs(corrected-s.q).max()<1.e-9
 s.q=corrected;s.cmd=s.paths(s.q)
