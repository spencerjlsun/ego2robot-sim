"""Isolate the effect of wrist interpolation on a two-arm rim pinch.

No writes to the generated episodes. Hold the exact same camera, free loads,
Panda models, waypoints, timing, nominal gripping force and contact tolerances.
The comparison arm changes only how the TCP positions interpolate during
the turns between lift and set-down and back.
"""
from tray_model import *
def evaluate():
 t0=time.perf_counter()
 rows=[]
 for k in CASES:
  p=OUT/('hoyer_tray-'+k)
  plan=json.loads((p/'plan.json').read_text())
  reference=json.loads((p/'gate.json').read_text())
  if not reference['passed']:raise RuntimeError('check accepted episode '+k)
  trial=test(k,*plan['settings'],save=False,rigid=False)
  a,b,c=plan['poses']
  angle=abs(a[2]-b[2])
  if plan['trip']:angle=max(angle,abs(b[2]-c[2]))
  span=math.hypot(.052+.049,.096*2)
  def facts(g):
   checks=g['checks']
   m=g['metrics']
   common=[n for n in trial['checks']if n in reference['checks']]
   return dict(physics_pass=all(checks[n]for n in common),
               failure_keys=[n for n in common if not checks[n]],
               min_pad_N=min(m['transfer_min_pad_N'],m.get('return_min_pad_N',1e9)),
               max_overlap_mm=m['max_substep_overlap_m']*1e3,
               desk_error_mm=m['desk_xy_m']*1e3)
  rows.append(dict(episode=k,max_rotation_deg=angle,
     chord_shortening_mm=1000*span*(1.-math.cos(math.radians(angle/2))),
     independent=facts(trial),coupled=facts(reference)))
 def stats(col):
  cases=[r[col]for r in rows]
  return dict(passing=sum(c['physics_pass']for c in cases),
              missing_pad_force=sum(c['min_pad_N']<=.01 for c in cases),
              worst_overlap_mm=max(c['max_overlap_mm']for c in cases))
 record=dict(n=len(rows),independent=stats('independent'),coupled=stats('coupled'),
  additional_elapsed_s=time.perf_counter()-t0,
  scope='Per-episode ablation at the same accepted scene and wrist endpoints. Lower-level arm IK is re-solved. During horizontal transport either interpolate wrist XYZ independently, or carry both on the shared SE(2) tray transform. Missing pad force is any sampled 960 Hz substep in horizontal transfer where at least one finger has <=0.01 N against the tray. This gate is stricter than simply reaching the final support.',
  rows=rows)
 B.write(DST/'wrist_feedback.json',record)
 print({key:v for key,v in record.items()if key!='rows'})
if __name__=='__main__':evaluate()
