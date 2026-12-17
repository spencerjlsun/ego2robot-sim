"""Regenerate the release from the frozen study tables."""
from paths import *
import subprocess,sys,zipfile
T=P/'tables';src=P/'source';SIT=D
def build():
 m=read(T/'scale/manifest.json');v=read(T/'scale/visual.json');c=read(T/'control/control_summary.json');transfer=read(T/'transfer/summary.json');arm=read(T/'transfer/bottles.json')['cases'];usage=read(T/'usage.json');pol=read(T/'inference/summary.json')['policies'];shock=csvread(T/'robust/exp5_robustness.csv')[0];rec=csvread(T/'robust/stress_paired.csv')[1]
 assert [len(csvread(T/d))for d in ['scale/screening.csv','scale/checks.csv','transfer/transfer.csv','control/exp3_correction.csv','inference/exp4.csv','robust/exp5_stress_trials.csv','robust/policy_trials.csv']]==[135,59,472,21,180,840,3000]
 tasks=[
 ('Source agreement',f"Across {v['total']['visible']:,} visible frame pairs, the replay placed the sponge center a median {v['total']['median_pct']:.2f}% of the image diagonal from its source position. Holding it at the initial robot position gave {v['total']['fixed_pct']:.2f}%.",'The 34 trajectories come from two recordings. The detector requires 1,200 yellow pixels in both images. Every point on the right is a clip mean.'),
 ('Robot transfer',f"Among 177 robot substitutions, {transfer['fixed']['changed']['ik']} tracked every target pose. {transfer['fixed']['changed']['passed']} also passed the motion limits and geometry checks. In a separate bottle trial, moving the iiwa mount back 200 mm raised strict passes from {arm[1]['task_and_motion']}/16 to {arm[-1]['task_and_motion']}/16.",'The left panel keeps the mount fixed. The right panel tests free-body motion on 16 bottle scenes with a Panda hand fitted to the iiwa.'),
 ('Contact and timing','Constrained control passed both the task and motion tests on six of seven benchmark mechanisms. With 18 staggered packing trajectories, independent release times seated both objects in every trial. A shared release time failed at all three tested timings.','The drift test compares the TCP with a point fixed in object coordinates. It uses simulated states from 55 grasping replays.'),
 ('Inference and local fitting',f"Three effort levels read the same 30 scenes. Max passed {pol[2]['strict']}/30 strict tests. A local color fit raised the count to {pol[-1]['strict']}/30 without another model request. Both gains came from one packing recording. Neither confidence router escalated.",'The 180 policy outcomes use 90 generated programs. Costs cover program generation. The two confidence routes reproduce their starting policies.'),
 ('Robustness',f"Object outcomes held in {shock['task']} of 720 perturbations. Continuous grip and the other strict checks held in {shock['strict']}. Given the true initial offset on 120 paired draws, recentering the grasp raised strict passes from {rec['fixed']} to {rec['shifted']}.",'The paired intervention uses known initial translations. Payload mass and friction remain unknown to the controller.')]
 out=dict(studies=[dict(title=a,copy=b,caption=d)for a,b,d in tasks],cost=[f"The conversion batch used {usage['conversion']['total_tokens']:,} Astra Max tokens for 61 object programs, at an estimated USD {usage['conversion']['est_cost_usd']:.2f}. Data production took {usage['production_wall_s']/60:.1f} minutes with concurrent workers.",f"The matched experiment generated 90 additional programs for USD {usage['matched']['est_cost_usd']:.2f}. Together the two batches used {int(usage['combined']['total_tokens']):,} metered tokens, estimated at USD {usage['combined']['est_cost_usd']:.2f}. Reused requests count once."])
 out['photo']={r['id']:round(float(r['source_pct']),1) for r in csvread(T/'scale/photographic_area.csv')}
 assert len(out['photo'])==48
 if 'supplement' in usage:
  for row in csvread(T/'supplement/supplement.csv'):
   out['photo'][row['id']]=round(float(row['unmasked_source_pct']),1)
  a=usage['supplement']; c=usage['combined']; seconds=round(a['production_wall_s'])
  out['cost'][1:]=[f"The matched inference experiment used {int(usage['matched']['total_tokens']):,} tokens for USD {usage['matched']['est_cost_usd']:.2f}. The five additional Astra Max programs used {a['total_tokens']:,} tokens for USD {a['est_cost_usd']:.2f}. The new conversions took {seconds//60} min {seconds%60} s including review, with {a['inference_wall_s']:.2f} s for inference and {a['final_simulation_render_wall_s']:.2f} s for the final simulation and rendering pass.",f"Combined generation usage was {int(c['total_tokens']):,} metered tokens, estimated at USD {c['est_cost_usd']:.2f}. Each shared model request counts once."]
 js(D/'results.js','results',out)
 if (src/'Ego2Robot_Paper.tex').exists():
  with (L/'latex.log').open('w')as out:subprocess.run(['tectonic','--keep-logs','Ego2Robot_Paper.tex'],cwd=src,stdout=out,stderr=out,check=True)
  for dest in [D/'Ego2Robot_Paper.pdf',P/'Ego2Robot_Paper.pdf']:copy(src/'Ego2Robot_Paper.pdf',dest)
  for ext in ['log','blg']:(src/('Ego2Robot_Paper.'+ext)).unlink(missing_ok=True)
if __name__=='__main__':build()
