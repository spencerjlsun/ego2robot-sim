"""Package the matched mechanism checks and independent contact studies.

Exports a positive list of aggregate records, row-level measurements and
compressed solver traces. Excludes service accounting from historical runs.
"""
import argparse,csv,gzip,hashlib,json,re
from pathlib import Path
from datetime import datetime
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def table(p):
 with p.open(newline='')as f:return list(csv.DictReader(f))
def binary(x):
 assert x in ('True','False')
 return int(x=='True')
def summary(d,partial):
 t=table(d/'exp3_correction.csv');s=read(d/'exp3_summary.json')
 assert len(t)==21==len(s['trials'])==len(s['rows'])
 assert sum(int(x['steps']) for x in t)==s['trace_samples']+s['aux_samples']
 matched=[]
 for i in range(3):
  u=t[i::3];assert len({r['mechanism']for r in u})==7
  q={r['mechanism']:r for r in u}
  assert len({r['variant']for r in u})==2
  matched.append(dict(variant=q['drawer']['variant'],cap_variant=q['cap']['variant'],trials=len(u),
    task_pass=sum(binary(r['task_success'])for r in u),motion_task_pass=sum(binary(r['motion_valid_success'])for r in u),
    trial_task_6_without_cap=sum(binary(r['task_success'])for r in u if r['mechanism']!='cap'),
    trial_motion_task_6_without_cap=sum(binary(r['motion_valid_success'])for r in u if r['mechanism']!='cap'),
    peak_drawer_load_N=float(q['drawer']['peak_off_axis_load_N']),pin_depth_mm=float(q['insertion']['engaged_depth_mm']),
    tray_tilt_deg=float(q['mobile_tray']['max_tray_tilt_deg']),cap_rotation_deg=float(q['cap']['rotation_deg'])))
 cap={r['mode']:r for r in table(d/'legacy_controls_cap.csv')};assert cap['without_release']['arm_q_sha256']==cap['constrained']['arm_q_sha256']
 pin={r['mode']:r for r in table(d/'legacy_controls_terminal.csv')};assert len(set(r['common_profile_sha256']for r in pin.values()))==1
 mobile=read(d/'legacy_mobile.json');transfer=read(d/'legacy_transfer.json')
 assert mobile['movies']['decoded']==sum(int(x['frames'])for x in table(d/'legacy_mobile_views.csv'))
 assert mobile['native']['passed']==mobile['native']['arm_samples']
 assert transfer['total']==len(table(d/'legacy_transfer.csv'))
 grips=read(d/'grip_summary.json');intervals=table(d/'grip_intervals.csv')
 assert grips['overall']['samples']==sum(int(x['samples'])for x in intervals)
 phases=read(d/'historical_timing.json')
 assert all(x['returncode']==0 for x in phases)
 out=dict(exp3_mechanisms=dict(scope='Previous seven mechanisms, re-executed from frozen inputs.',trials=21,physics_samples=sum(int(x['steps'])for x in t),outcomes=matched),
   current_grips=dict(coverage=grips['coverage'],recordings=grips['recordings'],overall=grips['overall'],recording_contrast=grips['recording_contrast']),
   independent_fixtures=dict(physics_hz=960,closed_deg=float(cap['without_release']['final_angle_deg']),open_deg=float(cap['constrained']['final_angle_deg']),
     aligned_depth_mm=float(pin['corrected']['min_insertion_depth_mm']),direct_rim_load_N=float(pin['direct']['peak_pin_rim_N']),
     extra_cap_recordings=transfer['total'],eligible_recordings=transfer['eligible'],cap_transfer_pass=transfer['passed'],transfer_angle_deg=transfer['angle_deg']),
   camera_mobile=dict(scenes=mobile['cases'],unique_recordings=mobile['recordings'],camera_views=mobile['views'],
     movie_frames=mobile['movies']['decoded'],verified_fk_samples=mobile['native']['passed'],navigation_path_m=mobile['navigation']['path_m'],
     loaded_travel_m=mobile['pickup']['loaded_m'],payloads=mobile['pickup']['cups'],landmarks=mobile['landmarks']))
 if not partial:
  pc=read(d/'legacy_controls.json')
  trials=table(d/'legacy_controls_packing.csv');ts=table(d/'legacy_controls_transfers.csv')
  assert len(trials)==31 and len(ts)==31*40 and binary(trials[0]['all_40_passed'])
  assert sum(binary(x['all_40_passed'])for x in trials[1:])==pc['packing_passed']
  assert sum(binary(x['passed'])for x in ts[40:])==pc['packing_transfers_passed']
  out['independent_fixtures'].update({k:pc[k]for k in ['packing_passed','packing_n','packing_transfers_passed','packing_transfer_n','packing_failure_tags','v8_arm_frames','v8_tracking_passed']})
  out['historical_wall_s']=(datetime.fromisoformat(max(x['end']for x in phases))-datetime.fromisoformat(min(x['start']for x in phases))).total_seconds()
  rel=read(d/'release_summary.json');rows=table(d/'release_timing.csv')
  assert rel['episodes']==18 and rel['simulations']==len(rows)==72
  assert rel['solver_steps']==sum(int(r['steps'])for r in rows)
  for k,stats in rel['by_variant'].items():
   group=[r for r in rows if r['release']==k]
   assert len(group)==18
   for key in ('task_pass','contact_pass'):assert sum(binary(r[key])for r in group)==stats[key]
  for e in {r['episode']for r in rows}:
   a=[r for r in rows if r['episode']==e];assert len(a)==4
   assert len({r['robot_joints_sha256']for r in a})==1 and len({r['paired_scene_motion_sha256']for r in a})==1
  assert rel['paired_nominal_max_qpos_error']<1e-5 and rel['arm_max_rad']<1e-8 and all(float(x['arm_max_rad'])<1e-8 for x in rows)
  out['current_release']=rel
 return out
def package(d,partial=False):
 out=d/'public';out.mkdir(exist_ok=True,parents=True)
 docs='exp3_summary grip_summary legacy_mobile legacy_controls_fixtures legacy_controls_generation legacy_transfer historical_timing'.split()
 tables='exp3_correction exp3_traces exp3_aux_traces grip_family grip_samples grip_intervals grip_readback grip_recordings legacy_controls_cap legacy_controls_terminal legacy_controls_cap_traces legacy_controls_terminal_traces legacy_mobile_cases legacy_mobile_native legacy_mobile_views legacy_mobile_landmarks legacy_mobile_pickup legacy_mobile_route legacy_transfer'.split()
 if not partial:
  docs+='legacy_controls legacy_controls_audit legacy_controls_packing release_summary'.split()
  tables+='legacy_controls_packing legacy_controls_transfers legacy_controls_v8_tracking release_timing'.split()
 def drop(k):return any(part in k.lower()for part in ('token','usd','archive_camera','api_'))
 def scrub(x):
  if isinstance(x,dict):return {k:scrub(v)for k,v in x.items()if not drop(k)}
  if isinstance(x,list):return [scrub(v)for v in x]
  return x
 for name in docs:write(out/(name+'.json'),scrub(read(d/(name+'.json'))))
 for name in tables:
  fn=d/(name+'.csv')
  with fn.open()as f:fields=next(csv.reader(f))
  if any(drop(k)for k in fields):
   rows=table(fn)
   with (out/fn.name).open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=[k for k in fields if not drop(k)],extrasaction='ignore')
    w.writeheader();w.writerows(rows)
  elif fn.stat().st_size>1000000:(out/(fn.name+'.gz')).write_bytes(gzip.compress(fn.read_bytes(),mtime=0))
  else:(out/fn.name).write_bytes(fn.read_bytes())
 write(out/'control_summary.json',summary(d,partial))
 unsafe=re.compile(rb'platform[.]openai[.]com|api[.]pages|/[U]sers/|sk-[0-9A-Za-z_-]{15}|Bearer [a-zA-Z0-9]{12}|TOS_ACCESS_KEY[_]SECRET|registration_tokens')
 digests={}
 for p in sorted(out.glob('*')):
  if p.name=='SHA256SUMS':continue
  b=p.read_bytes();digests[p.name]=hashlib.sha256(b).hexdigest()
  if p.suffix=='.gz':b=gzip.decompress(b)
  assert not unsafe.search(b),p
 (out/'SHA256SUMS').write_text(''.join(h+'  '+name+'\n'for name,h in digests.items()))
 print('Validated',len(digests),'files')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--destination',type=Path,default=Path(__file__).resolve().parents[2]/'results/study12/control')
 parser.add_argument('--partial',action='store_true',help='Check the first protocols while long jobs run.')
 args=parser.parse_args();package(args.destination,args.partial)
