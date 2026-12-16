"""Audit source coverage and cost. Build the offline player index."""
from consolidate import *
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import hashlib
G=S/'audit';G.mkdir(exist_ok=True)
def table(dst,data):
 with dst.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
reason={
'axon_01':('excluded_task','Thumbstick and button manipulation requires independent digits.'),
'axon_02':('excluded_task','The transparent cup and sponge move together under the tap. Cup tasks were removed from scope.'),
'axon_03':('deformation','Leaves and stems occlude the fingers. Soil displacement is the main state change.'),
'axon_04':('fine_contact','The small part and tip disappear behind the fingertips at seating.'),
'axon_05':('deformation','Shoe compliance, cleaning fluid and the applicator determine the outcome.'),
'axon_06':('deformation','A fold or crease changes the sheet geometry.'),
'axon_07':('deformation','Key garment folds require self-contact and persistent fabric deformation.'),
'galafinger_01':('fine_contact','The tool tip disappears inside a second bore. The visible rim does not constrain the insertion depth.'),
'galafinger_02':('fine_contact','The hand and tool housing obscure the local surface normal and entry point.'),
'galafinger_03':('moving_workspace','The operator changes workstations around the press.'),
'galafinger_04':('excluded_task','Stacked cup handling was removed from scope. The nesting depth is also hidden.'),
'galafinger_05':('excluded_task','Flexible nested cups move as a stack. Cup tasks were removed from scope.'),
'galafinger_06':('hidden_state','The transparent trays overlap at the conveyor. The number transferred and the final seating remain ambiguous.'),
'gridai_01':('excluded_task','Chair transport was removed from scope. The operator walks around the furniture.'),
'gridai_02':('deformation','The outcome is a change in a wet mat under a deforming brush.'),
'gridai_03':('moving_workspace','Moving furniture or soft furnishings spans several support surfaces and viewpoints.'),
'gridai_04':('hidden_state','The utensil, added food and the changing contents of the hot pot are intermittently hidden. A single in-bowl path would lose the ingredient transfer.'),
'gridai_05':('moving_workspace','The operator translates along the bed or curtain. One fixed contact plane cannot cover the interaction.'),
'gridai_06':('moving_workspace','Sweeping crosses several floor patches while the operator walks.'),
'gridai_07':('deformation','Pillow stuffing and the moving pillowcase boundary require fabric deformation.'),
'humyn_0fb53bfd':('deformation','Cardboard flaps flex while adhesive tape is applied.'),
'humyn_1fb0fd8f':('moving_workspace','The parcel and the person move between floor and work surface.'),
'humyn_27c96099':('fine_contact','Small retaining features and the release direction disappear behind the fingers.'),
'humyn_27e074e2':('moving_workspace','The person moves along a shelf and occludes the selected books.'),
'humyn_36258d50-00000':('hidden_state','Multiple overlapping dinner plates are lifted together. Individual supports are hidden.'),
'humyn_36258d50-00510':('moving_workspace','The loaded plates leave the first table during a walk.'),
'humyn_36258d50-01080':('hidden_state','A second person appears beside the cabinet. The hinge side and release are inferred while the camera turns.'),
'humyn_36258d50-01260':('moving_workspace','The tray is carried across the room between different support surfaces.'),
'humyn_36258d50-01440':('moving_workspace','Glass collection spans several tables.'),
'humyn_46137bf4':('deformation','The board enters a flexible bag. Film and fingers obscure its final depth.'),
'humyn_49bcaace':('fine_contact','Solder and electrical leads change at a scale below reliable image registration.'),
'humyn_54d4c08f':('material_change','Cutting changes the geometry of the part.'),
'humyn_6f3599c1':('material_change','Many small food pieces separate and disappear into the receiving container.'),
'humyn_af7435b8-00000':('hidden_state','The nested shaker interface is hidden as the contents change.'),
'humyn_af7435b8-00240':('moving_workspace','Movement between the counter and the ice well changes the support surface.'),
'humyn_af7435b8-00510':('material_change','The pour and transferred quantity define the result.'),
'humyn_c2f5f31f':('hidden_state','Similar patterned plates overlap and one remains supported by the hand at the end.'),
'humyn_d1571f17':('deformation','Overlapping soft garments obscure the selected hanger and item.'),
'humyn_terminal':('fine_contact','Fingertips hide the slot during insertion. Substituting a larger target would change the task.'),
'smartdeer_01':('hidden_state','The purple lid carries a long straw. The hidden internal clearance and withdrawal path cannot be established from this view.')}
def rule(k):
 return next(val for name,val in reason.items()if k.startswith(name))
def cost(covered):
 receipts=sorted([read(p)for p in (E/'ledger/raw_calls').glob('*.json')],key=lambda x:x['start'])
 assert all(x['stage']=='interaction_program_generation'for x in receipts)
 fields='episode_id start end model requested_effort http_status parsed elapsed_s uncached_input_tokens cached_input_tokens output_tokens total_tokens est_cost_usd'.split()
 table(G/'generation_receipts.csv',[{k:x[k]for k in fields}for x in receipts])
 metered=[r for r in receipts if r['total_tokens']is not None]
 assert all(x['response_effort']=='max'for x in metered)
 api=dict(model=metered[0]['model'],effort='max',programs=len(list((E/'proposals').glob('*.json'))),attempts=len(receipts),metered=len(metered),unmetered_http_503=sum(r['http_status']==503 for r in receipts),covered_proposals=sum(r['episode_id']in covered for r in metered),price_usd_per_million=dict(uncached_input=8,cached_input=.4,output=40))
 for f in ['uncached_input_tokens','cached_input_tokens','output_tokens','total_tokens','est_cost_usd','elapsed_s']:api[f]=round(sum(x[f]for x in metered),8)
 assert abs(api['est_cost_usd']-(8*api['uncached_input_tokens']+.4*api['cached_input_tokens']+40*api['output_tokens'])/1e6)<1e-6
 start=float((L/'start').read_text().strip())
 end=max([p.stat().st_mtime for p in (E/'episodes').glob('*/summary.json')]+[p.stat().st_mtime for p in S.glob('*/human.mp4')]+[p.stat().st_mtime for p in S.glob('*/robot_reconstructed.mp4')])
 fmt=lambda t:datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
 api.update(start=fmt(start),last_render_or_source_remap=fmt(end),production_wall_s=round(end-start,1),scope='From the local batch marker through the final retained render or source remap, including concurrent fitting and retries. API seconds are summed across metered requests and can overlap. Cost covers source program generation in this batch, including candidates later screened out. Requests without usage are reported separately. No previous run is rebilled.')
 write(S/'generation.json',api);return api
def make():
 for row in meta.values():
  if row['source_url'].startswith('file:'):row['source_url']='local/'+Path(row['source_url']).name
 checks={v['id']:v for v in read(S/'verification.json')};tasks=[];mapping=defaultdict(list);tally=Counter()
 featured=['hoyer_reorient-03060','batter_out','hoyer_tray-03300','hoyer_pick-02340','drawer','tallcap','polish','eggs','fruit','hoyer_pick-03810','erase','batter_in','redcap','pack','return','hoyer_reorient-05220','hoyer_tray-03690']
 ids=sorted(checks,key=lambda k:(featured.index(k)if k in featured else 99,k))
 for k in ids:
  p=S/k;v=read(p/'task_analysis.json');control=checks[k]
  assert control['passed'] and control['frames']==v['frames']
  z=np.load(p/'motion.npz',allow_pickle=False)
  assert hashlib.sha256(z['joints_rad'].tobytes()).hexdigest()==control['joint_hash']
  v['max_overlap_mm']=control['max_overlap_mm'];v['speed']=control['max_linear_m_s']
  v['source_frames']=z['source_frame_idx'].tolist()
  v['time_s']=round(v['frames']/v['hz'],4)
  v['contact_marks']=[r[0]for r in v['segments']if any(r[3]) and (r[0]==0 or not z['contact_flag'][r[0]-1].any())]
  tasks.append(v);tally[v['mode']]+=1
  for x in v['sources']:mapping[x].append(v)
  if k not in archive:
   assert all(hashlib.sha256((p/name).read_bytes()).digest()==hashlib.sha256((E/'episodes'/k/name).read_bytes()).digest()for name in ['human.mp4','robot_reconstructed.mp4']),k
  desc=dict(trajectory=k,source_ids=v['sources'],source_window=[v['first'],v['last']],fps=v['hz'],source_label=meta[v['sources'][0]]['task_label'],scope=v['goal'],assumptions=v['notes'],clock='Source index in the corpus clip, except polish which uses the full recording. Human video sampled at robot timestamps.',files=[{key:meta[x][key] for key in ['episode_id','source_dataset','source_url','license','sha256','source_start_frame','source_end_frame']}for x in v['sources']])
  write(p/'provenance.json',desc)
  info=dict(original_human_behavior=desc['source_label'],affected_time_range=[v['first']/float(meta[v['sources'][0]]['fps']),v['last']/float(meta[v['sources'][0]]['fps'])])
  transform={'Loaded tray':('Separate wrist interpolation can unload a pad while the tray turns.','Constrain the palm separation and rotate both contact points with the tray. Keep the two loads free.'),'Bottle':('The rim interferes with a low wrist turn.','Keep the cap or body between opposed pads. Clear the basket before the final descent.'),'Whisking':('Tool twirling and fast wrist changes are difficult to track under contact.','Use a fixed whisk and ramp the speed along an in-bowl curve. Monitor grain containment and load.'),'Two objects':('The two items have different widths and release times.','Plan each grasp independently and stagger clearance over the rim when needed.'),'Drawer':('Off-axis pulling can load the runner.','Follow the rail, release the handle and transfer the block.'),'Fruit':('A palm wrap cannot be reproduced by the opposed jaws.','Grasp across the fruit and raise it above the bowl rim before release.'),'Surface contact':('The load and surface normal constrain tool motion.','Retain one loaded wiping stroke.' if k=='erase'else 'Use two controlled passes against the inner wall and unload between passes.'),'Cap removal':('A continuous twist exceeds the useful wrist range.','Brace the bottle with one arm and add a regrasp before cap lift.') }[v['family']]
  logs=[dict(info,robot_conflict_reason=why,corrected_robot_strategy=fix)for why,fix in [transform,('Head movement and hand occlusion move the image evidence.','Anchor the camera to the support surface and leave occlusions by the standard Panda geometry visible.'),('Demonstration speed and robot joint limits differ.','Retime the approach and contact phases. Check joint positions, velocities and TCP bounds against the calibrated mounts.')]]
  write(p/'motion_correction_log.json',logs)
 data={r['id']:r for r in read(E/'survey.json')};evidence={}
 for q in ('pick','bottle','tray'):evidence.update(read(L/q/'decisions.json'))
 rows=[];counts=Counter()
 for r in csv.DictReader((R/'lab10/selection/audit.csv').open()):
  x=r['episode'];accepted=mapping.get(x,[]);m=meta[x];survey=data[x]
  assert survey['hash_ok'] and survey['frames']==int(m['frames'])
  if accepted:
   reason_code='continuous_window';why=evidence.get(x,' '.join(v['goal']+' '+v['notes']for v in accepted))
   if x=='v6_whisk_batter':why='Two continuous shots. The first begins at frame 0. The second begins at 108 and includes the lift.'
   if x=='v6_beat_eggs':why='Beat the eggs in a continuous interval between cuts. Egg cracking is excluded.'
   if x.startswith('galafinger_00'):why='One of six adjacent intervals in a continuous two-pass tool operation. Shared output ID polish.'
   status=accepted[0]['mode'];counts[r['group']]+=1
  else:reason_code,why=rule(x);status='Skipped'
  idx=['%d-%d'%(v['first'],v['last'])for v in accepted]
  if x.startswith('galafinger_00'):idx=['0-%d'%(survey['frames']-1)]
  rows.append(dict(id=x,group=r['group'],status=status,outputs='|'.join(v['id']for v in accepted),selected_local_frames='|'.join(idx),reason_code=reason_code,reason=why,task=m['task_label'],decoded_frames=survey['frames'],source_fps=m['fps'],sha256=m['sha256'],hash_ok=survey['hash_ok'],program_generated=(E/'proposals'/(x+'.json')).exists(),source=m['source_dataset'],archive_start=m['source_start_frame'],archive_end=m['source_end_frame'],license=m['license'],url=m['source_url']))
 assert len(rows)==len(data)==len(meta)==135 and set(mapping)<=set(meta)
 table(S/'screening.csv',rows);table(G/'skipped.csv',[x for x in rows if x['status']=='Skipped'])
 table(S/'episodes.csv',[dict(id=t['id'],category=t['family'],mode=t['mode'],source='|'.join(t['sources']),first=t['first'],last=t['last'],n=t['frames'],hz=t['hz'],arms=len(t['arms']),goal=t['goal'],scope=t['notes'],pair=t['id']+'/comparison_orig_vs_robot.mp4')for t in tasks])
 charges=cost(mapping)
 summary=dict(author='Jianli Sun',institution='Institute of Automation, Chinese Academy of Science',input_clips=len(data),input_frames=sum(r['frames']for r in data.values()),accepted_source_clips=len(mapping),accepted_by_collection=dict(counts),skipped=len(data)-len(mapping),skip_counts=dict(Counter(r['reason_code']for r in rows if r['status']=='Skipped')),trajectories=len(tasks),production=dict(tally),by_category=dict(Counter(v['family']for v in tasks)),frames=sum(v['frames']for v in tasks),seconds=round(sum(v['frames']/v['hz']for v in tasks),4),solver_steps=sum(1+(v['frames']-1)*960//v['hz']for v in tasks),arm_samples=sum(x['arm_samples']for x in checks.values()),peak={k:max(x[k]for x in checks.values())for k in ['max_linear_m_s','max_angular_rad_s','max_joint_rad_s','max_width_m','max_command_m','max_overlap_mm','source_readback_peak','max_radius_m']},minimum={k:min(x[k]for x in checks.values())for k in ['min_radius_m','min_height_m']})
 print(summary)
 write(S/'manifest.json',dict(**summary,tasks=[{k:x for k,x in v.items()if k not in ['segments','source_frames']}for v in tasks]))
 (S/'catalog.js').write_text('window.edition='+json.dumps(dict(stats=summary,tasks=tasks,cost=charges),separators=(',',':'))+';')
 for p in ['tray/wrist_feedback.json','tray/audit.json','tray/audit.csv','tray/audit_desk.jpg','bottle/report.json','bottle/polish_lineage.json','bottle/tallcap_lineage.json','pick/measurement.csv','pick/source_intervals.json']:
  shutil.copy2(L/p,G/p.replace('/','_'))
 shutil.copy2(E/'survey.json',G/'survey.json')
 for p in ['verify.py','site/index.html','site/study.css','site/viewer.js','site/README.md']:
  q=R/'studio11'/p
  if q.exists():shutil.copy2(q,S/q.name)
if __name__=='__main__':make()
