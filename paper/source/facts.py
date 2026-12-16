"""Populate every quantitative claim from the same record used by the site."""
from figures import *
s=data('study');h=data('holdout');ci=data('cluster');led=data('accounting');val=rows('validation');f=data('legacy_controls');mob=data('legacy_mobile');xfer=data('legacy_transfer')
out={}
def emit(k,v,fmt=None):
 if isinstance(v,float) and fmt is None:fmt='.2f'
 out[k]=str(v)if not fmt else format(v,fmt)
def interval(k,x):emit(k,'{:.1f}–{:.1f}'.format(*x))
def table(k,entries):
 emit(k,(' '+chr(92)*2+' ').join(' & '.join(map(str,row))for row in entries))
def fields(obj,mapping):
 for key,src in mapping.items():emit(key,obj[src])
fields(s,dict(NativePass='motion_pass',AllClips='n',AllFrames='motion_frames',Samples='arm_samples',Physical='physics_post',Initial='physics_pre',Strict='strict_post',Before='strict_pre',Retained='photo_percent',Stress='stress_passed',StressN='stress_total'))
fields(h,dict(Compare='comparable',Visible='visible',SeenEpisodes='episodes',Median='median_pct',First='baseline_median_pct',Ninety='p90_pct',Within='pck5_pct',WithinBase='baseline_pck5_pct',Secondary='secondary_episodes',Parts='mean_parts',Stationary='static_pct',Mobile='mobile_pct'))
fields(led,dict(Price='usd',Review='review_usd',Extra='extra_usd',TotalPrice='total_usd',Attempts='total_attempts',Metered='total_metered'))
for k,v in [('Token','tokens'),('AllToken','total_tokens'),('ReviewToken','review_tokens')]:emit(k,led[v],',d')
emit('UnitCost',s['usd']/s['n'],'.3f');emit('RunTime',led['elapsed_s']/60,'.1f')
for k,v in [('HoldInterval',h['interval_pct']),('DiffInterval',h['difference_interval_pct']),('StrictInterval',ci['strict_interval']),('MotionInterval',ci['motion_interval']),('DeltaInterval',ci['lift_interval'])]:interval(k,v)
emit('FullPassed',ci['joint_pass']);emit('Pvalue',ci['sign_test_p'],'.3g')
emit('Rate',100*s['strict_post']/s['n'],'.1f');emit('MotionRate',100*s['motion_pass']/s['n'],'.1f');emit('WeightedIK',100*s['motion_ik'],'.3f')
emit('Preserved',s['strict_paired'][3]);emit('Gain',s['strict_paired'][1]);emit('Loss',s['strict_paired'][2]);emit('Lift',100*(s['strict_post']-s['strict_pre'])/s['n'])
fam={'tabletop_rigid':'Tabletop transfer','bimanual':'Bimanual','mobile_bimanual':'Mobile bimanual','mobile_nav_manip':'Mobile manipulation','precision':'Precision','dexterous':'Dexterous','articulated':'Articulated','internet_wild':'Internet video'}
table('FamilyRows',[[fam[v['family']],v['n'],v['physics_post'],v['strict_pre'],v['strict_post'],v['motion_pass']]for v in s['family']])
for k,v in [('Lin','speed'),('Ang','angular'),('Joint','joint'),('ReachMin','radius_min'),('ReachMax','radius_max'),('HeightMin','min_z')]:emit(k,s[v],'.3f')
fields(s['native_scale'],dict(TimingPre='before_speed_ok',TimingPost='speed_ok',ScaleBegin='initial_pass',ScaleEnd='passed'))
a=rows('exp2_cross_embodiment')
for k,z in [('All',a),('Changed',[x for x in a if x['source_embodiment']!=x['target_embodiment']]),('Repeat',[x for x in a if x['source_embodiment']==x['target_embodiment']]),('Pins',[x for x in a if x['fixture']=='dual_pin']),('Cap',rows('exp2_cap_supplement'))]:
 emit('Cross'+k,sum(yn(x['task_success'])for x in z));emit('Cross'+k+'N',len(z))
fields(s['exp2_native']['transfers'],dict(Transfer='passed',TransferIK='perfect_ik'))
fields(s['exp2_native']['references'],dict(Reference='passed'))
mechanisms=rows('exp3_correction')
for j,k in enumerate(['Direct','Smooth','Correct']):
 part=[x for x in mechanisms if x['variant']in [['direct_1to1','closed_reset'],['gaussian_smooth','open_reset'],['astra_corrected','tripod_twist']][j]]
 emit(k+'Task',sum(yn(x['task_success'])for x in part));emit(k+'Both',sum(yn(x['motion_valid_success'])for x in part))
 for name,case,column in [('Drawer','drawer','peak_off_axis_load_N'),('Spin','cap','rotation_deg'),('Insert','insertion','engaged_depth_mm'),('Tray','mobile_tray','max_tray_tilt_deg')]:
  emit(k+name,float(next(x for x in part if x['mechanism']==case)[column] or 0))
emit('CountTraces',s['trace_samples']+s['aux_trace_samples'],',d')
labels=['Medium','High','Max','Medium $\\to$ Max','High $\\to$ Max','Max + local repair']
table('RouteRows',[[labels[j],x['escalations'],round(x['physics_success_rate']*30),round(x['strict_pass_rate']*30),f"{x['mean_usd_per_episode']:.3f}"]for j,x in enumerate(s['exp4'])])
for name,key in [('Small','native_sensitivity_summary'),('Large','native_sensitivity_all_summary')]:
 x=data(key);emit(name+'Fixed',x['fixed_q']['motion_pass']);emit(name+'Retarget',x['retarget_ik']['motion_pass']);emit(name+'Draws',x['retarget_ik']['draws'])
bc=rows('exp5_policy')
groups=list(dict.fromkeys(z['regime']for z in bc))
for name,key in zip(['BCMapping','BCCorrect','BCTen','BCTwenty'],groups):
 part=[z for z in bc if z['regime']==key]
 emit(name,sum(round(float(z['mean_success_rate'])*int(z['rollouts'])) for z in part))
 emit(name+'Valid',sum(round(float(z['motion_valid_rate'])*int(z['rollouts'])) for z in part))
fields(f,dict(CapClosed='closed_deg',CapOpen='open_deg',Packing='packing_passed',Steps='packing_transfers_passed',Engage='aligned_mm',Load='direct_rim_N',Paired='v8_tracking_passed'))
emit('Path',mob['navigation']['path_m'],'.3f');emit('Loaded',mob['pickup']['loaded_m'],'.3f');emit('Readback',mob['native']['passed']);emit('Movies',mob['movies']['decoded']);emit('TransferAngle',xfer['angle_deg'])
for part,key in [('RegistrationCost','registration'),('MediumCost','medium'),('HighCost','high')]:emit(part,led['stage_costs'][key]['usd'],'.3f')
for tag,c in zip(('TenVsOne','MoreVsTen'),rows('policy_contrasts')[1:3]):
 emit(tag,float(c['delta_pp']),'+.2f')
 emit(tag+'Interval',r'$[{:.2f}, {:.2f}]$'.format(float(c['lo_pp']),float(c['hi_pp'])))
pairs=rows('action_to_test')
emit('ToolProxies',sum(p['video_action'] in ('tool','wipe') and p['dynamics_test']=='pick_place' for p in pairs))
route=data('exp4_paired')['medium_router_vs_full']['strict_pass']
emit('RouteWins',route['wins']);emit('RouteLosses',route['losses'])
emit('RouteP',route['source_signflip_p'],'.4f')
emit('RouteSaving',100*(1-float(s['exp4'][3]['mean_usd_per_episode'])/float(s['exp4'][5]['mean_usd_per_episode'])),'.1f')
tray=data('tray_contacts')['summary']
fields(tray,dict(TrayScenes='episodes',TrayClosed='fully_closed_frames',TrayNear='all_four_within_1mm'))
tool=data('tool_contacts_summary')
emit('ToolTotal',tool['episodes']);emit('ToolEligible',tool['held']['eligible_episodes'])
fields(tool['held']['pooled_frames'],dict(ToolFrames='n',ToolMedian='median',ToolTail='p95'))
shift=data('native_sensitivity_all_summary')
emit('ShiftGain',100*shift['paired_pass_difference'])
emit('ShiftLow',100*shift['episode_bootstrap_95'][0]);emit('ShiftHigh',100*shift['episode_bootstrap_95'][1])
emit('MainAttempts',led['attempts'])
emit('CompleteM',len(set(row['episode_id'] for row in rows('lineage'))))
(D/'facts.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in out.items()))
