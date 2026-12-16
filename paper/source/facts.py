"""Produce the TeX values and every numerical table from the compact release."""
import json,csv,math
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parent/'tables'
def read(n):return json.loads((T/(n+'.json')).read_text())
def rows(n):return list(csv.DictReader((T/(n+'.csv')).open()))
def vals(p,key):return [float(x[key]) for x in rows(p)]
s=read('study')
v=s['native_scale'];sen=s['native_sensitivity'];leg=s['legacy'];m=leg['mobile'];l=leg['controls'];tr=leg['transfer']
f={}
def field(key,x,fmt=None):
 if fmt:x=format(x,fmt)
 f[key]=str(x)
for k,n in [('NClips','n'),('Pre','strict_pre'),('Post','strict_post'),('SimPre','physics_pre'),('SimPost','physics_post'),('CriticSteps','rounds'),('Adopted','accepted'),('Cases','motion_n'),('ClipFrames','motion_frames'),('Samples','arm_samples'),('StrictPass','motion_pass'),('FullAttempts','total_attempts'),('Usage','total_metered'),('StressPassed','stress_passed'),('StressN','stress_total'),('ProjectedFrames','projected_frames'),('TraceN','trace_samples'),('MoreTrace','aux_trace_samples'),('CorpusTokens','tokens'),('AllTokens','total_tokens')]:
 field(k,s[n],',d')
for k,n in [('PeakV','speed'),('PeakW','angular'),('PeakJ','joint'),('TCPError','ik_mm'),('LowRadius','radius_min'),('HighRadius','radius_max'),('LowZ','min_z')]:field(k,s[n],'.3f')
for k,n in [('InitialN','initial_pass'),('FinalN','passed'),('SweepFrames','frames'),('SolvedFrames','ik_ok'),('WithinPre','before_speed_ok'),('WithinPost','speed_ok')]:field(k,v[n],',d')
for k,x in [('InitialRate',100*s['strict_pre']/s['n']),('FinalRate',100*s['strict_post']/s['n']),('Delta',100*(s['strict_post']-s['strict_pre'])/s['n']),('Photo',s['photo_percent']),('Jitter',s['max_jitter']),('RateN',100*v['ik_ok']/v['frames']),('BaseUSD',s['usd']),('AllUSD',s['total_usd']),('ExtraUSD',s['total_usd']-s['usd']),('CostPer',s['usd']/s['n']),('GeneratedShare',s['total_generated']*40/1e4/s['total_usd']),('PriorUSD',leg['usage']['usd']),('MainHours',s['elapsed_s']/3600),('AddMinutes',s['legacy_stage_s']/60)]:
 field(k,x,'.2f')
def table(key,L):
 f[key]='\n'.join(' & '.join(map(str,r))+r' \\'for r in L)
p=rows('paired')
families=['tabletop_rigid','articulated','internet_wild','bimanual','dexterous','mobile_nav_manip','mobile_bimanual','precision']
labels=['Tabletop','Articulated','Internet','Bimanual','Dexterous','Mobile','Mobile dual','Precision']
out=[]
for fam,name in zip(families,labels):
 z=[a for a in p if a['family']==fam]
 out.append([name,len(z),*[sum(int(a[k]) for a in z)for k in ['physics_pre','physics_post','strict_pre','strict_post']]])
table('ByFamily',out)
for k,n in [('NewTransfers','n'),('ArmPass','passed'),('ArmReach','perfect_ik')]:field(k,s['exp2_native']['transfers'][n])
for k,n in [('TransferPass','passed'),('Transfers','n')]:field(k,s['exp2_totals'][n])
field('MeanIK',100*s['exp2_totals']['frames_ik_mean'],'.2f')
for k,n in [('FullAngle','angle_deg'),('Duration','wall_s')]:field(k,tr[n],'.2f')
for k,n in [('OldPass','packing_passed'),('OldTrials','packing_n'),('Closed','closed_deg'),('Regrip','open_deg')]:
 field(k,l[n],'.2f'if n.endswith('_deg')else None)
for k,n in [('OldCases','cases'),('Views','views'),('Tracks','tracks'),('Sources','recordings'),('OldSamples','samples')]:
 field(k,m[n],',d')
field('Nav',m['navigation']['path_m'],'.2f');field('Carry',m['pickup']['loaded_m'],'.3f')
field('LegacyTokens',leg['usage']['tokens'],',d')
field('PriorClips',tr['total']);field('Eligible',tr['eligible']);field('PriorFrames',tr['frames'])
field('FlowFrames',s['motion_input']['frames'],',d')
field('OldConf',', '.join(format(a,'.2f') for a in tr['confidences']))
field('MotionsOK',sum(d['task_success'] for d in s['exp3'][2::3]))
q=s['exp3'];items=[('Terminal','engaged_depth_mm',1,'mm'),('Cap','rotation_deg',1,'deg'),('Drawer','opening_m',1000,'mm'),('Bottom hinge','opening_deg',1,'deg'),('Board','surface_coverage_fraction',100,r'\%'),('Bore','surface_coverage_fraction',100,r'\%'),('Moving tray','bilateral_support_fraction',100,r'\%')]
table('MechanismRows',[[a,b,*[format(x[k]*v,'.2f')for x in q[i*3:i*3+3]],'Pass'if q[i*3+2]['task_success']else 'Miss']for i,(a,k,v,b)in enumerate(items)])
field('HingeAngle',q[11]['opening_deg'],'.2f')
field('RevisedClips',s['revised_clips'])
field('ChangedN',s['changed_n'])
field('ChangedPass',s['changed_pass'])
field('SameN',s['exp2_totals']['n']-s['changed_n'])
field('PeakRim',q[2]['peak_rim_load_N'],'.2f')
field('TrayGap',q[-1]['min_obstacle_clearance_m']*1000,'.1f')
field('HingeLoad',q[11]['peak_off_axis_load_N'],'.1f')
field('RegripAngle',q[4]['rotation_deg'],'.1f')
field('CapAngle',q[5]['rotation_deg'],'.1f')
a=s['exp4']
table('PolicyRows',[[label,r['escalations'],round(r['physics_success_rate']*r['episodes']),round(r['strict_pass_rate']*r['episodes']),format(r['mean_total_tokens'],',.0f'),format(100*r['cache_hit_rate'],'.1f'),format(r['mean_usd_per_episode'],'.3f'),format(r['usd_per_1k_frames_10x'],'.3f')]for label,r in zip(['Medium','High','Max',r'Medium $\to$ Max',r'High $\to$ Max','Max + critic'],a)])
field('AblationDelta',100*(a[-1]['strict_pass_rate']-a[2]['strict_pass_rate']),'.2f')
field('RoutePass',round(a[3]['strict_pass_rate']*a[3]['episodes']))
field('RouteCost',a[3]['mean_usd_per_episode'],'.3f')
field('CacheN',s['total_cached'],',d')
field('FreshN',s['total_uncached'],',d')
field('OutputN',s['total_generated'],',d')
table('BCrows',[[name,*[r'$%.1f\pm%.1f$'%(100*r['mean_success_rate'],100*r['std_across_seeds'])for r in s['exp5_policy']if r['embodiment']==robot]]for name,robot in [('Pick and place','panda'),('Drawer','iiwa'),('Insert','precision_panda'),('Cup rotation','dexterous_allegro'),('Moving tray','mobile_bimanual')]])
z=[r for r in s['exp5_policy'] if r['embodiment']=='precision_panda']
for k,i in [('InsertTen',2),('InsertMany',3)]:field(k,100*z[i]['mean_success_rate'],'.1f')
field('StressPins',next(r['pass_rate_pct'] for r in s['exp5_robustness']if r['embodiment']=='precision_panda'),'.2f')
field('FixedCount',sen['fixed_q']['motion_pass']);field('ResolvedCount',sen['retarget_ik']['motion_pass'])
field('FixedRM',sen['fixed_q']['median_path_rms_mm'],'.3f');field('ResolvedRM',sen['retarget_ik']['median_path_rms_mm'],'.3f')
field('DiffXY',100*sen['paired_pass_difference'],'.2f');field('LowXY',100*sen['episode_bootstrap_95'][0],'.2f');field('HighXY',100*sen['episode_bootstrap_95'][1],'.2f')
field('TrayFrames',read('tray_contacts')['summary']['all_four_within_1mm'])
field('DrawerTravel',next(a['rail_motion_mm']for a in read('object_diagnostics')if a['episode']=='v6_open_drawer'),'.2f')
table('Times',[[j+1,label,format(s['t'+str(j+1)],',.1f')]for j,label in enumerate(['Distill, solve, project, render, validate','Dynamics and fixed-path transfer','Mechanism controls','Matched inference replay','Stress, registration and feedback'])])
table('TermRows',[[name,*[format(float(r[k]),'.3f') for k in ['max_transfer_jerk_m_s3','end_peg_offset_mm','min_insertion_depth_mm','peak_pin_rim_N']]]for name,r in zip(['Direct','Gaussian','Aligned'],rows('legacy_controls_terminal'))])
table('PriorRegistration',[[str(o['case']).replace('_',' '),o['n'],format(o['initial_px'],'.1f'),format(o['registered_px'],'.1f')]for o in m['landmarks']])
(D/'facts.tex').write_text('% Automatically computed from the archived episode tables.\n'+'\n'.join(r'\newcommand{\E'+k+'}{'+v+'}'for k,v in f.items())+'\n')
