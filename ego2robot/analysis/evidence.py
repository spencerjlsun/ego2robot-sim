"""Export dataset-level evidence, including grouped uncertainty and synchronized views."""
from accounting import *
import shutil,cv2 as cv
from collections import OrderedDict
from scipy.stats import binomtest
P=ROOT/'release/paper';T=P/'tables';S=P/'source';A=S/'panels';A.mkdir(parents=True,exist_ok=True);T.mkdir(parents=True,exist_ok=True)
def rows(k):return list(csv.DictReader((R/(k+'.csv')).open()))
def cm(k):return str(k).lower()in ('true','1')
def cluster():
 paired=rows('paired');manifest=list(csv.DictReader((ROOT/'corpus/manifest.csv').open()))
 checks={q['episode']:q for q in rows('native/validation')}
 sources={r['episode_id']:r['source_url']for r in manifest}
 group=list(dict.fromkeys(sources.values()));n=len(group);assert n==45
 data=np.zeros((n,7))
 for a in paired:
  k=a['episode_id'];h=checks[k];g=group.index(sources[k])
  x,y=map(int,[a['strict_pre'],a['strict_post']])
  data[g]+=np.array([1,x,y,int(h['motion_check']=='True'),int(a['physics_post']),int(h['motion_check']=='True')*y,int(a['physics_pre'])])
 rng=np.random.default_rng(20261216)
 sim=data[rng.integers(0,n,(10000,n))].sum(1)
 rate=sim[:,1:]/sim[:,0:1]*100
 lift=rate[:,1]-rate[:,0]
 lo=lambda a:np.quantile(a,[.025,.975]).tolist()
 gains=np.sum(data[:,1]<data[:,2]);loss=np.sum(data[:,1]>data[:,2])
 z=dict(recordings=n,draws=10000,seed=20261216,initial_interval=lo(rate[:,0]),strict_interval=lo(rate[:,1]),physical_interval=lo(rate[:,3]),motion_interval=lo(rate[:,2]),lift_interval=lo(lift),joint_pass=int(data[:,5].sum()),joint_interval=lo(rate[:,4]),recording_gain=int(gains),recording_loss=int(loss),sign_test_p=binomtest(int(gains),int(gains+loss)).pvalue if gains+loss else 1.)
 dump(R/'cluster.json',z)
def traces():
 pool=defaultdict(list);mapkey={'cap':'rotation_deg','insertion':'insertion_depth_mm','mobile_tray':'tray_tilt_deg'}
 with (R/'exp3_traces.csv').open()as f:
  for x in csv.DictReader(f):
   k=x['mechanism']
   if k in mapkey:pool[k,x['variant']].append((x['time_s'],x[mapkey[k]]))
 out=[]
 for (k,v),a in pool.items():
  ix=np.unique(np.r_[np.arange(0,len(a),max(1,len(a)//400)),len(a)-1])
  out.extend(dict(mechanism=k,variant=v,time_s=a[j][0],value=a[j][1])for j in ix)
 csvout('mechanism_samples',out)
def tables():
 cluster();traces()
 for name in ['action_to_test','action_groups','selection','policy_contrasts','policy_trials','legacy_controls_packing','legacy_controls_transfers','legacy_controls_v8_tracking','exp1_full_135','paired','exp2_cross_embodiment','exp2_cap_supplement','exp2_native_transfer','exp3_correction','exp4_agent_ablation','exp4_per_episode','exp5_policy','exp5_robustness','native_sensitivity','native_sensitivity_all','native_scale','mechanism_samples','lineage','holdout','usage_by_stage','times','legacy_controls_cap','legacy_controls_terminal','legacy_transfer','legacy_mobile_landmarks','legacy_mobile_route','legacy_mobile_pickup','legacy_mobile_views','legacy_mobile_cases','legacy_mobile_native']:
  shutil.copyfile(R/(name+'.csv'),T/(name+'.csv'))
 shutil.copyfile(R/'native/validation.csv',T/'validation.csv')
 for name in ['study','accounting','exp4_paired','cluster','holdout','lineage_summary','native/verification','exp2_native_summary','exp2_summary','native_sensitivity_summary','native_sensitivity_all_summary','legacy_controls','legacy_mobile','legacy_transfer','exp5_numerical_checks']:
  shutil.copyfile(R/(name+'.json'),T/(Path(name).name+'.json'))
 for p in ['exp2_native_hash_check.json','exp24_validation.json','exp24_evidence.json','exp5_closed_loop.csv','exp5_models.csv','exp5_demonstrations.csv','exp5_stress_trials.csv','exp5_numerical_checks.csv','legacy_controls_cap_traces.csv','legacy_controls_terminal_traces.csv','native_sensitivity_runs.csv','native_sensitivity_all_runs.csv','exp5_matmul_control.json','exp4_summary.json','native/contact_runtime.json','native/dual_checks.json','native/tool_contacts.json','native/tool_contact_frames.csv','native/tool_contacts_summary.json','native/tray_contacts_summary.json','native/dual_checks_summary.json','native/tray_contacts.json','mechanism_checks.json','exp5_policy_trials.csv','policy_trials.csv','stress_trials.csv','exp5_rollouts.csv','exp5_trials.csv']:
  if (R/p).exists():shutil.copyfile(R/p,T/Path(p).name)
 import gzip
 for n in ['exp3_traces.csv','exp3_aux_traces.csv']:
  (T/(n+'.gz')).write_bytes(gzip.compress((R/n).read_bytes(),compresslevel=5,mtime=0))
def grab(k,view,p):
 base=R/'native/episodes'/k
 v=cv.VideoCapture(str(base/(view+'.mp4')));i=round(p*(int(v.get(7))-1));v.set(1,i);ok,a=v.read();v.release();assert ok
 return a,i
def writeimg(k,x):assert cv.imwrite(str(A/k),x,[1,94])
def panels():
 sel=read(ROOT/'analysis/panels.json');panelmeta=[]
 for i,(key,u)in enumerate(sel):
  for j,view in enumerate(['human','robot_reconstructed','wide']):
   x,idx=grab(key,view,u);writeimg(f'panel_{i}_{j}.jpg',x)
   panelmeta.append(dict(episode=key,index=idx,view=view))
 k=sel[0][0];root=R/'native/episodes'/k;v=read(root/'scene_plan.json')
 x,ix=grab(k,'human',sel[0][1]);writeimg('method0.jpg',x)
 plate=cv.imread(str(root/'plate.png'));h,w=plate.shape[:2]
 keys=np.float32(v['keys']);points=np.rint(keys[:,1:3]*[w,h]).astype(np.int32)
 cv.polylines(plate,[points],False,(24,75,26),7,cv.LINE_AA)
 cv.polylines(plate,[points],False,(187,249,69),4,cv.LINE_AA)
 for j,q in enumerate(points):cv.circle(plate,q,7,(47,141,251)if keys[j,5]>.86 else (255,219,107),-1,cv.LINE_AA)
 writeimg('method1.jpg',plate)
 for j,view in [(2,'wide'),(3,'robot_reconstructed')]:writeimg(f'method{j}.jpg',grab(k,view,sel[0][1])[0])
 dump(T/'panel_manifest.json',panelmeta)
if __name__=='__main__':
 if '--panels' in sys.argv:panels()
 elif '--early' in sys.argv:
  traces()
  for k in ['mechanism_samples','exp5_policy']:shutil.copyfile(R/(k+'.csv'),T/(k+'.csv'))
 else:tables();panels()
