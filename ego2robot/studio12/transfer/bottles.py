"""Frictional bottle transport, matched six ways across the 16 bottle episodes.
No object pose override. The source hand, pads, jaw force law, support, payload,
timing, mesh assets and scene coordinates stay fixed. The IIWA uses its own
joint limits, factory coupling point and arm inertia.
"""
from station import *
from scipy.interpolate import CubicSpline
import xml.etree.ElementTree as ET
from sim.embodiments import ASSETS,load as link

def transplant(c,original):
 if original:return mj.MjModel.from_xml_path(str(c.p/'scene.xml'))
 root=ET.parse(c.p/'scene.xml').getroot()
 root.find('compiler').set('meshdir',str((c.p/'../model/assets').resolve()))
 arm=link(ASSETS/'iiwa14/iiwa14.xml','k_')
 world=root.find('worldbody');old=world.find('body[@name="link0"]')
 hand=old.find('.//body[@name="hand"]');world.remove(old)
 for tag in ('asset','default'):root.find(tag).extend(arm.find(tag))
 root.find('contact').clear();root.find('contact').extend(arm.find('contact'))
 body=arm.find('worldbody/body');body.set('pos',' '.join(str(v)for v in c.base[0]))
 body.set('quat',old.attrib.get('quat','1 0 0 0'))
 mount=body.find('.//body[@name="k_link7"]')
 point=mount.find('site[@name="k_attachment_site"]')
 hand.set('pos',point.get('pos'));hand.set('quat','1 0 0 0');hand.set('childclass','panda')
 mount.append(hand);world.insert(0,body)
 m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
 assert m.nq==16 and m.nv==15 and m.joint('bottle_free').qposadr[0]==9
 return m

def run_sim(c,m,obs,student):
 q=obs[0][:,:7];n=len(q);hz=960;ss=32
 w=c.z['gripper_setpoint_m'][:,0];t=np.arange((n-1)*ss+1)/hz
 curve=CubicSpline(np.arange(n)/30,np.column_stack([q,w]),bc_type='clamped')
 path=curve(t);vel=curve(t,1);acc=curve(t,2)
 d=mj.MjData(m);d.qpos[:7]=q[0];d.qpos[7:9]=w[0]/2
 mj.mj_forward(m,d)
 v=np.zeros(m.nv);tau=v.copy();force=np.zeros(6)
 body=m.body('obj_bottle').id;basket=m.body('obj_basket').id;floor=m.geom('floor').id
 pads={m.geom(k+'_pad').id:i for i,k in enumerate(('left','right'))}
 hits=np.zeros((len(t),2));rest=np.zeros(len(t),bool)
 bad=0;peak=0.;maxpos=0.;maxang=0.
 samples=np.zeros((n,m.nq));tcp=np.zeros((n,3));T=np.zeros((n,3,3))
 for i,(p,s)in enumerate(zip(path,vel)):
  d.qpos[:7]=p[:7];d.qvel[:7]=s[:7];d.qfrc_applied[:7]=d.qfrc_bias[:7]
  v[:7]=acc[i,:7];mj.mj_mulM(m,d,tau,v)
  d.qfrc_applied[:7]+=tau[:7]-d.qfrc_passive[:7]-d.qfrc_constraint[:7]
  u=8500*(p[7]/2-d.qpos[7:9])+34*(s[7]/2-d.qvel[7:9])
  d.qfrc_applied[7:9]=np.clip(u,-14,14)
  if i%ss==0:samples[i//ss]=d.qpos.copy()
  mj.mj_step(m,d)
  for j,ct in enumerate(d.contact):
   a,b=ct.geom
   if m.geom_bodyid[a]==body:a,b=b,a
   peak=max(peak,-ct.dist)
   if m.geom_bodyid[b]==body and a in pads:
    mj.mj_contactForce(m,d,j,force)
    hits[i,pads[a]]+=max(0.,force[0])
   elif m.geom_bodyid[b]==body and m.geom_bodyid[a]in(0,basket):
    if a==floor:rest[i]=True
   else:bad+=1
  if i%ss==0:
   tcp[i//ss]=d.site('tcp').xpos
   T[i//ss]=d.site('tcp').xmat.reshape(3,3)
 compare=abs(samples-c.z['qpos']).max()if not student else None
 if not student:assert compare<1e-7,(c.k,compare)
 pose_error=np.linalg.norm(tcp-obs[1][:,0],axis=1).max()
 rot_error=Rot.from_matrix(T.swapaxes(-1,-2)@obs[2][:,0]).magnitude().max()
 assert pose_error<1e-6 and rot_error<1e-6,(pose_error,rot_error)
 xyz=samples[:,9:12]
 vertical=Rot.from_quat(np.roll(samples[:,12:16],-1,axis=1)).as_matrix()[:,2,2]
 local=Rot.from_matrix(T).inv().apply(xyz-tcp)
 carry=np.flatnonzero(np.isin(c.z['phase'],('lift','turn','carry','lower')))
 window=slice(carry[0]*ss,carry[-1]*ss+1)
 drift=np.linalg.norm(local[carry]-local[carry[0]],axis=1).max()
 stable=np.linalg.norm(xyz[-12:]-xyz[-1],axis=1).max()
 lost=int((hits[window].min(1)<=.01).sum())
 check=dict(opposed=lost==0,drift=drift<.003,release=not(hits[-ss*12:].min(1)>.01).any(),
  collision=not bad,overlap=peak<=.003,vertical=vertical[-12:].min()>.999,
  inside=abs(xyz[-1,0]-.521)<.053 and abs(xyz[-1,1])<.103,
  seated=rest[-ss*12:].all() and stable<.0005 and abs(xyz[-1,2]-.004)<.001,
  lifted=xyz[:,2].max()>.113)
 result=dict(physics_pass=all(check.values()),terminal_pass=all(check[k]for k in ['release','inside','lifted','seated','vertical']),
  physical_failures='|'.join(k for k,h in check.items()if not h),substeps=len(t),carry_substeps=window.stop-window.start,
  weak_contact_substeps=lost,weakest_pad_N=hits[window].min(),peak_pad_N=hits.max(),max_drift_mm=drift*1000,
  max_overlap_mm=peak*1000,unexpected_contacts=bad,minimum_end_vertical=vertical[-12:].min(),end_slide_mm=stable*1000,
  end_x_m=xyz[-1,0],end_y_m=xyz[-1,1],end_z_m=xyz[-1,2],lift_peak_z_m=xyz[:,2].max(),
  source_replay_difference=compare,matched_fk_mm=pose_error*1000,matched_fk_rad=rot_error,
  servo_speed_rad_s=abs(vel[:,:7]).max())
 return result,dict(qpos=samples,pad_N=hits,in_basket=rest,tcp=tcp,orientation=T)

def experiment(args):
 source,out,k,stations,save=args
 start=time.perf_counter();rows=[]
 for robot,setback in [('panda',0.)]+[('iiwa',v)for v in DISTANCES]:
  c=Clip(source/k);relocate(c,setback);c.use(robot)
  ref=robot=='panda';m=transplant(c,ref)
  if ref:choice=evaluate(c,[0],'saved')
  else:
   target=stations[setback];choice=evaluate(c,[int(target['pad_deg'])])
   assert bool(choice[0]['motion_pass'])==(target['motion_pass']=='True')
  row,obs,rot,turns,branch=choice
  # Even failed kinematic tracks are run, so physical and combined counts have identical denominators.
  metrics,trace=run_sim(c,m,obs,not ref)
  if save:np.savez_compressed(out/'states'/f'{k}_object_{robot}_{round(setback*1000)}.npz',**trace)
  result=dict(id=k,robot=robot,setback_m=setback,pad_deg=turns[0],frames=c.n,
    source_initial='horizontal'if 'turn'in c.z['phase']else 'upright',motion_pass=row['motion_pass'],
    kinematic_failures=row['failures'],task_and_motion=row['motion_pass']and metrics['physics_pass'],
    target_error_mm=row['max_tcp_mm'],**metrics,source_scene_sha256=digest(c.p/'scene.xml'),motion_sha256=c.hash)
  rows.append(result)
 print(k,round(time.perf_counter()-start,2),''.join(str(int(r['task_and_motion']))for r in rows),flush=True)
 return rows

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--source',type=Path,default=SOURCE)
 parser.add_argument('--out',type=Path,default=ROOT/'results/study12/transfer')
 parser.add_argument('--workers',type=int,default=3)
 parser.add_argument('--save',action='store_true')
 parser.add_argument('--one')
 args=parser.parse_args();source=args.source;out=args.out
 if args.save:(out/'states').mkdir(exist_ok=True)
 keys=sorted(v['id']for v in read(source/'manifest.json')['tasks']if v['family']=='Bottle')
 assert len(keys)==16
 station=list(csv.DictReader((out/'station.csv').open()))
 inputs=[(source,out,k,{float(v['setback_m']):v for v in station if v['id']==k},args.save)for k in keys]
 if args.one:
  for row in experiment(next(x for x in inputs if x[2]==args.one)):print(row)
  return
 t=time.time()
 with ProcessPoolExecutor(max_workers=args.workers)as pool:results=list(pool.map(experiment,inputs))
 rows=sum(results,[]);table(out/'bottles.csv',rows)
 report=dict(start_epoch=t,end_epoch=time.time(),wall_s=time.time()-t,workers=args.workers,substeps=sum(x['substeps']for x in rows),
    station='Mount position = original minus setback times local unit X. The base is static during each trial. A single half turn of the symmetric jaw can be applied at all times.',
    hardware='KUKA LBR iiwa 14 with the exact same Panda hand, collision pads and TCP from the primary scene attached at its flange. Per-frame arm position servo with 960 Hz clamped cubic interpolation and force-limited jaws (14 N per finger).',
    test='All 16 source scenes at each station. Simulate even if IK or motion fails. Combined pass requires the fixed-clock arm checks and all contact and outcome checks. Kinematic rejections remain failures. Bottle, basket, tabletop and jaw commands are unchanged. The bottle is a six-DoF free body.',
    contact='More than 0.01 N on each pad throughout lift to lowering, drift below 3 mm, no other robot contacts, depth at most 3 mm. The final 0.4 s require no opposed grip and continuous basket support.',
    placement='Origin rises above 113 mm. Terminal x within 53 mm of 521 mm, |y| below 103 mm and z within 1 mm of 4 mm. Minimum axis Z above 0.999 over the final 12 sampled poses. Maximum distance to final pose below 0.5 mm across those 12 poses.',cases=[])
 for i in range(6):
  sub=[r[i]for r in results]
  summary=dict(robot=sub[0]['robot'],setback_m=sub[0]['setback_m'],n=len(sub),**{k:sum(v[k]for v in sub)for k in ('motion_pass','terminal_pass','physics_pass','task_and_motion')})
  successful=[r for r in sub if r['task_and_motion']]
  if successful:
   for key in ('end_x_m','end_y_m','end_z_m','weakest_pad_N','max_drift_mm','max_overlap_mm'):
    summary[key+'_range']=[min(r[key]for r in successful),max(r[key]for r in successful)]
  print(summary['robot'],summary['setback_m'],summary['motion_pass'],summary['physics_pass'],summary['task_and_motion'])
  report['cases'].append(summary)
 write(out/'bottles.json',report)
if __name__=='__main__':main()
