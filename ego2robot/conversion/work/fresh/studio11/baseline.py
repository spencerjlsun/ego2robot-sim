"""Re-execute source-calibrated controllers in isolated processes and match saved frame states."""
from proposals import *
import mujoco as mj
from scipy.spatial.transform import Rotation
P=R.parents[1]/'outputs'
S=E/'replay'; S.mkdir(exist_ok=True)
v6=R.parent/'v6'
def write(path,x):
 def clean(v):
  if isinstance(v,(np.ndarray,np.generic)):return v.tolist()
  raise TypeError(type(v))
 path.write_text(json.dumps(x,indent=2,default=clean,allow_nan=False))
def run(k):
 start=time.perf_counter()
 out=S/k;out.mkdir(exist_ok=True)
 target=out/'trace.json'
 old=mj.mj_step;worst=0.;count=0;name=None
 def test(m,d):
  nonlocal worst,count,name
  old(m,d)
  count+=1
  for c in d.contact:
   if -c.dist>worst:worst=-float(c.dist);name=[m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in c.geom]
 mj.mj_step=test
 if k in ('redcap','tallcap'):
  parent=P/'research/10_bimanual';p=parent if k=='redcap' else P/'research/14_transfer/first_pass/ep0003'
  sys.path[:0]=[str(parent),str(P/'research/14_transfer')]
  import twist as tw
  m=mj.MjModel.from_xml_path(str(parent/'scene.xml'))
  if k=='tallcap':
   from frozen import adapt
   t=adapt(tw.plan(),read(p/'gate.json'));tw.plan=lambda:t
  rows,frames,report=tw.run(m,'constrained')
  good=report['passed']
 elif k=='polish':
  p=P/'expansion/08_long';sys.path.insert(0,str(p))
  import trajectory as b
  m=mj.MjModel.from_xml_path(str(p/'scene.xml'))
  rows=b.plan();q,stats=b.ik(m,rows)
  frames,cam,report,h=b.run(m,rows,q)
  good=not report['unexpected_collisions'] and len(report['passes'])==2
 else:
  cases=['fruit','drawer','erase'];index=cases.index(k)+1
  parent=P/'suite/panda';sys.path.insert(0,str(parent))
  import replay
  name0=['01_sort_fruit','02_open_drawer','03_erase_board'][index-1]
  p=P/'suite/02_panda_ego'/name0;mount=read(p/'mount.json')
  m=mj.MjModel.from_xml_path(str(parent/name0/'scene.xml'))
  m.body('link0').pos[:]=mount['translation_xyz'];m.body('link0').quat[:]=np.roll(Rotation.from_matrix(mount['R_world_from_base']).as_quat(),1)
  rows=read(p/'eef_trajectory.json');orig=read(p/'object_states.json')
  for row in rows:row['pos_xyz_base']=np.array(mount['translation_xyz'])+np.array(mount['R_world_from_base'])@row['pos_xyz_base']
  q=np.array([s['qpos'][:7]for s in orig])
  frames,cam,report=replay.run_physics(index,m,rows,q)
  good=read(p/'validation_report.json')['passed']
 orig=read(p/'object_states.json')
 q=np.array([f['qpos'] for f in frames]);diff=abs(q-np.array([f['qpos']for f in orig])).max()
 expected=64 if k=='polish' else 32
 stats=dict(id=k,passed=bool(good and worst<=.003 and diff<1e-5 and count==(len(rows)-1)*expected+1),max_overlap_m=worst,max_pair=name,max_abs_qpos_difference=diff,steps=count,hz=960,frames=len(rows),wall_s=time.perf_counter()-start)
 print(stats,flush=True);write(out/'dynamic.json',report)
 np.savez_compressed(out/'replayed.npz',qpos=q,qvel=np.array([f['qvel']for f in frames]))
 write(target,stats)
if __name__=='__main__':run(sys.argv[1])
