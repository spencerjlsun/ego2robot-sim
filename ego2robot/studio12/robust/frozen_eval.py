"""Re-evaluate the five fixed state-feedback fixtures using frozen weights. No fitting."""
import os,sys,json,csv,time,shutil,hashlib,argparse
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT/'analysis')]
import numpy as np
import policy as pol,bench
import paired_policy
OUT=ROOT/'results/study12/robust'
FROZEN=Path(__file__).parent/'frozen'
pol.CACHE=OUT/'exp5_runs/bc'
bench.EPISODES=FROZEN/'fixtures'
def write(p,arr):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(arr[0]));w.writeheader();w.writerows(arr)
def note(p,obj):
 p.write_text(json.dumps(obj,indent=2,allow_nan=False))
def rd(p):return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def prepare():
 OUT.mkdir(exist_ok=True,parents=True)
 for eid in pol.TASKS:
  cache=pol.CACHE/eid;cache.mkdir(exist_ok=True,parents=True)
  w=FROZEN/'weights'/eid
  g=bench.EPISODES/eid
  assert w.is_dir() and g.is_dir() and len(list(w.glob('model_*.npz')))==12,eid
  for name in sorted(w.glob('model_*.npz')):shutil.copy2(name,cache/name.name)
  note(cache/'backend.json',{'backend':'native'})
 files=sorted(p for p in FROZEN.rglob('*') if p.is_file() and p.suffix in ('.json','.npz'));assert len(files)==70
 note(OUT/'frozen_hashes.json',{str(p.relative_to(FROZEN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
def evaluate(job):
 p=pol.CACHE/job[0]/f'test_{job[1]:02}.json'
 if p.exists() and len(rd(p))==12:return
 start=time.monotonic();rows=pol.test(job)
 print(job[0],job[1],round(time.monotonic()-start,3),sum(int(x['task_success'])for x in rows),flush=True)
def report():
 paired_policy.R=OUT
 paired_policy.export();paired_policy.compare()
 rows=list(csv.DictReader((OUT/'policy_trials.csv').open()))
 out=[]
 for eid in ['all']+pol.TASKS:
  for r,regime in enumerate(['direct','corrected','10_corrected','25_corrected']):
   a=[x for x in rows if (eid=='all'or x['episode_id']==eid)and int(x['regime'])==r]
   assert len(a)==(750 if eid=='all'else 150)
   out.append(dict(fixture=eid,regime=regime,training_examples=pol.COUNTS[r],rollouts=len(a),task_success=sum(x['task_success']=='True' for x in a),motion_valid=sum(x['motion_valid_success']=='True' for x in a),mean_final_error_m=np.mean([float(x['final_error_m'])for x in a]),mean_ik=np.mean([float(x['ik_success_rate'])for x in a])))
 write(OUT/'exp5_policy.csv',out)
 ctr=list(csv.DictReader((OUT/'policy_contrasts.csv').open()))
 note(OUT/'policy_summary.json',dict(scope='Fixed protocol. Retest 60 frozen networks on the original five simulator fixtures. The policy experiment has a separate denominator from the curated replays.',seeds=pol.SEEDS,reset_seeds=[50000,50049],control_hz=25,rollouts=len(rows),by_regime=out[:4],paired_contrasts=ctr,parity={eid:rd(pol.CACHE/eid/'held_out_parity.json')for eid in pol.TASKS}))
 print(out[:4],flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--workers',type=int,default=2);parser.add_argument('--start',type=int,default=0);parser.add_argument('--end',type=int,default=50)
 args=parser.parse_args();begin=time.monotonic();start=now();prepare()
 jobs=[(eid,i)for i in range(args.start,args.end)for eid in pol.TASKS]
 with ProcessPoolExecutor(args.workers)as pool:
  for fut in as_completed([pool.submit(evaluate,j)for j in jobs]):fut.result()
 note(OUT/f'policy_runtime_{args.start}_{args.end}.json',dict(start=start,end=now(),workers=args.workers,wall_s=time.monotonic()-begin,jobs=len(jobs)))
 if args.end==50:report()
