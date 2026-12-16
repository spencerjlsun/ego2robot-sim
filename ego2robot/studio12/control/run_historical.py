"""Repeat the previous control experiments in a scratch tree.
Uses the previous protocol inputs only, never the old output metrics.
Run from any directory with the original V8 experiment scaffold and source archive available.
"""
import argparse,gzip,hashlib,os,sys,json,shutil,subprocess,time
import numpy as np
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--outputs',type=Path,default=Path(os.getenv('ORIGINAL_OUTPUTS',ROOT/'archive')))
P.add_argument('--root',type=Path,default=ROOT)
P.add_argument('--destination',type=Path,default=ROOT/'results/study12/control')
P.add_argument('--scratch',type=Path,default=ROOT/'lab12/control')
P.add_argument('--steps',nargs='+',default=['prepare','legacy','packing','audit'])
args=P.parse_args()
A=args.outputs.resolve();R=args.root.resolve();D=args.destination.resolve();W=args.scratch.resolve()
D.mkdir(exist_ok=True,parents=True);W.mkdir(exist_ok=True,parents=True)
Z=W/'results'
now=lambda:datetime.now(timezone.utc).isoformat()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def prepare():
 for module in ('sim','agent','experiments','legacy_controls','legacy_transfer','legacy_mobile'):
  shutil.copytree(R/module,W/module,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 if not (W/'assets').exists():(W/'assets').symlink_to(R/'assets',target_is_directory=True)
 (W/'corpus').mkdir(exist_ok=True);shutil.copy2(R/'corpus/manifest.csv',W/'corpus/manifest.csv')
 shutil.copy2(R/'corpus/sources.json',W/'corpus/sources.json')
 Z.mkdir(exist_ok=True)
 records=json.loads(gzip.decompress(Path(__file__).with_name('frozen_mechanisms.json.gz').read_bytes()))
 assert len(records)==7
 for k,d in records.items():
  y=Z/'exp1_episodes'/k;y.mkdir(exist_ok=True,parents=True);sha=hashlib.sha256()
  for name in ('SelectiveWorldSpec','world_spec','commands'):
   write(y/(name+'.json'),d[name])
   sha.update(json.dumps(d[name],sort_keys=True,allow_nan=False,separators=(',',':')).encode())
  q=np.array(d['q0'],dtype='<f8');sha.update(q.tobytes())
  assert sha.hexdigest()==d['sha256']
  np.savez_compressed(y/'trace.npz',qpos=q[None])
def run(name,*a,workers=1):
 log=W/(Path(name).stem+'.log')
 start=now();t=time.monotonic();print(start,name,'started',flush=True)
 with log.open('w') as f:
  r=subprocess.run([sys.executable,'-B',name,*map(str,a)],cwd=W,stdout=f,stderr=subprocess.STDOUT,
    env=dict(os.environ,EXP3_WORKERS=str(workers),PACKING_WORKERS=str(workers),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONUNBUFFERED='1'))
 out=dict(start=start,end=now(),wall_s=time.monotonic()-t,processes=workers,returncode=r.returncode,script=name)
 write(W/(log.stem+'.time.json'),out);print(out,flush=True)
 if r.returncode:raise RuntimeError(log.read_text()[-700:])
 for p in Z.glob('*.csv'):
  if p.stat().st_size:shutil.copy2(p,D/p.name)
 for p in Z.glob('*.json'):
  if p.stat().st_size:shutil.copy2(p,D/p.name)
 return r.returncode
def controls():
 if run('legacy_controls/rebuild.py'):return
 run('legacy_controls/run_fixtures.py')
 run('legacy_transfer/transfer.py')
 run('legacy_mobile/replay.py','--outputs',A)
def seven():
 if not run('experiments/run_exp3_correction.py'):run('experiments/verify_mechanisms.py','--studies','3')
if __name__=='__main__':
 if 'prepare'in args.steps:prepare()
 if 'legacy'in args.steps:
  with ThreadPoolExecutor(2)as pool:list(pool.map(lambda f:f(),[controls,seven]))
 if 'packing'in args.steps:run('legacy_controls/run_packing.py',workers=2)
 if 'audit'in args.steps:run('legacy_controls/audit.py')
 if 'mobile'in args.steps:run('legacy_mobile/replay.py','--outputs',A)
 if 'transfer'in args.steps:run('legacy_transfer/transfer.py')
 if 'exp3'in args.steps:seven()
 if 'fixture'in args.steps:run('legacy_controls/run_fixtures.py')
 write(D/'historical_timing.json',sorted([json.loads(p.read_text())for p in W.glob('*.time.json')],key=lambda x:x['start']))
