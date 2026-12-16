"""Entry points for V8. Inference is a distinct operation and requires explicit --live."""
import argparse,gzip,json,hashlib,sys,os,subprocess
from pathlib import Path
from agent.astra_client import dump,rebuild_ledger_csv,digest
ROOT=Path(__file__).resolve().parent
def run(*cmd):subprocess.run([sys.executable,'-B',*cmd],cwd=ROOT,check=True)
def install_records():
 path=ROOT/'inputs/observations.json.gz'
 blob=json.loads(gzip.decompress(path.read_bytes()))
 assert len(blob['calls'])>=330
 for c in blob['calls']:
  k=c['call_id'];assert len(k)==32 and k.isalnum()
  dump(ROOT/'ledger/raw_calls'/(k+'.json'),c)
 for effort,arr in blob['observations'].items():
  assert effort in ('max','high','medium','review')
  for item in arr:
   eid=item['episode_id'];assert eid.replace('-','').replace('_','').isalnum()
   dump(ROOT/'results/inference'/effort/(eid+'.json'),item)
 rebuild_ledger_csv()
def restore_review_images():
 from review import extract
 for p in sorted((ROOT/'results/inference/max').glob('*.json')):
  query,images=extract(p)
  entry=json.loads((ROOT/'results/inference/review'/p.name).read_text())
  assert query==entry['request'] and [digest(i.read_bytes())for i in images]==entry['image_sha256'],p.stem
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['restore','generate','simulate','render','experiments','verify'])
 p.add_argument('--live',action='store_true',help='Send source images to the configured paid endpoint.')
 p.add_argument('--workers',type=int,default=3);a=p.parse_args();w=str(a.workers)
 if a.mode=='restore':
  if (ROOT/'results/inference').exists() or (ROOT/'ledger/raw_calls').exists():p.error('Use a fresh run folder for source observations.')
  install_records();run('prepare.py');restore_review_images()
 elif a.mode=='generate':
  if not a.live:p.error('Explicit --live required for model use.')
  if not all(os.environ.get(k)for k in ('OPENAI_API_KEY','ASTRA_BASE_URL')):p.error('Provide the two runtime variables.')
  if (ROOT/'results/inference').exists() or (ROOT/'ledger/raw_calls').exists() or (ROOT/'api_cache').exists():p.error('Use a clean workspace for a new reading. To resume a partial run call live.py and review.py directly.')
  run('prepare.py');run('live.py','--workers',w)
  if len(list((ROOT/'results/inference/max').glob('*.json')))!=135:raise RuntimeError('Complete the main registration calls before review')
  run('review.py')
 elif a.mode=='simulate':
  run('experiments/run_exp1_scale.py','--workers',w);run('experiments/run_exp1_scale.py','--matched')
 elif a.mode=='render':
  run('native/env8.py');run('native/batch.py','--workers',w);run('native/check_batch.py')
  run('native/run_contact_audit.py')
  run('analysis/holdout.py');run('experiments/run_exp1_scale.py','--finish')
 elif a.mode=='experiments':
  for f in ['run_exp2_cross_embodiment','run_exp2_native_transfer','run_exp3_correction','run_exp4_agent_ablation','run_exp5_robustness_policy']:
   run('experiments/'+f+'.py',*(['--workers',w] if f.startswith(('run_exp2','run_exp4')) else []))
  for c in ['primary','all']:run('experiments/run_native_sensitivity.py','--cohort',c,'--workers',w)
 elif a.mode=='verify':
  for f in ['exp4_pairs','verify_exp24','verify_policy_numerics','verify_mechanisms']:run('experiments/'+f+'.py')
  for f in ['scope','paired_policy']:run('analysis/'+f+'.py')
  run('analysis/accounting.py','--audit-only')
if __name__=='__main__':main()
