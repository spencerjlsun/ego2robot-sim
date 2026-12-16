"""Fresh image-conditioned inference. A completed response is reusable only within this run."""
from prepare import ROOT,prioritized
from agent import astra_client as llm
from concurrent.futures import ThreadPoolExecutor
import time,sys,json,os,hashlib,traceback,argparse
def check(a):
 for k in ('subject','kind','mode','track','dims','parts','ref','grasp','span','pitch','gap'):
  if k not in a:raise llm.ContractError(k)
 if len(a['track'])<4 or any(len(x)<6 for x in a['track']):raise llm.ContractError('track')
 if not a['parts'] or any(len(x)<4 for x in a['parts']):raise llm.ContractError('parts')
def infer(job):
 r,effort=job;eid=r['episode_id'];robot=r['primary_embodiment']
 out=ROOT/'results/inference'/effort/(eid+'.json')
 ids=[]
 try:
  p=ROOT/'inputs/frames'/eid
  while not (p/'motion.json').exists(): time.sleep(2)
  m=json.loads((p/'motion.json').read_text()); assert m['source_sha256']==r['sha256']
  image=p/'contact.jpg';assert llm.digest(image.read_bytes())==m['image_sha256']
  request=dict(label=r['task_label'],robot=robot,arms=2 if robot in ('dual_panda','mobile_bimanual')else 1,mobile=robot.startswith('mobile'),frame_indices=m['image_indices'],columns=m['image_columns'],fps=m['fps'],last_frame=m['total_frames']-1,flow_peaks=m['peak_motion_frames'])
  previous=[c for c in llm.records() if c['episode_id']==eid and c['stage']=='registration' and c['error_type']=='effort_mismatch']
  if not out.exists() and effort=='max' and previous:
   request['review_geometry']='Resolve the local support, object dimensions and both independently timed contacts. Check each candidate contact for geometric agreement with the visual evidence. Preserve separate component dimensions.'
   ids.extend(c['call_id']for c in previous)
  if out.exists():request=json.loads(out.read_text())['request']
  signature=llm.digest((llm.SYSTEM+json.dumps(request,sort_keys=True)+m['image_sha256']+effort).encode())
  if out.exists():
   old=json.loads(out.read_text()); assert old['signature']==signature;return True
  a=llm.ask(request,episode_id=eid,stage='registration' if effort=='max' else 'matched',embodiment=robot,images=[image],tag='v8-fresh-'+eid,effort=effort,validate=check,call_ids=ids)
  llm.dump(out,dict(episode_id=eid,effort=effort,source_sha256=r['sha256'],image_sha256=m['image_sha256'],signature=signature,call_ids=ids,request=request,observation=a))
  return True
 except Exception as err:
  print('failed',eid,effort,type(err).__name__,flush=True)
  return False
 finally:llm.rebuild_ledger_csv()
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--limit',type=int);p.add_argument('--skip',type=int,default=0);p.add_argument('--mode',choices=['all','max','matched'],default='all');a=p.parse_args()
 rows=prioritized();paired=json.loads((ROOT/'inputs/matched.json').read_text())['exp4']
 jobs=[(r,'max')for r in rows] if a.mode!='matched' else []
 if a.mode!='max':jobs.extend((r,e)for e in ['medium','high'] for r in rows if r['episode_id']in paired)
 start=time.time()
 with ThreadPoolExecutor(a.workers)as pool:done=list(pool.map(infer,jobs[a.skip:a.limit]))
 print('done',sum(done),len(done),'elapsed',time.time()-start,flush=True)
if __name__=='__main__':main()
