"""Held-out image measurements and a second pass on instances and support surfaces."""
from prepare import ROOT,prioritized,read_frames
from agent import astra_client as llm
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv,numpy as np,time,json,os
llm.SYSTEM=(ROOT/'agent/review_prompt.txt').read_text()
def check(x):
 if not isinstance(x.get('verify'),list)or len(x['verify'])!=6:raise llm.ContractError('verify')
 if not isinstance(x.get('remove'),list):raise llm.ContractError('remove')
def extract(p):
 eid=p.stem;main=json.loads(p.read_text());a=main['observation'];req=main['request'];n=req['last_frame']+1
 ref=int(np.clip(a['ref'],0,n-1));orig=set(req['frame_indices']+[ref])
 held=[min((x for x in range(n)if x not in orig),key=lambda i:abs(i-target))for target in np.linspace(.08*n,.92*n,6)]
 clip=ROOT/'corpus/clips'/(eid+'.mp4');frames=read_frames(clip,[ref,*held]);tiles=[]
 out=ROOT/'inputs/frames'/eid
 first=frames[0]
 if max(first.shape)>1100:first=cv.resize(first,None,fx=1100/max(first.shape),fy=1100/max(first.shape),interpolation=cv.INTER_AREA)
 cv.imwrite(str(out/'ref.jpg'),first,[1,93])
 for idx,f in zip(held,frames[1:]):
  t=cv.resize(f,None,fx=420/f.shape[1],fy=420/f.shape[1],interpolation=cv.INTER_AREA)
  cv.rectangle(t,(0,0),(58,20),(15,15,15),-1);cv.putText(t,str(idx),(5,16),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA);tiles.append(t)
 cv.imwrite(str(out/'held.jpg'),np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]),[1,92])
 request=dict(reference_frame=ref,primary=a['subject'],action=a['action'],is_mobile=req['mobile'],test_frames=held,clip_end=n-1)
 ids=[];paths=[out/'ref.jpg',out/'held.jpg']
 return request,paths
def review(p):
 eid=p.stem;main=json.loads(p.read_text());req=main['request'];ids=[]
 request,paths=extract(p)
 res=llm.ask(request,episode_id=eid,stage='review',embodiment=req['robot'],images=paths,tag='v8-holdout-'+eid,effort='max',validate=check,call_ids=ids)
 llm.dump(ROOT/'results/inference/review'/p.name,dict(episode_id=eid,main_signature=main['signature'],request=request,review=res,call_ids=ids,image_sha256=[llm.digest(x.read_bytes())for x in paths]))
 llm.rebuild_ledger_csv()
def main():
 root=ROOT/'results/inference';todo={r['episode_id']for r in prioritized() if not(root/'review'/(r['episode_id']+'.json')).exists()}
 with ThreadPoolExecutor(int(os.getenv('MAX_CONCURRENCY','6')))as pool:
  task={}
  while todo or task:
   for job in list(task):
    if not job.done():continue
    name=task.pop(job)
    try:job.result()
    except Exception as e:print('failed',name,type(e).__name__,flush=True)
   paths=sorted((root/'max').glob('*.json'),key=lambda a:a.stat().st_mtime)
   for p in paths:
    if p.stem in todo and len(task)<pool._max_workers:todo.remove(p.stem);task[pool.submit(review,p)]=p.stem
   time.sleep(3)
if __name__=='__main__':main()
