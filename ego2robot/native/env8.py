from pathlib import Path
import json,sys,os,csv
P=Path(__file__).resolve().parent
ROOT=P.parent;OUT=ROOT/'results/native'
sys.path.append(str(ROOT))
for k in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import cv2 as cv,numpy as np
cv.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def write(p,obj):
 from core.agent.astra_client import dump
 dump(p,obj)
def catalog():
 with (ROOT/'corpus/manifest.csv').open()as f:
  return [dict(id=r['episode_id'],robot=r['primary_embodiment'],task=r['task_label'],source=r['source_dataset'],license=r['license'],url=r['source_url'],family=r['task_family'])for r in csv.DictReader(f)]
CASES={d['id']:d for d in catalog()}
def load(eid):
 from plans import registered as mod
 d=CASES[eid];base=ROOT/'results/exp1_episodes'/eid;clip=ROOT/'corpus/clips'/(eid+'.mp4')
 spec=read(base/'SelectiveWorldSpec.json');m=read(base/'motion.json');raw=read(ROOT/'results/inference/max'/(eid+'.json'))
 assert spec['signature']==raw['signature'] and raw['observation']==spec['observation'] and raw['source_sha256']==m['source_sha256']
 m.update(width=m['resolution'][0],height=m['resolution'][1],frames=m['total_frames'])
 g=mod.build(eid,raw,m)
 review=ROOT/'results/inference/review'/(eid+'.json')
 if review.exists():
  from plans.appearance import configure
  audit=read(review)
  from plans.screw import plan as wind
  from plans import rim
  from plans.appearance import rescale
  g=rescale(rim.adjust(wind(configure(mod.merge_review(g,audit),raw,audit),raw),raw,audit))
 assert g['robot']==d['robot'] and g['parts'] and g['start']==0 and g['end']==m['frames']-1
 return g,m,mod,clip
if __name__=='__main__':write(P/'cases.json',catalog())
