"""Deterministic 30-case sampling and paths for the offline matched replay."""
from pathlib import Path
import os
import numpy as np,cv2 as cv,hashlib,sys,json,csv,time,itertools,math
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parents[2]
S=Path(os.getenv('E2R_EXPANDED',R/'motion'));out=R/'results/study12/inference';inputs=Path(__file__).resolve().parent/'inputs'
cv.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def write(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist()))
def sample():
 ts=read(S/'manifest.json')['tasks'];result=[]
 desk={r['id']:int(r['desk_source'])for r in csv.DictReader(open(S/'audit/tray_audit.csv'))}
 for family in ('Two objects','Bottle','Loaded tray'):
  a=sorted((t for t in ts if t['mode']=='New'and t['family']==family),key=lambda t:t['id'])
  for i in np.rint(np.linspace(0,len(a)-1,10)).astype(int):
   t=a[i];k=t['id'];ids=np.rint(np.linspace(t['first'],t['last'],9)).astype(int).tolist()
   result.append(dict(id=k,family=family,indices=ids,anchor=desk.get(k,t['first'])))
 return result
