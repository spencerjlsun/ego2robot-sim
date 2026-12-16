from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
sys.path.append(str(P.parent))
os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import cv2 as cv,json,numpy as np
from importlib import import_module
cv.setNumThreads(1)
ROOT=P.parent;OUT=ROOT/'results/native'
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o),ensure_ascii=False,allow_nan=False,indent=2))
CASES={d['id']:d for d in read(P/'cases.json')}
def load(eid):
 d=CASES[eid];key=d['family']
 if key not in {r['family']for r in CASES.values()} or eid not in CASES:raise ValueError('No registered case')
 mod='station'if key in ('articulated','precision') else 'context' if key in ('mobile_nav_manip','internet_wild') else 'dual' if key in ('bimanual','mobile_bimanual') else 'table'
 mod=import_module('plans.'+mod)
 base=ROOT/'results/exp1_episodes'/eid; clip=ROOT/'corpus/clips'/(eid+'.mp4')
 specfile=base/'SelectiveWorldSpec.json'
 spec=read(specfile)
 meta=read(base/'motion.json')
 v=cv.VideoCapture(str(clip));meta.update(width=int(v.get(3)),height=int(v.get(4)),frames=int(v.get(7)),fps=float(v.get(5)));v.release()
 g=mod.build(eid,spec,meta);g.update(eid=eid)
 native='plans.native_'+mod.__name__.split('.')[-1]
 g=import_module(native).tune(g,meta)
 g['native_module']=native
 # Enforce the original embodiment manifest. Uncalibrated clips require a new plan.
 if g['robot']!=d['robot']:raise ValueError(f"Model mismatch for {eid}: expected {d['robot']}")
 if not (0<=g['start']<g['end']<meta['frames']) or not g['parts']:raise ValueError('Invalid scene registration '+eid)
 g.pop('adapter',None);g.pop('links',None)
 return g,meta,mod,clip
