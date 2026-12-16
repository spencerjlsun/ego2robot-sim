"""Decode every clip, verify identity and supply 12 complementary views."""
import csv,sys,hashlib,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv,numpy as np
from agent.keyframe_distiller import distill, read_frames
from agent.astra_client import dump
cv.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
def rows():
 return list(csv.DictReader((ROOT/'corpus/manifest.csv').open()))
def prioritized():
 byid={r['episode_id']:r for r in rows()}
 keys='hoyer_pick-00156 v6_open_drawer humyn_terminal-00150 hoyer_reorient-01620 humyn_36258d50-01260 smartdeer_01-00000 humyn_36258d50-01080 v6_erase_board galafinger_00-00630'.split()
 m=json.loads((ROOT/'inputs/matched.json').read_text())
 return [byid[i]for i in dict.fromkeys(keys+m['exp2']+m['exp4']+list(byid))]
def prep(r):
 t=time.monotonic()
 eid=r['episode_id'];p=ROOT/'corpus'/r['local_path'];out=ROOT/'inputs/frames'/eid
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
 m=distill(p,out);n=m['total_frames'];assert n==int(r['frames'])
 ids=sorted(set([0,n-1]+m['distilled_frame_indices']))
 while len(ids)<12:
  i=np.argmax(np.diff(ids));ids.insert(i+1,(ids[i]+ids[i+1])//2)
 tiles=[]
 for idx,f in zip(ids,read_frames(p,ids)):
  f=cv.resize(f,None,fx=448/f.shape[1],fy=448/f.shape[1],interpolation=cv.INTER_AREA)
  cv.rectangle(f,(0,0),(58,20),(15,15,15),-1)
  cv.putText(f,str(idx),(5,16),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
  tiles.append(f)
 cols=4 if f.shape[0]>f.shape[1] else 3
 sheet=np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(ids),cols)])
 assert cv.imwrite(str(out/'contact.jpg'),sheet,[1,92])
 m.update(source_sha256=r['sha256'],image_indices=ids,image_columns=cols,image_sha256=hashlib.sha256((out/'contact.jpg').read_bytes()).hexdigest(),elapsed_s=time.monotonic()-t)
 dump(out/'motion.json',m)
 print(eid,n,flush=True)
 return dict(episode_id=eid,frames=n,elapsed_s=m['elapsed_s'],source_sha256=r['sha256'])
if __name__=='__main__':
 t=time.time()
 with ProcessPoolExecutor(5) as pool:v=list(pool.map(prep,prioritized()))
 dump(ROOT/'results/motion.json',dict(start=t,wall_s=time.time()-t,frames=sum(r['frames']for r in v),episodes=v))
