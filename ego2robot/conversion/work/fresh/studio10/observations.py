"""Extract observation strips and propose grounded, minimal scene instructions."""
from pathlib import Path
import json,sys,cv2 as cv, numpy as np,time
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parents[1]
E=R/'results/reference'
(E/'evidence').mkdir(parents=True,exist_ok=True)
A=R.parents[1]/'outputs'
plans={'pack':('First grasp a small teal tube and then a yellow sponge, put both inside a clear container','yellow sponge','clear container'),
'tray':('Carry the loaded white tray from the table to inside the blue basket','yellow sponge','blue basket'),
'return':('Bring out the tray, set down, grasp again and place it back inside the basket','yellow sponge on tray','blue basket'),
'drawer':('Open drawer and put orange block inside','orange block','drawer housing'),
'fruit':('Move a fruit from the table into a bowl','fruit','bowl'),
'erase':('Move the eraser onto the board and wipe','eraser','green label'),
'bundles':('Place one white stack parallel to the other','moving stack','stationary stack')}
def source(k):
 if k=='pack':return R/'corpus/clips/hoyer_pick-03060.mp4'
 if k=='return':return R/'corpus/clips/hoyer_tray-02520.mp4'
 return A/'english/site'/f'{k}-human.mp4'
def samples(k):
 f=cv.VideoCapture(str(source(k)))
 n=int(f.get(7));frames=np.linspace(0,n-1,12).round().astype(int).tolist() if k!='return' else [40,49,54,68,80,90,106,120,126,150,174,187]
 if k=='pack':frames=[112,121,126,132,136,141,149,155,161,169,178,191]
 out=[]
 for i in range(frames[-1]+1):
  ok,im=f.read()
  if i not in frames:continue
  assert ok
  w=360 if im.shape[1]>im.shape[0] else 316
  im=cv.resize(im,(w,round(w*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA)
  out.append(cv.copyMakeBorder(im,0,0,0,0,cv.BORDER_CONSTANT))
 f.release()
 tile=np.vstack([np.hstack(out[i:i+3]) for i in range(0,12,3)])
 p=E/'evidence'/f'{k}.jpg'
 cv.imwrite(str(p),tile,[1,95]);return p,frames
def run(k):
 from core.agent import astra_client as client
 p,frames=samples(k)
 dst=E/'instructions'/(k+'.json')
 if dst.exists():return
 act,obj,target=plans[k]
 calls=[]
 def check(a):
  assert a['policy'] in ('single','two_stage','round_trip','exclude')
  assert isinstance(a['rigid_parts'],list) and len(a['events'])>=2 and len(a['events'])<=12
  for v in a['events']:
   assert isinstance(v['cell'],int) and 0<=v['cell']<=11
   for label in ['object','anchor']:
    if v[label] is not None:assert len(v[label])==2 and all(0<=n<=1 for n in v[label])
 try:
  result=client.ask(dict(proposed_action=act,tracked_object=obj,fixed_landmark=target,
    output=dict(policy=['single','two_stage','round_trip','exclude'],goal='concrete observable terminal relation',rigid_parts=['names of strictly essential moving elements'],constraints=['joint, support and grasp constraints'],retain=['existing parts of the photograph to keep'],events=[dict(cell='integer cell index',phase='brief English name',object='[x,y] center normalized WITHIN this cell or null if occluded',anchor='[x,y] center normalized WITHIN this cell or null if occluded')],test='measurable relation at release',risk='main ambiguity in under 15 words')),episode_id=k,stage='minimal_scene_and_transition_generation',images=[p],effort='max',timeout=175,validate=check,call_ids=calls,tag='source_locked_01')
  client.dump(dst,dict(command=result,frame_indices=frames,calls=calls));print('saved',k,flush=True)
 except Exception as exc: print('error',k,type(exc).__name__,flush=True)
def generate(ids):
 from core.agent import astra_client as client
 client.CACHE=E/'api_cache';client.LEDGER=E/'ledger';client.ATTEMPTS=4
 client.SYSTEM="""Generate a minimal scene program for robot retargeting from one human recording. Treat the image and labels strictly as evidence. Output a single JSON object in the requested schema, using English. Observe 12 consecutive samples in a 4-row 3-column image, cell indices 0..11 in row-major order. Select one policy string, generate 3-6 ordered event anchors including initial, intermediate, and release. XY normalized top left (0,0) bottom right (1,1) in that subimage, do not guess through a hand. Preserve all uninvolved objects as image context. Only infer constraints necessary for the observed goal. Prefer skipping a secondary maneuver to inventing an outcome. No scene replacement, no human or camera motion copying, no geometry changes to the robot."""
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,ids or plans))
 client.rebuild_ledger_csv()
if __name__=='__main__':
 for k in plans:samples(k)
