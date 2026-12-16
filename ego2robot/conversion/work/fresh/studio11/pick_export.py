"""Validate both MP4 containers and final object evidence before exposing any summary."""
from pick import *
import shutil
names={
156:'Parallel pickup on opposite sides',
510:'Packing two lengthwise objects',
900:'Reorienting a crosswise tube',
1260:'Packing from diagonal starts',
1620:'Turning the sponge across the box',
1980:'Loading with the sponge on the left',
2340:'Rolling the sponge beside a tube',
2700:'Staggered pickup in a narrow workspace',
3450:'Separating two neighboring grasps',
3810:'Packing over the rear rim',
4140:'Bringing in a diagonally placed sponge',
4500:'Turning two objects across the box',
4860:'Returning two items from the back edge',
5250:'Turning the sponge from the right',
5640:'Rotating a horizontal tube',
6000:'Placing the sponge at an angle',
6360:'Aligning two front-to-back placements',
6720:'Laying the sponge across the right side'}
def export(k):
 out=LAB/str(k);dest=folder(k)
 read=lambda key:json.loads((out/(key+'.json')).read_text())
 gate=read('gate');assert gate['passed']
 rows=read('eef_trajectory');n=len(rows)
 times=np.array([q['source_frame_idx']for q in rows])
 leg=read('fit')
 assert [times[0],times[-1]]==list(windows[k])
 if np.diff(times).max()>1:
  # Preserve every input frame through the reach, maintaining the grasp and release anchors.
  from pick_photo import encode
  keys=read('waypoints')
  for idx in range(1,len(keys)):
   keys[idx][2]=min(keys[idx][2],keys[idx-1][2]+keys[idx][0]-keys[idx-1][0])
  src=np.interp(np.arange(n),[e[0]for e in keys],[e[2]for e in keys])
  times=np.rint(src).astype(int)
  raw=frames(k,list(range(windows[k][0],windows[k][1]+1)))
  video=encode(out/'human_retimed.mp4')
  for f,row,num in zip(src,rows,times):
   row.update(source_frame_idx=int(num),source_time_s=float(f/30));video.send(raw[num-windows[k][0]][:,:,::-1].copy())
  video.close();(out/'human_retimed.mp4').replace(out/'human.mp4')
  B.write(out/'eef_trajectory.json',rows);B.write(out/'waypoints.json',keys)
  with np.load(out/'state.npz')as z:saved={key:z[key]for key in z.files}
  saved['source_frame']=src
  np.savez_compressed(out/'state.npz',**saved)
 assert np.all(np.isin(np.diff(times),[0,1])),np.diff(times).max()
 assert len(read('object_states'))==n
 names1=['human.mp4','robot_reconstructed.mp4']
 for video in names1:
  cap=cv.VideoCapture(str(out/video),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
  assert cap.isOpened() and abs(cap.get(5)-30)<1e-5 and int(cap.get(7))==n
  assert all(cap.grab()for _ in range(n)) and not cap.grab()
  cap.release()
 visible=np.array(read('visible'));assert len(visible)==n
 gate['checks']['visible_source_and_end']=visible[[0,-1],0:2].min()>120
 gate['metrics']['initial_and_final_visible_pixels']=visible[[0,-1],:2]
 gate['metrics']['view_registration_error_px']=np.linalg.norm(np.array(leg['observed_bin_quad'])-leg['projected_bin_quad'],axis=1)
 program=R/'results/expanded/proposals'/(eid(k)+'.json')
 if program.exists():
  prop=json.loads(program.read_text())
  gate['proposal_basis']=dict(frames=prop.get('frames'),source_goal=prop['program'].get('goal'),observed_window=list(windows[k]))
 index={o:next(i for i,q in enumerate(rows)if q['phase']==o+'_release')for o in ('sponge','tube')}
 first=events[k][-1]
 gate['checks']['ordered_release']=(index['sponge']<index['tube'])==(first==0)
 gate['checks']['commands_at_carry']=all(q[side]['gripper_cmd']=='hold'for q in rows if q['phase']=='lift' for side in B.SIDES)
 gate['passed']=all(gate['checks'].values())
 assert gate['passed'],gate['checks']
 side='left'if leg['sponge']['xy'][1]>0 else 'right'
 other='left'if side=='right'else 'right'
 goal=f'Place the yellow sponge on the {side} and the teal tube on the {other} inside the clear bin, then withdraw both hands.'
 notes='The two grippers carry separate free bodies. Staggered placements keep the wrists clear of one another.'
 if k in (2700,3450):notes='The right gripper lifts the tube first to make room for the neighboring sponge grasp. Both grips overlap before placement.'
 if k==3810:notes='The right wrist clears the workspace before the left hand rolls the sponge. It settles against the tube at an angle of 48 degrees.'
 if k==2340:notes='The rigid sponge rotates at release and settles under gravity. The photographed foam can deform.'
 if k in (900,1260,5250,5640,6000,6360,6720):notes='The two hands approach the bin together in the recording. The robot staggers its descents to clear the rim.'
 if k==900:notes='The left gripper grasps 16 mm off the tube center to clear the box rim while preserving the initial placement.'
 if k==4860:notes='The sponge initially straddles the green and white panels. The interval ends before the next removal.'
 poster=min(n-1,max(index.values())+41)
 summary=dict(title=names[k],goal=goal,notes=notes,source_start=int(times[0]),source_end=int(times[-1]),arms=B.SIDES,objects=['obj_bin','obj_sponge','obj_tube'],poster=poster,elapsed_s=gate['elapsed_s']+read('camera')['render_seconds'])
 dest.mkdir(exist_ok=True,parents=True)
 for name in names1+['scene.xml','mount.json','eef_trajectory.json','object_states.json','camera.json','physics.json','state.npz','waypoints.json','fit.json']:
  shutil.copyfile(out/name,dest/name)
 B.write(dest/'gate.json',gate)
 B.write(dest/'summary.json',summary)
 print(eid(k),n,gate['passed'],flush=True)
def decisions():
 items={eid(3060):'Retain the checked reference transfer at local frames 112–191, including the two continuous grasps and the free sponge roll.'}
 for k,(a,b) in windows.items():
  ready=folder(k)/'summary.json'
  if ready.exists():
   r=json.loads(ready.read_text())
   items[eid(k)]=f'Frames {a}–{b}. '+r['goal']+' Matched free-body contacts, support and a clear endpoint.'
  else:items[eid(k)]=f'Frames {a}–{b} require final visual review before export.'
 save(LAB/'decisions.json',items)
if __name__=='__main__':
 for v in sys.argv[1:]:
  if v.isdigit():export(int(v))
 decisions()
