"""Deterministic, offline render and motion export. Uses only the selected source windows."""
from env8 import *
from preview import clean,frame
from agent.timeline import safe_plan,RATE
from agent.draw import Renderer
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
import imageio_ffmpeg,time,csv,subprocess,hashlib,math,argparse
class Encoder:
 def __init__(self,p,w,h,rate=RATE,crf=18):
  self.p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-y','-v','error','-filter_threads','1','-f','rawvideo','-pixel_format','bgr24','-s',f'{w}x{h}','-r',str(rate),'-i','pipe:0','-an','-c:v','libx264','-crf',str(crf),'-pix_fmt','yuv420p','-preset','veryfast','-threads','1','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
 def put(self,a):self.p.stdin.write(np.ascontiguousarray(a).tobytes())
 def close(self):
  self.p.stdin.close()
  if self.p.wait():raise RuntimeError('encoder failed')
def quat(R):
 q=Rotation.from_matrix(R.reshape(-1,3,3)).as_quat().reshape(*R.shape[:-2],4)
 signs=np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1)
 q[1:]*=np.cumprod(signs,axis=0)[...,None]
 return q
def phase(a,i,mode):
 if a[i]>.86:return 'tool_contact' if mode=='tool' else 'manipulate'
 if a[i]>.05:return 'grasp' if a[i]>a[max(0,i-1)] else 'release'
 if max(a[:i],default=0)>.86:return 'retreat' if max(a[i:])<.86 else 'reposition'
 return 'approach'
def csvdump(p,rows):
 with p.open('w',newline='')as h:
  c=csv.DictWriter(h,list(rows[0]));c.writeheader()
  for row in rows:c.writerow({k:json.dumps(v,default=lambda a:a.tolist(),separators=(',',':')) if isinstance(v,(list,dict,tuple,np.ndarray)) else v for k,v in row.items()})
def dump(out,g,m,s,f,q,e,d,trials,j,clip):
 metrics,speeds,np0,na0,gp,ga,ap,ar=d
 rows=[];x=f.X;gr=quat(f.axes);nr=quat(na0)
 po,ro=f.object();oo=quat(ro);stages=[];labels=[];events=[]
 for i in range(len(q)):
  p=phase(f.grip,i,g['mode']);labels.append(p)
  if not stages or stages[-1]['phase']!=p:stages.append(dict(phase=p,start_frame=i,source_start=float(x[i])))
  stages[-1].update(end_frame=i,source_end=float(x[i]))
  for b in range(f.spec.arms):
   r=f.closures[:,b];contact=bool(r[i]>.86);event=i==0 or (r[i-1]>.86)!=contact
   if event:events.append(dict(arm=b,frame=i,source_frame=int(round(x[i])),state=('active_at_start'if i==0 else 'on')if contact else ('open_at_start'if i==0 else 'off')))
   a=np0[i,b];aq=nr[i,b]
   tag='registered_tool_path' if g['mode']=='tool' else 'independent_jaws' if f.spec.arms>1 else 'object_pose_tracking'
   rows.append(dict(frame_idx=i,timestamp_s=i/RATE,arm=b,source_frame_idx=int(round(x[i])),source_time_s=float(x[i]/m['fps']),phase=phase(r,i,g['mode']),contact_flag=contact,pos_xyz_base=a,quat_xyzw_base=aq,gripper_width_m=float(f.jaws[i,b]),gripper_cmd=('hold'if contact or g['mode']=='tool' else 'open' if r[i]<.08 else 'close' if i and r[i]>r[i-1] else 'open'),pos_xyz_cam=f.V@(a-f.eye),is_corrected_from_human=True,correction_tag=tag,target_xyz_base=f.goals[i,b],target_quat_xyzw_base=gr[i,b],hand_qpos=q[i,s.indices(s.fingers[b])],pos_xyz_world=ap[i,b],base_xyyaw=f.base[i],joint_angles_rad=q[i,s.indices(s.arms[b])],object_xyz_base=po[i],object_quat_xyzw=oo[i],ik_error_m=e[i,0]))
 write(out/'eef_trajectory.json',rows);csvdump(out/'eef_trajectory.csv',rows)
 np.savez_compressed(out/'replay.npz',time_s=np.arange(len(q))/RATE,qpos=q,source_frame=x,object_xyz=po,object_rotation=ro,tcp_target=f.native,fk_xyz=np0,fk_rotation=na0,tcp_rotation=f.axes,nominal_width=f.jaws,base=f.base,arm_speed=speeds,ik_error=e)
 baseline=read(ROOT/'results/exp1_episodes'/g['eid']/'SelectiveWorldSpec.json')
 bs=baseline['selective_partition']['active_3d_objects']
 report=dict(inference_signature=g['source_signature'],review_ids=g['review_ids'],component_count=len(g['parts']),estimated_dimensions_m=g['physical_dims_m'],mechanism=g['source_mode'],episode=g['eid'],title=g['title'],subject=g['subject'],action=g['action'],annotations=g['notes'],source={k:CASES[g['eid']][k] for k in ['source','family','license','url']},source_fps=m['fps'],sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),source_frames=m['frames'],source_interval=[g['start'],g['end']],plate_frame=g['ref'],fps=RATE,layout='one row per arm per output frame',units='m, rad, s, xyzw',model='Articulated MuJoCo robot following planned kinematics. Object motion and contact states are inferred from source evidence.',base='X forward, Y left, Z up. Common cell frame before chassis motion. Arm radii use mount centers.',camera='pinhole +X screen right, +Y down, +Z forward, K in original pixels',K=f.K,eye=f.eye,world_to_camera_rotation=f.V,mounts=s.world['base_mounts'],robot=f.r,arm_joints=s.arms,qpos_names=[s.model.joint(i).name for i in range(s.model.njnt)],eef_sites=s.sites,hand_joints=s.fingers,native_only=True,contact_events=events,stages=stages,plan_reference='scene_plan.json')
 write(out/'task_analysis.json',report)
 write(out/'scene_plan.json',f.g)
 info=trials[j]
 def item(why,fix):
  return dict(original_human_behavior=g['action'],robot_conflict_reason=why,corrected_robot_strategy=fix,affected_time_range=[float(x[0]/m['fps']),float(x[-1]/m['fps'])])
 log=[item('A family template discards appearance, contact order or moving parts.',g['subject']+'. '+g['notes']),item('A human palm and a mounted wrist occlude different portions of the source view.',f'Use {f.r}, its native hand and a fixed table or chassis camera. The selected mounting pitch is {info["incline"]} degrees.'),item('Direct timing can exceed joint, grip rotation or translation limits.',f'Apply {metrics["retiming_passes"]} local timing passes, then solve IK again. Source and output share the same monotone map.')]
 write(out/'motion_correction_log.json',dict(interpretation_subject=baseline.get('plan',{}).get('subject'),interpreted_objects=[b['name']for b in bs],source_action=CASES[g['eid']]['task'],corrections=log,mount_candidates=trials,choice=j))
 return labels
def subtitle(a,text,x,y,sz=.54,color=(243,242,239)):
 cv.putText(a,text,(x,y),cv.FONT_HERSHEY_SIMPLEX,sz,color,1,cv.LINE_AA)
def render(k):
 start=time.time();g,m,mod,clip=load(k)
 s,f,q,e,d,trials,j=safe_plan(g,m);g=f.g;metrics=d[0];assert g.get('review_ids')
 out=OUT/'episodes'/k;out.mkdir(exist_ok=True,parents=True)
 labels=dump(out,g,m,s,f,q,e,d,trials,j,clip)
 W=m['width'];H=m['height'];wide_size=(960,540)
 # Retain the original camera aspect, also for portrait input.
 cam=Renderer(s,f,mod,W,H);wide=cam if (W,H)==wide_size else Renderer(s,f,mod,*wide_size)
 v=cv.VideoCapture(str(clip));ref=frame(v,g['ref']);plate,pm=mod.temporal_plate(g,clip,m,ref);v.set(1,g['start']);cursor=g['start']-1
 cv.imwrite(str(out/'reference.jpg'),ref);cv.imwrite(str(out/'plate.png'),plate);cv.imwrite(str(out/'repair_mask.png'),pm)
 writers=[Encoder(out/(n+'.mp4'),w,h)for n,w,h in [('human',W,H),('robot_reconstructed',W,H),('wide',*wide_size),('comparison_orig_vs_robot',W*2,H+52)]]
 diag=[];t=time.time();stills=[];poster=int(len(q)*.48)
 try:
  for i,qi in enumerate(q):
   src=int(round(f.X[i]))
   while cursor<src:
    ok,raw=v.read();cursor+=1
    if not ok:raise ValueError((k,src,cursor))
   bg,bm=(clean(mod,g,raw,src) if g.get('dynamic') else (plate,pm))
   if hasattr(mod,'reproject_plate'):bg,bm=mod.reproject_plate(k,g,bg,bm,src)
   state=s.data(qi)
   ego,mask=cam.paint(state,i,bg);overview,_=wide.paint(state,i)
   if i==poster:cv.imwrite(str(out/'poster.jpg'),ego,[1,95])
   if i in (0,len(q)//4,poster,3*len(q)//4,len(q)-1):
    stills.append(np.hstack([cv.resize(z,(352,int(352*H/W)),interpolation=cv.INTER_AREA)for z in [raw,ego]]))
   stats=[(mask==num).mean()for num in (1,2,3)]
   diag.append(dict(frame=i,source_frame=src,active_fraction=stats[0],robot_fraction=stats[1],fixture_fraction=stats[2],unmasked_plate_fraction=float(((mask==0)&(bm<20)).mean()),edited_plate_fraction=float((bm>=20).mean())))
   compare=np.full((H+52,W*2,3),(30,26,21),np.uint8);compare[:H,:W]=raw;compare[:H,W:]=ego
   pos=d[2][i,0]
   subtitle(compare,f'SOURCE    /   {src/m["fps"]:.2f} s',16,H+29,.58)
   subtitle(compare,labels[i].upper().replace('_',' '),W+15,H+21,.53,(193,218,93))
   subtitle(compare,('LEFT  ' if f.spec.arms==2 else '')+'TCP    %+.3f   %+.3f   %+.3f  m'%tuple(pos),W+15,H+42,.48)
   cv.line(compare,(0,H),(int(2*W*(i+1)/len(q)),H),(193,218,93),2)
   for wr,img in zip(writers,(raw,ego,overview,compare)):wr.put(img)
 finally:
  v.release()
  for wr in writers:wr.close()
 cv.imwrite(str(out/'checkpoints.jpg'),np.vstack(stills),[1,91])
 csvdump(out/'visibility.csv',diag)
 metrics.update(start_unix=start,mode='object-keyed kinematic replay',source_unique_frames=len(set(x['source_frame']for x in diag)),video_seconds=len(q)/RATE,solver_export_s=t-start,render_encode_s=time.time()-t,wall_s=time.time()-start,extra_conversion_api_tokens=0,extra_conversion_api_usd=0)
 for a in list(diag[0])[2:]:metrics[a]=float(np.mean([h[a]for h in diag]))
 metrics['robot_p95_fraction']=float(np.percentile([a['robot_fraction']for a in diag],95))
 metrics['max_frame_skip']=int(max(np.diff([x['source_frame']for x in diag])))
 write(out/'validation.json',metrics)
 print(k,len(q),round(metrics['wall_s'],2),'max (p95) arm',round(metrics['robot_p95_fraction'],2),'plate',round(metrics['unmasked_plate_fraction'],2),flush=True)
 return metrics
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('episodes',nargs='*');parser.add_argument('--workers',type=int,default=3);parser.add_argument('--tag',default='full');args=parser.parse_args()
 jobs=[list(CASES)[int(k)] if k.isdigit() else k for k in args.episodes]or list(CASES)
 t=time.time()
 with ProcessPoolExecutor(args.workers)as pool:rows=list(pool.map(render,jobs))
 write(OUT/('run_'+args.tag+'.json'),dict(start_unix=t,wall_s=time.time()-t,episodes=jobs,workers=args.workers,conversion_api_tokens=0,conversion_api_usd=0))
