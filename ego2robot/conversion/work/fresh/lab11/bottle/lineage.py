"""Read-only end-to-end file and timeline audit for the archived recordings."""
from pathlib import Path
import hashlib,csv,json,cv2 as cv,numpy as np
D=Path(__file__).resolve().parent
F=D.parents[1];base=F.parents[1];out=base/'outputs';archive=out/'Ego2Robot_Expanded';corpus=F/'corpus'
S=json.loads((corpus/'sources.json').read_text())
manifest=list(csv.DictReader((corpus/'manifest.csv').open()))
cv.setNumThreads(1)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,size,images=True):
 cap=cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2]);assert cap.isOpened()
 n=int(cap.get(7));fps=cap.get(5);pts=[]
 arr=np.empty((n,size[1],size[0],3),np.uint8) if images else None
 meta=dict(file=str(p.relative_to(base)),sha256=digest(p),frames=n,hz=fps,width=int(cap.get(3)),height=int(cap.get(4)))
 for i in range(n):
  assert cap.grab();pts.append(cap.get(0))
  if images:
   ok,img=cap.retrieve();assert ok
   arr[i]=cv.resize(img,size,interpolation=cv.INTER_AREA)
 assert not cap.grab()
 cap.release();meta['pts_max_error_ms']=float(np.max(np.abs(np.array(pts)-np.arange(n)*1000/fps)))
 return arr,meta
def compare(a,b,ids):
 assert len(a)==len(ids)
 e=np.array([cv.absdiff(img,b[j]).mean()for img,j in zip(a,ids)])
 return dict(mean=float(e.mean()),p99=float(np.percentile(e,99)),max=float(e.max()),worst_output=int(np.argmax(e)),worst_input=int(ids[e.argmax()]))
def temporal(a,b,ids):
 errors=np.array([[cv.absdiff(img,b[max(0,min(j+lag,len(b)-1))]).mean()for img,j in zip(a,ids)]for lag in range(-2,3)])
 return dict(offsets_frames=[-2,-1,0,1,2],mean_absolute_error=errors.mean(1).tolist(),count_center_best=int((errors[2]<=errors.min(0)).sum()))
def verify(task,key,size):
 folder=archive/task;meta=S[key];clips=sorted([r for r in manifest if r['episode_id'].startswith(key+'-')],key=lambda r:int(r['source_start_frame']))
 raw,source=read(base/meta['local_path'],size)
 assert source['sha256']==meta['sha256']
 result=dict(source=source,source_url=meta['source_url'],comparison_size=size)
 members=[];offset=0;decoded=[];seams=[]
 for row in clips:
  lo,hi=int(row['source_start_frame']),int(row['source_end_frame'])
  assert lo==offset and row['source_url']==meta['source_url']
  arr,h=read(corpus/row['local_path'],size)
  assert h['sha256']==row['sha256'] and len(arr)==hi-lo+1==int(row['frames']) and source['hz']==h['hz']
  idx=np.arange(lo,hi+1)
  members.append(dict(id=row['episode_id'],start=lo,end=hi,metadata=h,versus_original=compare(arr,raw,idx),offset_test=temporal(arr,raw,idx)))
  offset=hi+1;decoded.append(arr)
 joined=np.concatenate(decoded)
 for row in members[1:]:
  x=row['start'];ii=np.arange(x-8,x+8)
  seams.append(dict(cut_before=x,plus_minus_eight=temporal(joined[ii],raw,ii),two_edge_frame_mae=compare(joined[x-1:x+1],raw,[x-1,x])))
 result.update(clips=members,source_frames_outside_corpus=len(raw)-len(joined),boundaries=seams,corpus_all_vs_raw=compare(joined,raw,np.arange(len(joined))))
 if task=='polish':
  trans,tmeta=read(out/'expansion/08_long/source/ego_source.mp4',size)
  old_meta=json.loads((out/'expansion/08_long/source/source.json').read_text())
  assert old_meta['sha256_before_transcode']==meta['sha256'] and old_meta['url']==meta['source_url'] and len(trans)==len(raw)
  result.update(continuous_copy=tmeta,continuous_vs_raw=compare(trans,raw,np.arange(len(raw))),
     continuous_tail_vs_raw=compare(trans[len(joined):],raw,np.arange(len(joined),len(raw))),tail_frame_to_frame_differences=[float(cv.absdiff(raw[i],raw[i-1]).mean()) for i in range(len(joined),len(raw))])
  log=out/'expansion/08_long/motion.json'
 else:log=out/'research/14_transfer/first_pass/ep0003/eef_trajectory.json'
 human,hmeta=read(folder/'human.mp4',size)
 _,robot=read(folder/'robot_reconstructed.mp4',size,False)
 mm=np.load(folder/'motion.npz')
 ix=mm['source_frame_idx'];orig=json.loads(log.read_text());pub=json.loads((folder/'eef_trajectory.json').read_text())
 original_ix=np.array([r['source_frame_idx']for r in orig])
 assert np.array_equal(ix,[r['source_frame_idx']for r in pub])
 if task=='tallcap':
  clocks=json.loads((base/'work/showcase/tallcap/notes.json').read_text())
  assert clocks['source_sha256']==source['sha256']
  assert np.array_equal(original_ix,clocks['training_source_frame_idx'])
  assert np.array_equal(ix,clocks['display_source_frame_idx'])
  anchors=np.array(json.loads((folder/'clock.json').read_text())['knots'])
  assert np.array_equal(anchors,clocks['display_knots_robot_to_source'])
  assert np.array_equal(ix[anchors[:,0]],anchors[:,1])
  result['clock_provenance']=dict(mapping='display_source_frame_idx',old_mapping='training_source_frame_idx',anchor_count=len(anchors),old_clock_changed_frames=int((original_ix!=ix).sum()),mean_delta=float(abs(original_ix-ix).mean()),max_delta=int(np.max(abs(original_ix-ix))),human_vs_old_reference=compare(human,raw,original_ix))
 else:
  assert np.array_equal(original_ix,ix)
 assert np.allclose(mm['timestamp_s'],np.arange(len(ix))/robot['hz']) and len(ix)==robot['frames']==len(human) and hmeta['hz']==robot['hz']
 assert ix.min()>=0 and ix.max()<len(raw) and np.all(np.diff(ix)>=0)
 valid=ix<len(joined);tail=~valid
 result.update(human=hmeta,robot=robot,human_vs_raw=compare(human,raw,ix),human_vs_manifest_clips=compare(human[valid],joined,ix[valid]),human_lag_test=temporal(human,raw,ix),
   source_first=int(ix[0]),source_last=int(ix[-1]),mapped_distinct=len(np.unique(ix)),source_stride_histogram={str(int(k)):int(v)for k,v in zip(*np.unique(np.diff(ix),return_counts=True))},
   first_hold_frames=int((ix==ix[0]).sum()),last_hold_frames=int((ix==ix[-1]).sum()),source_time_seconds=float((ix[-1]-ix[0])/source['hz']),
   output_span_seconds=float((len(ix)-1)/robot['hz']))
 if tail.any():
  result.update(output_tail_start=int(np.flatnonzero(tail)[0]),output_tail_count=int(tail.sum()),tail_source_frames_used=np.unique(ix[tail]).tolist(),
    tail_robot_to_source=ix[tail].tolist(),tail_vs_raw=compare(human[tail],raw,ix[tail]),human_vs_continuous=compare(human,trans,ix))
 else:
  mapping=json.loads((out/'research/14_transfer/first_pass/ep0003/clock_map.json').read_text())
  result['original_clock_map_anchors']=len(mapping);result['max_original_clock_anchor_delta']=max(abs(int(original_ix[t['robot_frame']])-t['source_frame']) for t in mapping)
 result['passes']=all(m['offset_test']['mean_absolute_error'][2]==min(m['offset_test']['mean_absolute_error'])for m in members) and result['human_vs_raw']['mean']<3
 (D/(task+'_lineage.json')).write_text(json.dumps(result,indent=2)+'\n')
 print(task,{k:v for k,v in result.items() if k not in ('clips','boundaries','source','human','robot','source_url','continuous_copy','tail_robot_to_source','tail_frame_to_frame_differences')},flush=True)
if __name__=='__main__':
 verify('tallcap','smartdeer_03',(128,96))
 verify('polish','galafinger_00',(128,72))
