"""Independently recompile case files, compare pose samples and decoded central frames."""
from env8 import *
from agent.timeline import plan
from agent.draw import Renderer
from preview import clean,frame
from concurrent.futures import ProcessPoolExecutor
def test(eid):
 g,m,mod,c=load(eid);root=OUT/'episodes'/eid
 source=cv.VideoCapture(str(c));r=cv.VideoCapture(str(root/'robot_reconstructed.mp4'));w=cv.VideoCapture(str(root/'wide.mp4'))
 ar=np.load(root/'replay.npz')
 s,f,q,e,d,trials,idx=plan(g,m)
 if len(q)!=len(ar['qpos']):
  print('length difference',eid,len(q),len(ar['qpos']),flush=True);return dict(episode=eid,match=False)
 i=int(len(f.X)*.48);z=int(round(f.X[i]));ref=g['ref']if not g.get('dynamic') else z
 bg,mask=clean(mod,g,frame(source,ref),ref)
 if hasattr(mod,'reproject_plate'):bg,mask=mod.reproject_plate(eid,g,bg,mask,z)
 a=Renderer(s,f,mod,m['width'],m['height']);b=Renderer(s,f,mod,960,540)
 dx=float(np.max(abs(q-ar['qpos'])));dt=float(np.max(abs(f.X-ar['source_frame'])))
 raw,_=a.paint(s.data(q[i]),i,bg);wide,_=b.paint(s.data(q[i]),i)
 ego=float(cv.absdiff(raw,frame(r,i)).mean());full=float(cv.absdiff(wide,frame(w,i)).mean())
 for clip in (r,w,source):clip.release()
 good=dx<1e-5 and dt<1e-5 and ego<6 and full<6
 print(eid,good,'%.6g %.5g %.3f %.3f'%(dx,dt,ego,full),flush=True)
 return dict(episode=eid,match=good,max_qpos_difference=dx,source_frame_difference=dt,frame=i,ego_frame_mae_8bit=ego,wide_frame_mae_8bit=full)
if __name__=='__main__':
 with ProcessPoolExecutor(3)as pool:checks=list(pool.map(test,CASES))
 write(OUT/'reproducibility.json',checks)
