"""Wide view of the frozen physics state. Changes lighting, materials and camera only."""
from pathlib import Path
import json,numpy as np,cv2 as cv,sys,time,os
import mujoco as mj,imageio_ffmpeg as ff
R=Path(__file__).resolve().parents[1];S=Path(os.environ.get('E2R_EXPANDED',R/'motion'));local=R/'lab12/wide'
local.mkdir(parents=True,exist_ok=True)
cv.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def video(k,preview=False,detail=False):
 t=time.monotonic();p=S/k
 info=read(p/'task_analysis.json');n=info['frames'];hz=info['hz']
 dest=local/(k+'.mp4')
 if dest.exists()and not preview:return
 z=np.load(p/'motion.npz');q=z['qpos'];m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m)
 dual=len(info['arms'])==2
 camera=mj.MjvCamera();mj.mjv_defaultCamera(camera);camera.type=mj.mjtCamera.mjCAMERA_FREE
 camera.lookat[:]=[.376,0,.255] if dual else [.354,-.103,.24]
 camera.distance=1.72 if dual else 1.6
 camera.azimuth=6 if dual else -14;camera.elevation=-29 if dual else -32
 if k in ['batter_in','batter_out','eggs','polish']:
  camera.lookat[:]=[.312,0,.23];camera.distance=1.64;camera.azimuth=113;camera.elevation=-30
 m.vis.global_.fovy=40
 m.vis.quality.shadowsize=1024;m.vis.quality.offsamples=4
 m.vis.headlight.ambient[:]=[.49,.50,.51];m.vis.headlight.diffuse[:]=[.39,.38,.37];m.vis.headlight.specular[:]=[.14,.14,.14]
 if k.startswith('hoyer')or k in ['pack','return','redcap','tallcap']:
  m.geom('table').rgba[:]=[.61,.65,.64,1] if k not in ('redcap','tallcap')else[.48,.39,.32,1]
 bg=np.uint8(np.linspace([202,215,215],[119,143,148],432))[:,None,:]
 if not preview:
  gen=ff.write_frames(str(local/(k+'.part.mp4')),(768,432),fps=hz,pix_fmt_in='rgb24',codec='libx264',quality=None,output_params=['-threads','1','-preset','veryfast','-crf','20','-movflags','+faststart'])
  gen.send(None)
 with mj.Renderer(m,width=768,height=432,max_geom=2400) as ctx:
  for i in ([info['poster']] if preview else range(n)):
   d.qpos[:]=q[i];mj.mj_fwdPosition(m,d)
   ctx.update_scene(d,camera='top' if detail else camera)
   im=ctx.render()
   mask=cv.inRange(im,(0,0,0),(0,0,0))
   cv.copyTo(np.broadcast_to(bg,im.shape),mask,im)
   if preview:cv.imwrite(str(local/(k+'.jpg')),im[:,:,::-1]);break
   gen.send(im)
 if not preview:
  gen.close();tmp=local/(k+'.part.mp4')
  v=cv.VideoCapture(str(tmp),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]);j=0;assert abs(v.get(5)-hz)<.01
  while v.grab():j+=1
  v.release();assert j==n;tmp.replace(dest)
 print(k,n,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
 ids=[x['id']for x in read(S/'manifest.json')['tasks']]
 if sys.argv[1:]==['kitchen']:
  local=R/'lab12/kitchen';local.mkdir(exist_ok=True,parents=True)
  for k in ('eggs','batter_in','batter_out'):video(k,False,True)
 elif sys.argv[1:]==['preview']:
  ids=['hoyer_reorient-03060','batter_in','hoyer_pick-03810','hoyer_tray-03300','fruit','tallcap','polish','drawer','erase','redcap']
  for k in ids:video(k,True)
  cv.imwrite(str(local/'sample.jpg'),np.vstack([np.hstack([cv.resize(cv.imread(str(local/(k+'.jpg'))),(354,199)) for k in ids[i:i+2]])for i in range(0,len(ids),2)]))
 else:
  if len(sys.argv)>2:ids=ids[int(sys.argv[1])::int(sys.argv[2])]
  for k in ids:video(k)
