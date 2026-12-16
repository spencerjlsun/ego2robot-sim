"""Render the recorded 200 mm setback trial for bottle 03060.
The camera and lighting use studio12/wide.py single-arm settings.
"""
from bottles import *
import imageio_ffmpeg as ff
import cv2 as cv
cv.setNumThreads(1)
ID='hoyer_reorient-03060'
W,H=960,540
def run(args):
 k=ID;out=args.out;dest=args.dest;dest.mkdir(exist_ok=True,parents=True)
 trial=next(r for r in csv.DictReader((out/'bottles.csv').open())if r['id']==k and r['robot']=='iiwa' and float(r['setback_m'])==.2)
 assert trial['task_and_motion']=='True'
 src=out/'states'/f'{k}_object_iiwa_200.npz';z=dict(np.load(src,allow_pickle=False))
 c=Clip(args.source/k);relocate(c,.2)
 assert c.hash==trial['motion_sha256'] and digest(c.p/'scene.xml')==trial['source_scene_sha256']
 m=transplant(c,False);d=mj.MjData(m)
 camera=mj.MjvCamera();mj.mjv_defaultCamera(camera);camera.type=mj.mjtCamera.mjCAMERA_FREE
 camera.lookat[:]=[.354,-.103,.24];camera.distance=1.6;camera.azimuth=-14;camera.elevation=-32
 m.vis.global_.fovy=40;m.vis.global_.offwidth=W;m.vis.global_.offheight=H
 m.vis.quality.shadowsize=2048;m.vis.quality.offsamples=4
 m.vis.headlight.ambient[:]=[.49,.50,.51];m.vis.headlight.diffuse[:]=[.39,.38,.37];m.vis.headlight.specular[:]=[.14,.14,.14]
 m.geom('table').rgba[:]=[.61,.65,.64,1]
 bg=np.uint8(np.linspace([202,215,215],[119,143,148],H))[:,None,:]
 frames=[0,50,102,148,185,225,280,314]
 poster=[];t=time.monotonic()
 if not args.preview:
  gen=ff.write_frames(str(dest/(k+'.part.mp4')),(W,H),fps=30,pix_fmt_in='rgb24',codec='libx264',quality=None,macro_block_size=1,output_params=['-threads','1','-preset','veryfast','-crf','16','-movflags','+faststart','-metadata','artist=Jianli Sun'])
  gen.send(None)
 errors=[]
 with mj.Renderer(m,width=W,height=H,max_geom=2400) as ctx:
  for i in (frames if args.preview else range(c.n)):
   d.qpos[:]=z['qpos'][i];mj.mj_fwdPosition(m,d)
   errors.append(np.linalg.norm(d.site('tcp').xpos-z['tcp'][i]))
   ctx.update_scene(d,camera=camera);im=ctx.render()
   mask=cv.inRange(im,(0,0,0),(0,0,0));cv.copyTo(np.broadcast_to(bg,im.shape),mask,im)
   if i in frames:
    poster.append(cv.resize(im[:,:,::-1],(480,270),interpolation=cv.INTER_AREA))
    if i==148:cv.imwrite(str(dest/(k+'.jpg')),im[:,:,::-1],[1,96])
   if not args.preview:gen.send(im)
 assert max(errors)<1e-8
 cv.imwrite(str(dest/'review.jpg'),np.vstack([np.hstack(poster[j:j+2])for j in range(0,len(poster),2)]),[1,94])
 if not args.preview:
  gen.close();tmp=dest/(k+'.part.mp4');p=dest/(k+'.mp4')
  cap=cv.VideoCapture(str(tmp),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
  assert cap.isOpened() and abs(cap.get(5)-30)<1e-5 and int(cap.get(3))==W and int(cap.get(4))==H
  n=0
  while cap.grab():n+=1
  cap.release();assert n==c.n;tmp.replace(p)
  write(dest/'readback.json',dict(id=k,robot='KUKA LBR iiwa 14 with Panda hand',setback_m=.2,frames=n,hz=30,width=W,height=H,match_tcp_m=max(errors),state_sha256=digest(src),movie_sha256=digest(p),wall_s=time.monotonic()-t,source_md=trial))
 print(k,c.n,round(time.monotonic()-t,2))
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--source',type=Path,default=SOURCE)
 parser.add_argument('--out',type=Path,default=ROOT/'results/study12/transfer')
 parser.add_argument('--dest',type=Path,default=ROOT/'lab12/iiwa')
 parser.add_argument('--preview',action='store_true')
 run(parser.parse_args())
