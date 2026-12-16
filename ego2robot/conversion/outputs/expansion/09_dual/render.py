"""Render both projected cameras from the same state arrays. All input assets local."""
from dual import HERE,SIDES,mj,np,write,sys,time,json,csv
from contextlib import ExitStack
from functools import lru_cache
from PIL import Image,ImageDraw
sys.path.insert(0,str(HERE.parent))
from foreground import *
from compare import font,SANS,MONO,ZH,PHASES
import argparse
def camera(k,view):
 if view=='wide':
  return pose([.38,0,.0],[665 if k==1 else 568,493 if k==1 else 432],3,39,0,1480,2.48 if k==1 else 2.76)
 if k==1:return pose([.30,0,.026],[653,489],6,54,-4,1470,1.21)
 return pose([.405,.105,.0275],[419,451],-7,50,-1,1700,1.43)
def names(m):
 t=np.zeros(m.ngeom+1,np.uint8)
 label={'obj_basket':5,'obj_tray':6,'obj_sponge':7,'obj_tube':8,'obj_cups':9,'obj_neighbor':10}
 for i,b in enumerate(m.geom_bodyid):
    n=m.body(b).name
    if n in label:t[i]=label[n]
    elif n.startswith(('left_','right_')):t[i]=1+int(n.startswith('right_'))*2+int(n.endswith(('hand','finger')))
    else:m.geom_group[i]=3
 return t
def shadows(k,cam,d,wide):
 sh=np.zeros((180,320),np.uint8)
 scale=.58 if wide else 1.12
 targets=[('obj_basket',190,94),('obj_tray',133,66)] if k==1 else [('obj_cups',216,27),('obj_neighbor',216,27)]
 for side in SIDES:
    point=d.body(side+'_link0').xpos
    shade(sh,pixels(cam,point),122*scale,58*scale,0,80)
    x,y,z=d.site(side+'_tcp').xpos
    shade(sh,pixels(cam,[x,y,.003]),85*scale,48*scale,0,32)
 for name,w,h in targets:
    x,y,z=d.body(name).xpos
    shade(sh,pixels(cam,[x,y,.003]),w*scale,h*scale,0 if k==1 else -6,75 if z<.055 else 39)
 return sh
@lru_cache(None)
def board(k,view,phase):
 im=Image.new('RGB',(1920,790),'#102036');d=ImageDraw.Draw(im)
 def txt(x,y,zh,en,size,color='#f6f9ff'):
    d.text((x,y),zh if ZH else en,fill=color,font=font(ZH or SANS,size),anchor='lm')
 txt(22,34,'实拍第一视角    /    '+('双手送盘入篮' if k==1 else '杯筒并排码齐'),'Human ego    /    '+('Tray into basket' if k==1 else 'Align two stacks'),26,'#F4CC8C')
 txt(984,34,'双臂 Panda    /    '+('固定全景' if view=='wide' else '原工位视角'),'Dual Panda    /    '+view.upper(),26,'#89ead0')
 txt(24,651,PHASES.get(phase,'复位' if phase=='return' else phase),phase.upper(),31)
 for dx,zh,en in [(420,'左臂','Left'),(1180,'右臂','Right')]:
    txt(dx,651,zh+'末端   /   桌面坐标系 · 米',en+' TCP   /   World · m',21,'#adbecf')
 return np.array(im)
def pair(k,view,r,ori,img,i,n):
 out=board(k,view,r['phase']).copy()
 for x,arr in [(0,ori),(960,img)]:out[70:610,x:x+960]=cv.resize(arr,(960,540),interpolation=cv.INTER_AREA)
 cv.line(out,(0,614),(round(1919*i/(n-1)),614),(125,229,193),5)
 for x,side in zip((420,1180),SIDES):
    q=r[side];g=q['gripper_width_m']*1000
    cv.putText(out,'%+.3f   %+.3f   %+.3f'%tuple(q['pos_xyz_world']),(x,713),0,.93,(241,247,249),2,16)
    cv.putText(out,'%04.1f mm    %s'%(g,'CONTACT' if q['contact_flag'] else 'FREE'),(x,759),0,.73,(130,230,199) if q['contact_flag'] else (180,195,214),1,16)
 cv.putText(out,'%05.2f / %05.2f s'%(i/30,n/30),(24,715),0,.8,(233,242,246),2,16)
 cv.putText(out,'EGO  #%d'%r['source_frame_idx'],(24,759),0,.68,(184,196,216),1,16)
 return out
def render(k,view,preview=None):
 tic=time.perf_counter();ep=HERE/f'{k:02d}';path=ep/view;path.mkdir(exist_ok=True)
 rows=json.loads((ep/'eef_trajectory.json').read_text());n=len(rows)
 state=np.load(ep/'qpos.npy')
 src=ep/'source';bg=cv.imread(str(src/'background.png'))[:,:,::-1].copy()
 m=mj.MjModel.from_xml_path(str(ep/'scene.xml'));d=mj.MjData(m)
 m.vis.global_.offwidth=W;m.vis.global_.offheight=H;m.vis.quality.offsamples=4
 cam=camera(k,view);install(m,cam)
 opt=mj.MjvOption();opt.geomgroup[3]=0;tags=names(m)
 cap=cv.VideoCapture(str(src/'clip.mp4'));j=json.loads((src/'source.json').read_text())['start_frame']-1
 err=[];seen=[];fr=[];tiles=[]
 with ExitStack() as ex:
  ctx=ex.enter_context(mj.Renderer(m,width=W,height=H))
  if not preview:
    sim=movie(path/'robot_reconstructed.mp4',(W,H),30,ex)
    paired=movie(path/'comparison_orig_vs_robot.mp4',(1920,790),30,ex)
    stream=masks(path/'labels.npz',n,ex)
  for i,r in enumerate(rows):
    if preview and i not in [0,54,n//2,n-1]:continue
    while j<r['source_frame_idx']:
      ok,ori=cap.read();assert ok;j+=1
    assert r['source_frame_idx']==j
    d.qpos[:]=state[i];mj.mj_forward(m,d)
    img,ids=draw(ctx,d,opt,tags)
    output=combine(bg,img,ids,shadows(k,cam,d,view=='wide'))
    for side,c in zip(SIDES,[2,4]):
        xyz=r[side]['pos_xyz_world'];cp,px=uv(cam,xyz)
        fk=d.site(side+'_tcp').xpos
        R=np.diag([1,-1,-1])@d.cam_xmat[0].reshape(3,3).T
        true=R@(fk-d.cam_xpos[0]);p=cam['K']@true
        err.append(float(np.linalg.norm(px-p[:2]/p[2])))
        seen.append(cv.countNonZero(cv.inRange(ids,c,c)))
        r[side].update(pos_xyz_cam=cp.tolist(),eef_uv_px=px.tolist(),tcp_in_image=bool(cp[2]>0 and 0<=px[0]<W and 0<=px[1]<H))
        fr.append(float(r[side]['tcp_in_image']))
    if preview:
        tiles.append(cv.resize(output,(480,270),interpolation=cv.INTER_AREA));continue
    sim.send(output);stream.write(ids.tobytes())
    paired.send(pair(k,view,r,ori[:,:,::-1],output,i,n))
    if i==n//2:cv.imwrite(str(path/'preview.jpg'),output[:,:,::-1])
 cap.release()
 if preview:
    cv.imwrite(str(preview)+'/'+str(k)+view+'.jpg',np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])[:,:,::-1]);return
 write(path/'camera.json',dict(**cam,view=view,approximate=True,background_source_frame=json.loads((src/'source.json').read_text())['reference_frame'],approach='Estimated perspective of the 3D foreground. Native photographic background, fixed reference, no stretching.'))
 write(path/'eef_trajectory.json',rows)
 flat=[]
 for r in rows:
    a={key:val for key,val in r.items() if key not in SIDES}
    for side in SIDES:a.update({side+'_'+key:val for key,val in r[side].items()})
    flat.append({key:val if isinstance(val,str) else json.dumps(val,separators=(',',':')) for key,val in a.items()})
 with (path/'eef_trajectory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 for stem in ['comparison_orig_vs_robot','robot_reconstructed']:check(path/(stem+'.mp4'),n,30)
 with zipfile.ZipFile(path/'labels.npz') as z:assert z.testzip() is None
 summary=dict(frames=n,hz=30,max_fk_reprojection_error_px=max(err),min_hand_pixels=min(seen),tcp_in_image_ratio=float(np.mean(fr)),elapsed_s=time.perf_counter()-tic,passed=bool(max(err)<.001 and min(seen)>0))
 print(k,view,summary,flush=True);write(path/'media_checks.json',summary)
 assert summary['passed']
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--preview');p.add_argument('--task',type=int);p.add_argument('--view');a=p.parse_args()
 for k in [a.task] if a.task else [1,2]:
    for v in [a.view] if a.view else ['wide','ego']:render(k,v,a.preview)
