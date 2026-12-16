"""Per-recording photographic registration and synchronized dual-arm compositing."""
from pick import *
import photo as P
import pack_photo as PP
import imageio_ffmpeg as ff
import shutil
mj=B.mj
def plate(k,g):
 im=cv.imread(str(LAB/f'{k}.png'));h,w=im.shape[:2]
 y,x=np.indices((h,w));mask=np.zeros((h,w),np.uint8)
 for j,name in enumerate(('sponge','tube')):
  q=np.float32(g[name]['box']);ctr=q.mean(0)
  if j:
   u=q[1]-q[0];v=q[2]-q[1];a=u if np.linalg.norm(u)>np.linalg.norm(v)else v
   ends=ctr[None,:]+np.array([[-1],[1]])*a*.92
   cv.line(mask,*np.rint(ends).astype(int),255,41)
  else:
   cv.fillConvexPoly(mask,np.int32((q-ctr)*1.17+ctr),255)
 shadow=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(37,57)))
 shadow=np.maximum(mask,np.roll(shadow,-8,axis=0))
 roi=np.array(g['observed_bin_quad'],np.int32)
 rm=np.zeros_like(mask);cv.fillConvexPoly(rm,roi,255)
 shadow[(rm>0)&(mask==0)]=0
 # Preserve the work-surface seams when removing an object across two material regions.
 lab=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype(float)
 value=lab[:,:,0];fr=im.astype(np.float32)
 L=np.argmax(value[:,45:380]>112,axis=1)+45
 U=820-np.argmax(value[:,820:530:-1]>112,axis=1)
 def line(u,start,stop):
  ys=np.arange(h);ok=(ys>82)&(ys<450)&(u>start)&(u<stop)&(shadow[ys,u]==0)
  if ok.sum()<36:return u
  for q in range(4):
   fit=np.polyval(np.polyfit(ys[ok],u[ok],1 if k==6360 else 2),ys)
   keep=ok&(abs(fit-u)<[24,16,11,7][q])
   if keep.sum()<36:break
   ok=keep
  return fit
 left=line(L,155,389);right=line(U,520,780)
 planes=np.where(x<left[:,None],0,np.where(x>right[:,None],2,1))
 patch=fr.copy()
 for i in range(3):
  write=(shadow>0)&(planes==i)
  if not write.any():continue
  source=(shadow==0)&(planes==i)&(y>80)&(y<442)&(rm==0)
  if i==1:source&=(value>125)&(value<240)
  else:source&=(value<100)
  for name in ['sponge','tube']:
   ctr=np.mean(g[name]['box'],axis=0)
   near=(x-ctr[0])**2+(y-ctr[1])**2<155**2
   use=source&near;write1=write&near
   if not write1.any() or use.sum()<80:continue
   xx,yy=(x[use]-ctr[0])/100,(y[use]-ctr[1])/100
   feat=np.c_[np.ones(len(xx)),xx,yy,xx**2,yy**2,xx*yy];pix=fr[use]
   keep=np.ones(len(xx),bool)
   for _ in range(3):
    coeff=np.linalg.lstsq(feat[keep][::5],pix[keep][::5],rcond=None)[0]
    err=np.linalg.norm(np.einsum('ij,jk->ik',feat,coeff)-pix,axis=1)
    keep=err<np.percentile(err,83)
   xx,yy=(x[write1]-ctr[0])/100,(y[write1]-ctr[1])/100
   patch[write1]=np.einsum('ij,jk->ik',np.c_[np.ones(len(xx)),xx,yy,xx**2,yy**2,xx*yy],coeff)
 alpha=cv.GaussianBlur(shadow,(0,0),4).astype(np.float32)/255
 patch=cv.GaussianBlur(patch,(7,7),1.55)
 bg=(1-alpha[:,:,None])*fr+alpha[:,:,None]*patch
 if k==6720:
  # The bottom edge of this plate has a blurred fingertip at u=309. Restore
  # the surface from its adjacent strip, preserving the slanted table edge.
  donor=np.roll(fr,(5,-85),axis=(0,1))
  weight=np.clip((y-508)/10,0,1)*np.clip((74-abs(x-310))/20,0,1)
  bg=bg*(1-weight[:,:,None])+donor*weight[:,:,None]
  alpha=np.maximum(alpha,weight)
 return np.uint8(np.clip(bg[:,:,::-1],0,255)).copy(),alpha>.01

def encode(path):
 a=ff.write_frames(str(path),(960,540),fps=30,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','veryfast','-threads','2','-movflags','+faststart','-metadata','artist=Jianli Sun'])
 a.send(None);return a

def render(k,preview=False):
 tic=time.perf_counter();out=LAB/str(k);g=params(k);report=json.loads((out/'gate.json').read_text())
 assert report['passed'],k
 bg,mask=plate(k,g)
 K,Rc,t=[g[v]for v in ('K','R','t')]
 PP.O=out;m=PP.visual()
 if k in (900,6360):
  # In these views the printed strip is on the side and the end caps
  # reflect the blue-green table light. Keep the tube's collision shell.
  for label in ('cap_0','cap_1'):m.geom(label).rgba[:]=[.735,.855,.859,1]
  for label in ('tube_barrel','label'):m.geom(label).rgba[:]=[.109,.625,.585,1]
  for gid in np.flatnonzero(m.geom_bodyid==m.body('obj_tube').id):
   if m.geom(gid).name:continue
   x,y,z=m.geom_pos[gid]
   if x>0:m.geom_rgba[gid]=[.53,.84,.79,1] if z>.009 else [.14,.26,.27,1]
   elif z>.009:m.geom_rgba[gid]=[.14,.56,.50,1]
 d=mj.MjData(m);tags,opt=P.shot(m,K,Rc,t)
 def uv(pt):p=Rc@pt+t;return (K@p)[:2]/p[2]
 front=np.zeros((540,960),np.uint8)
 edge=np.array(g['observed_bin_quad'][2:][::-1]);vec=edge[1]-edge[0]
 left,right=edge
 front_poly=np.array([left+.055*vec-[0,4],left+.20*vec,right-.20*vec,right-.055*vec-[0,4],right-.10*vec+[0,20],left+.10*vec+[0,20]])
 cv.fillConvexPoly(front,np.int32(front_poly),1)
 y,x=np.indices(front.shape)
 shade=cv.cvtColor(np.uint8(255*np.clip(.97-.12*((x-500)/530)**2-.10*((y-220)/520)**2,.72,1)),cv.COLOR_GRAY2RGB)
 q=np.load(out/'state.npz')['qpos'];rows=json.loads((out/'eef_trajectory.json').read_text())
 examples=np.linspace(0,len(q)-1,12).round().astype(int).tolist();tiles=[];data=[]
 if not preview:
  robot=encode(out/'robot_reconstructed.mp4');human=encode(out/'human.mp4')
  raw=frames(k,list(range(windows[k][0],windows[k][1]+1)))
 with mj.Renderer(m,width=960,height=540,max_geom=1800)as ctx:
  for i,row in enumerate(rows):
   if preview and i not in examples:continue
   d.qpos[:]=q[i];mj.mj_forward(m,d)
   ctx.update_scene(d,camera=0,scene_option=opt);rgb=ctx.render()
   ctx.enable_segmentation_rendering();ids=tags[ctx.render()[:,:,0]];ctx.disable_segmentation_rendering()
   shadows=np.zeros((270,480),np.uint8)
   def ellipse(pt,rx,ry,theta,val):
    center=np.rint(uv(pt)*.5).astype(int)
    cv.ellipse(shadows,center,(round(rx*.5),round(ry*.5)),theta,0,360,int(val),-1,16)
   for side in B.SIDES:
    xx,yy,zz=d.site(side+'_tcp').xpos
    ellipse([xx+.018,yy+.007,.002],66,35,0,17+14*np.clip(1-zz/.11,0,1))
   behind=np.zeros_like(front)
   for label,obj,ry in [(3,'obj_sponge',35),(4,'obj_tube',13)]:
    body=d.body(obj);xx,yy,zz=body.xpos
    axis=body.xmat.reshape(3,3)[:,0]
    a=uv(body.xpos+.048*axis)-uv(body.xpos-.048*axis)
    ellipse([xx+.012,yy,.002],max(29,.52*np.linalg.norm(a)),ry,np.rad2deg(np.arctan2(a[1],a[0])),16+64*np.clip(1-(zz-.02)/.10,0,1))
    if xx>g['cx']-g['hx'] and zz<.10:behind[ids==label]=1
   pen=cv.resize(cv.GaussianBlur(shadows,(0,0),5),(960,540));pen[front>0]=0
   scene=cv.multiply(bg,cv.cvtColor(255-pen,cv.COLOR_GRAY2RGB),scale=1/255)
   rgb=cv.multiply(rgb,shade,scale=1/255)
   cv.copyTo(cv.addWeighted(rgb,.43,scene,.57,0),cv.bitwise_and(front,behind),rgb)
   contact=cv.GaussianBlur(np.uint8(ids==1)*120,(13,13),2.5);contact[ids<=1]=0
   rgb=cv.multiply(rgb,cv.cvtColor(255-contact,cv.COLOR_GRAY2RGB),scale=1/255)
   cv.copyTo(scene,np.uint8(ids==0),rgb)
   cv.copyTo(cv.GaussianBlur(rgb,(5,5),.76),np.uint8(ids>0),rgb)
   data.append([int((ids==3).sum()),int((ids==4).sum()),float(np.mean((ids==0)&~mask&(pen==0)))])
   if i in examples:tiles.append(cv.resize(rgb[:,:,::-1],(352,198),interpolation=cv.INTER_AREA))
   if not preview:
    robot.send(rgb);human.send(raw[row['source_frame_idx']-windows[k][0]][:,:,::-1].copy())
 cv.imwrite(str(out/'overview.jpg'),np.vstack([np.hstack(tiles[i:i+3])for i in range(0,len(tiles),3)]),[1,94])
 if not preview:
  robot.close();human.close()
  B.write(out/'camera.json',dict(K=K,R=Rc,t=t,size=[960,540],reference=windows[k][0],world_to_opencv='xyz_cam = R @ xyz_world + t',mean_source_fraction=np.mean(data,axis=0)[2],render_seconds=time.perf_counter()-tic))
  B.write(out/'visible.json',data)
 print(k,'preview' if preview else 'render',time.perf_counter()-tic,np.mean(data,axis=0).round(2),flush=True)
if __name__=='__main__':
 for a in sys.argv[1:]:
  if not a.isdigit():continue
  try:render(int(a),'--preview'in sys.argv)
  except Exception:
   import traceback;traceback.print_exc()
