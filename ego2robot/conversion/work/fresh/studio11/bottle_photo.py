"""Photo plates, perspective-registered clear bottle and occlusion-aware Panda."""
from bottle import *
import imageio_ffmpeg as ff
def grab(i,j):
 cap=cv.VideoCapture(str(files[i]));cap.set(1,int(j));ok,img=cap.read();cap.release();assert ok
 return img
def plate(i):
 origin=grab(i,start[i]);g=origin.copy()
 obs=np.reshape(observations[i],(-1,2))
 # Restrict the moving object and its original shadow to the white work surface.
 y,x=np.indices(g.shape[:2],np.float32)
 low=i>=8;horiz=1 if i in (4,5,6,7,12,13,14,15)else -1
 bot,cap=obs[-2:]
 m=np.zeros(g.shape[:2],np.uint8)
 cv.line(m,bot,cap,255,94 if low else 88)
 cv.line(m,bot+[horiz*14,-4],cap+[horiz*42,-22],255,93 if low else 82)
 wall=obs[4,1]+(x-obs[4,0])*(obs[5,1]-obs[4,1])/(obs[5,0]-obs[4,0])
 m=cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(36,56)))
 mask=(m>0)&(y>wall-1)
 # Exclude the dark cloth on either side of the tabletop.
 lum=cv.GaussianBlur(g[:,:,1],(7,7),1.5)
 ontable=(lum>98)&(y>wall+3)
 x1=(x-bot[0])/135;y1=(y-bot[1])/145
 donors=ontable&(x1**2+y1**2<3.4)&(cv.dilate(m,np.ones((15,15),np.uint8))==0)&(abs(cv.Laplacian(lum,cv.CV_32F))<7)
 mat=np.stack((x1*0+1,x1,y1,x1*y1,x1*x1,y1*y1),-1)
 A=mat[donors];BGR=g[donors].astype(float);ok=np.ones(len(BGR),bool)
 for _ in range(3):
  coefs=np.linalg.lstsq(A[ok],BGR[ok],rcond=1.e-6)[0]
  residual=BGR-np.einsum('ij,jk->ik',A,coefs)
  ok=np.max(abs(residual),axis=1)<10.
 patch=np.einsum('ijk,kl->ijl',mat,coefs)
 # Restore fine sensor grain using the original nearby, empty table.
 noise=g.astype(np.float32)-cv.GaussianBlur(g,(7,7),1.3)
 patch+=np.clip(np.roll(noise,118,axis=1),-2,2)
 alpha=cv.GaussianBlur(mask.astype(np.float32),(0,0),10)
 alpha[(y<wall-1)|(lum<92)&(m==0)]=0
 if i==3:cv.ellipse(alpha,tuple(cap),(23,20),0,0,360,1,-1)
 # Sharpen the boundary of the black panel where the deployment is close to it.
 alpha[lum<78]=0
 g=np.uint8(np.clip(g*(1-alpha[:,:,None])+patch*alpha[:,:,None],0,255))
 if i==3:
  # The cap hides four lattice cells. Shift a neighboring strip along the actual rim.
  valid=((x>513)&(x<555)&(y<=wall)&(y>=wall-15))
  g[valid]=np.roll(g,(-2,40),axis=(0,1))[valid]
 # Reframe by vertical crop alone. The same room wall is exposed later in each clip.
 shift=[16,56,86,44,32,8,40,61,103,87,73,105,81,68,47,74][i]
 candidates=[]
 for j in range(0,330,10):
  if not (P/f"{i:02d}_{j:03d}.jpg").exists():continue
  u=cv.imread(str(P/f'{i:02d}_{j:03d}.jpg'))
  if u is not None:
   top=u[:shift]
   candidates.append((np.percentile(top[:,:,1],.05),j))
 donor=max(candidates)[1];src=grab(i,donor)[:shift]
 correction=cv.GaussianBlur(g[:4].mean(0,keepdims=True)-src[-4:].mean(0,keepdims=True),(77,1),12)
 if i==11:
  # This view starts at the desk edge. Exclude the black mat from wall exposure.
  correction[:,525:809]=np.linspace(correction[0,524],correction[0,809],284)
 src=np.uint8(np.clip(src.astype(float)+np.clip(correction,-23,23),0,255))
 blend=np.clip(1+np.arange(-shift+1,1)/min(27,shift),0,1)[:,None,None]**2
 src=np.uint8(np.round((1-blend)*src+blend*g[:1]))
 out=np.vstack([src,g[:-shift]])
 changed=np.vstack([np.ones((shift,960),bool),alpha[:-shift]>.01])
 return out[:,:,::-1].copy(),changed,shift,donor
def vessel(p,i):
 r=ET.parse(p/'scene.xml').getroot();a=r.find('asset');w=r.find('worldbody')
 b=w.find("body[@name='obj_bottle']")
 for geo in b: 
  if geo.tag=='geom':geo.set('group','3')
 def add(name,pos,s,col,kind='box',**kw):
  return geometry(b,name,pos,s,col,kind=kind,cosmetic=True,**kw)
 # Rounded rectangular transparent PET bottle with shoulder, top, seal and ribbed cap.
 points=[]
 for h,v,power in [(0,.024,5),(.0035,.0265,6),(.008,.027,7),(.093,.027,7),(.101,.0265,6),(.108,.0245,4),(.113,.020,2),(.117,.0187,2)]:
  for angle in np.arange(56)*np.pi/28:
   cs=np.array([np.cos(angle),np.sin(angle)])
   points.append([*(v*np.sign(cs)*np.abs(cs)**(2/power)),h])
 B.add(a,'mesh',name='rounded',vertex=np.ravel(points),smoothnormal='true')
 B.add(a,'material',name='PET',specular=.96,shininess=.76,rgba=(.605,.715,.72,1))
 B.add(b,'geom',name='glass',type='mesh',mesh='rounded',material='PET',mass=0,group=2,contype=0,conaffinity=0)
 add('seal',[0,0,.126],[.019,.011],[162,189,189],'cylinder')
 add('cap',[0,0,.146],[.0205,.010],[212,228,231],'cylinder')
 for n in range(44):
  u=n*np.pi/22
  add('rib'+str(n),[.0205*np.cos(u),.0205*np.sin(u),.146],[.00031,.0089],[189,211,215],'cylinder')
 for n in range(3):
  add('band'+str(n),[0,0,.116+n*.010],[.0197,.0012],[145,170,172],'cylinder')
 angle=np.pi if i>=12 else -.5*np.pi
 for n in range(14):
  theta=angle+.1*(n-6.5)
  add('green'+str(n),[.0198*np.cos(theta),.0198*np.sin(theta),.1265],[.0004,.00105,.0089],[15,128,103],euler=[0,0,theta])
 m=mj.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'))
 return m
def encoder(path):
 stream=ff.write_frames(str(path),(960,540),fps=30,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','veryfast','-threads','2','-movflags','+faststart','-metadata','artist=Jianli Sun'])
 stream.send(None);return stream
def paint(i,preview=False):
 p=target(i);tic=time.perf_counter();rows=json.loads((p/'eef_trajectory.json').read_text());q=np.load(p/'state.npz')['qpos']
 K,M,t,uv0,at,angle=fit(i);bg,repaired,shift,donor=plate(i);K[1,2]+=shift
 # uv0 closes over the edited intrinsic matrix.
 uv=uv0
 m=vessel(p,i);d=mj.MjData(m)
 h=540
 m.cam_pos[0]=-M.T@t
 m.cam_quat[0]=np.roll(Rot.from_matrix((np.diag([1,-1,-1])@M).T).as_quat(),1)
 m.cam_fovy[0]=np.rad2deg(2*np.arctan(.5*h/K[0,0]))
 m.vis.global_.offwidth=960;m.vis.global_.offheight=h;m.vis.quality.offsamples=4
 m.vis.headlight.ambient[:]=[.425,.493,.507];m.vis.headlight.diffuse[:]=[.20,.215,.23];m.vis.headlight.specular[:]=[.08,.08,.09]
 m.light_diffuse[:]=[[.37,.38,.38],[.20,.22,.23]]
 m.light_specular[:]=[[.63,.64,.63],[.16,.18,.21]];m.light_castshadow[:]=False
 tags=np.zeros(m.ngeom+1,'uint8');opt=mj.MjvOption();opt.geomgroup[3:]=0
 for j,bid in enumerate(m.geom_bodyid):
  b=m.body(bid).name;name=m.geom(j).name
  if m.geom_group[j]>=3:continue
  if b=='obj_bottle':tags[j]=2 if name in ('glass','seal')else 3
  elif b!='obj_basket' and bid!=0:tags[j]=1
  else:m.geom_group[j]=3
 obs=np.reshape(observations[i],(-1,2))+[0,shift]
 front=np.zeros((540,960),'uint8');cv.fillConvexPoly(front,np.int32(obs[[3,2,5,4]]),1)
 # Apply real front-wall occlusion using the true depth of visible arm geometry.
 y,x=np.indices((540,960),np.float32)
 rays=np.einsum('ijk,kl->ijl',np.stack([x,y,np.ones_like(x)],-1),np.linalg.inv(K).T@M)
 front_depth=((CX-HX)+(M.T@t)[0])/np.maximum(.01,rays[:,:,0])
 shade=cv.cvtColor(np.uint8(255*np.clip(.98-.13*((x-460)/570)**2-.13*((y-195)/571)**2,.67,1)),cv.COLOR_GRAY2RGB)
 rawlabel=grab(8,40)[316:346,518:598,::-1]
 label=cv.rotate(rawlabel.copy(),cv.ROTATE_90_CLOCKWISE)
 count=len(q);examples=np.linspace(0,count-1,12).astype(int).tolist();tiles=[];data=[]
 if not preview:
  video=encoder(p/'robot_reconstructed.mp4');human=encoder(p/'human.mp4')
  cap=cv.VideoCapture(str(files[i]));src=-1
 with mj.Renderer(m,width=960,height=h,max_geom=900) as ctx:
  if ctx._gl_context:ctx._gl_context.make_current()
  rgb0=np.empty((540,960,3),np.uint8);seg=rgb0.copy();zbuffer=np.empty((540,960),np.float32)
  near,far=m.stat.extent*np.array([m.vis.map.znear,m.vis.map.zfar])
  occlusion=(np.float32(near*far/front_depth-near)/(far-near))
  for j,fr in enumerate(rows):
   if preview and j not in examples:continue
   d.qpos[:]=q[j];mj.mj_fwdPosition(m,d)
   ctx.update_scene(d,camera=0,scene_option=opt)
   # Shift the viewport by an exact pixel offset, with no geometric warp.
   scene=ctx.scene
   for cam in scene.camera:
    dy=(cam.frustum_top-cam.frustum_bottom)*shift/540
    cam.frustum_bottom+=dy;cam.frustum_top+=dy
   mj.mjr_render(ctx._rect,scene,ctx._mjr_context)
   mj.mjr_readPixels(rgb0,zbuffer,ctx._rect,ctx._mjr_context)
   rgb=cv.flip(rgb0,0)
   scene.flags[mj.mjtRndFlag.mjRND_SEGMENT]=1;scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR]=1
   for geo in scene.geoms[:scene.ngeom]:geo.segid=int(tags[geo.objid])-1
   mj.mjr_render(ctx._rect,scene,ctx._mjr_context);mj.mjr_readPixels(seg,None,ctx._rect,ctx._mjr_context)
   scene.flags[mj.mjtRndFlag.mjRND_SEGMENT]=0;scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR]=0
   ids=seg[::-1,:,0].copy()
   obj=d.body('obj_bottle');center=obj.xpos;U=obj.xmat.reshape(3,3);axis=U[:,2]
   ids[(front>0)&(zbuffer[::-1]<occlusion)]=0
   hand=d.site('tcp').xpos;shadows=np.zeros((270,480),np.uint8)
   def cast(pos,sx,sy,level):
    u,v=np.round(uv(pos)*.5).astype(int)
    cv.ellipse(shadows,(u,v),(sx,sy),0,0,360,int(level),-1,16)
   cast(d.body('link0').xpos,43,34,94)
   cast([*hand[:2],.001],32,21,16+12*np.clip(1-hand[2]/.15,0,1))
   for s in np.linspace(.004,.137,11):
    loc=center+s*axis
    cast([loc[0]+loc[2]*.18,loc[1]+loc[2]*.09,.003],15,12,11+58*np.clip(1-loc[2]/.14,0,1))
   pen=cv.resize(cv.GaussianBlur(shadows,(0,0),5),(960,540));pen[front>0]=0
   scene=cv.multiply(bg,cv.cvtColor(255-pen,cv.COLOR_GRAY2RGB),scale=1/255)
   rgb=cv.multiply(rgb,shade,scale=1/255)
   glass=np.uint8(ids==2)
   cv.copyTo(cv.addWeighted(rgb,.57,scene,.43,4),glass,rgb)
   border=glass-cv.erode(glass,np.ones((3,3),'uint8'))
   cv.copyTo(cv.addWeighted(rgb,.83,scene,.17,-19),border,rgb)
   # Reproject the actual label onto its outward-facing panel.
   direction=-U[:,0] if i<12 else U[:,1]
   across=np.cross(axis,direction);normal=direction
   if np.dot(normal,m.cam_pos[0]-center)>.05:
    plane=center+direction*.02695
    pts=np.array([plane+a*across+b*axis for a,b in [(-.015,.089),(.015,.089),(.015,.009),(-.015,.009)]])
    xy=uv(pts);x0,y0=np.maximum(0,np.floor(xy.min(0)).astype(int));x1,y1=np.minimum([960,540],np.ceil(xy.max(0)).astype(int)+1)
    if x1>x0 and y1>y0:
     uvp=np.float32(xy-[x0,y0]);Hlbl=cv.getPerspectiveTransform(np.float32([[0,0],[29,0],[29,79],[0,79]]),uvp)
     sticker=cv.warpPerspective(label,Hlbl,(x1-x0,y1-y0),borderMode=1)
     patch=rgb[y0:y1,x0:x1];mask=np.zeros(patch.shape[:2],'uint8')
     cv.fillConvexPoly(mask,np.int32(uvp),1)
     cv.copyTo(cv.addWeighted(sticker,.82,patch,.18,-1),mask&glass[y0:y1,x0:x1],patch)
   contact=cv.GaussianBlur(np.uint8(ids==1)*124,(11,11),2.3);contact[ids<=1]=0
   rgb=cv.multiply(rgb,cv.cvtColor(255-contact,cv.COLOR_GRAY2RGB),scale=1/255)
   cv.copyTo(scene,np.uint8(ids==0),rgb)
   cv.copyTo(cv.GaussianBlur(rgb,(5,5),.88),np.uint8(ids>0),rgb)
   data.append(dict(frame=j,source_frame=fr['source_frame_idx'],base_uv=uv(center),cap_uv=uv(center+axis*L),tcp_uv=uv(hand),visible_bottle_px=int((ids>=2).sum()),photographic_coverage=np.mean(ids==0),unchanged_source_fraction=np.mean((ids==0)&(pen==0)&~repaired)))
   if j in examples:tiles.append(cv.resize(rgb[:,:,::-1],(384,216),interpolation=cv.INTER_AREA))
   if not preview:
    while src<fr['source_frame_idx']:ok,ori=cap.read();assert ok;src+=1
    human.send(ori[:,:,::-1].copy());video.send(rgb)
 cv.imwrite(str(P/f'view{i}.jpg'),np.vstack([np.hstack(tiles[k:k+3]) for k in range(0,12,3)]),[1,96])
 print(i,'elapsed',round(time.perf_counter()-tic,2),'visible',np.mean([v['visible_bottle_px']>220 for v in data]),'coverage',np.mean([v['photographic_coverage']for v in data]),flush=True)
 if not preview:
  video.close();human.close();cap.release()
  cv.imwrite(str(p/'plate.png'),bg[:,:,::-1]);cv.imwrite(str(p/'donor_mask.png'),np.uint8(repaired)*255)
  write(p/'frame_metrics.json',data)
  write(p/'camera.json',dict(K=K,R=M,t=t,world_to_opencv='K @ (R @ xyz + t), divide by depth',size=[960,540],reference=start[i],wall_donor=donor,vertical_reframing_px=shift,
   original_anchors_px=np.reshape(observations[i],(-1,2)),original_anchor_order='basket rim rear left, rear right, near right, near left, front feet left and right, bottle base, cap',
   photographic_coverage=np.mean([v['photographic_coverage']for v in data]),mean_source_fraction=np.mean([v['unchanged_source_fraction']for v in data]),render_seconds=time.perf_counter()-tic))
if __name__=='__main__':
 for i in [int(a)for a in sys.argv[1:] if a.isnumeric()]:paint(i,'--preview'in sys.argv)
