"""Register one two-level work surface and retain photographed non-task content."""
from transfer import B,O,E,A,np,cv,source,time,sys,json
import scipy.optimize as so
import mujoco as mj
import imageio_ffmpeg as ff
M=A.parent/'work/v6/workcells'
sys.path.insert(0,str(M))
import details as decor
def fit():
 # Rim and front base corners in the original 960x540 source. Optimize one physical camera.
 world=np.array([[.681,.17,.09],[.681,-.17,.09],[.459,-.17,.09],[.459,.17,.09],[.459,.15,0],[.459,-.15,0],[.635,0,0],[.535,0,0]])
 pix=np.array([[425,117],[670,111],[708,229],[423,235],[439,287],[661,281],[545,200],[553,260]])
 def proj(v):
  u,b,y,p,roll,f,z=v
  y,p,roll=np.deg2rad([y,p,roll])
  s,c=np.sin(y),np.cos(y)
  R=B.Rot.from_rotvec([0,0,roll]).as_matrix()@np.array([[s,-c,0],[-c*np.sin(p),-s*np.sin(p),-np.cos(p)],[c*np.cos(p),s*np.cos(p),-np.sin(p)]])
  K=np.array([[f,0,479.5],[0,f,269.5],[0,0,1.]])
  return K,R,np.linalg.solve(K,[u,b,1])*z-R@[.57,0,.09]
 def err(v):
  K,R,t=proj(v)
  h=(world@R.T+t)@K.T
  return np.r_[((h[:6,:2]/h[:6,2:]-pix[:6])).ravel(),(v-init)/[10,10,2,2.5,1,48,.08]]
 init=np.array([551,171,3,51,-2,595,.77])
 v=so.least_squares(err,init).x
 K,R,t=proj(v)
 def uv(pt):
  Q=(R@pt+t);return (K@Q)[:2]/Q[2]
 def xy(p,z):
  vec=R.T@np.linalg.solve(K,[*p,1])
  eye=-R.T@t
  return (eye+vec*((z-eye[-1])/vec[-1]))[:2]
 print('fit',v.round(3),'err',err(v)[:12].round(1),'desk',xy((493,344),.038),'sponge',uv([.338,.067,.044]),'basket',uv([.57,-.018,.05]),'tube',uv([.338,.132,.033]),flush=True)
 return K,R,t,uv
def plate():
 f=cv.VideoCapture(str(source(task)))
 for i in range(107):
  ok,a=f.read();assert ok
  if i==40:donor=a.copy()
 f.release()
 # Project the empty near surface into the same strip of the worktop.
 mask=np.zeros(a.shape[:2],np.uint8)
 cv.fillConvexPoly(mask,np.int32([[372,325],[393,282],[434,282],[441,291],[598,287],[633,381],[606,436],[365,440]]),255)
 donor=cv.warpAffine(donor,np.float32([[1,0,33],[0,1,-54]]),(960,540),borderMode=1)
 # Blend on the interior of the work surface. Preserve the full photographed basket.
 Y,X=np.indices(mask.shape)
 mask[(Y>=286-(X-440)*.024)&(X>=391)&(X<=586)&(Y<=340)]=255
 patch=cv.GaussianBlur(mask,(0,0),6)/255.
 patch[(X>420)&(X<580)&(Y<309)]=np.clip((Y-284+(X-440)*.024)/3,0,1)[(X>420)&(X<580)&(Y<309)]
 # Blend donor pixels including the small arc immediately in front of the basket.
 donor=np.clip(donor.astype(np.float32)+np.array([3,4,3]),0,255)
 bg=np.uint8(np.clip(a*(1-patch[...,None])+donor*patch[...,None],0,255))
 mask=np.uint8(patch>0)
 return bg[:,:,::-1].copy(),mask>0
def visual():
 tree=B.ET.parse(O/'scene.xml');r=tree.getroot()
 w=r.find('worldbody');a=r.find('asset')
 for sky in list(a.findall('texture')):
  if sky.get('type')=='skybox':a.remove(sky)
 # Use the original continuous tray lip only. No tabs, extra handles or new contacts.
 tub=w.find("body[@name='obj_tray']")
 ids=set(tub.findall('geom'))
 decor.tub(a,w)
 for g in tub.findall('geom'):
  if g not in ids and g.get('type')!='mesh':tub.remove(g)
  elif g.get('type')=='mesh':g.set('rgba','0.75 0.87 0.87 1')
 tube=w.find("body[@name='obj_tube']")
 for i in range(9):
  theta=i*.65
  for j in range(5):
   p=np.array([.001+j*.002,.01312*np.sin(theta),.01312*np.cos(theta)])
   decor.decor(tube,'box',p,[.00043,.0037,.00025],[164,196,181],euler=[-theta,0,0])
 rng=np.random.default_rng(44)
 pores=rng.normal(0,15,(224,224));pores[rng.random(pores.shape)>.936]-=76.
 tex=np.uint8(np.clip(np.array([54,193,218])+pores[...,None],0,255))
 assets={'pores.png':cv.imencode('.png',tex)[1].tobytes()}
 return mj.MjModel.from_xml_string(B.ET.tostring(r,encoding='unicode'),assets=assets)
def shot(m,K,R,t):
 m.cam_pos[0]=-R.T@t
 m.cam_quat[0]=np.roll(B.Rot.from_matrix((np.diag([1,-1,-1])@R).T).as_quat(),1)
 m.cam_fovy[0]=np.rad2deg(2*np.arctan(270/K[0,0]))
 tags=np.zeros(m.ngeom+1,'uint8')
 for i,bid in enumerate(m.geom_bodyid):
  b=m.body(bid).name
  if m.geom_group[i]>=3:continue
  if b in ('obj_tray','obj_sponge','obj_tube'):tags[i]=('obj_tray','obj_sponge','obj_tube').index(b)+2
  elif b.startswith(('left_','right_')):tags[i]=1
  else:m.geom_group[i]=3
 m.vis.global_.offwidth=960;m.vis.global_.offheight=540;m.vis.quality.offsamples=4
 m.vis.headlight.ambient[:]=[.405,.473,.486];m.vis.headlight.diffuse[:]=[.23,.23,.23];m.vis.headlight.specular[:]=[.08,.08,.09]
 m.light_diffuse[:]=[[.37,.38,.38],[.20,.22,.23]]
 m.light_specular[:]=[[.38,.39,.39],[.16,.18,.21]];m.light_castshadow[:]=False
 opt=mj.MjvOption();opt.geomgroup[3:]=0
 return tags,opt
def encoder(path,w,h,hz=30):
 out=ff.write_frames(str(path),(w,h),fps=hz,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','veryfast','-threads','3','-movflags','+faststart','-metadata','artist=Jianli Sun','-metadata','comment=Institute of Automation, Chinese Academy of Science'])
 out.send(None);return out
def paint(preview=False,*,O=O,plate=plate,visual=visual,fit=fit,task='return'):
 pack=task=='pack'
 tic=time.perf_counter()
 bg,repaired=plate()
 cv.imwrite(str(O/'plate.png'),bg[:,:,::-1])
 cv.imwrite(str(O/'donor_mask.png'),np.uint8(repaired)*255)
 K,R,t,uv=fit();m=visual();d=mj.MjData(m);tags,opt=shot(m,K,R,t)
 front=np.zeros((540,960),np.uint8)
 if pack:cv.fillConvexPoly(front,np.int32([[357,237],[385,241],[510,239],[539,232],[518,263],[389,266]]),1)
 else:cv.fillConvexPoly(front,np.int32([[421,234],[710,227],[662,281],[438,286]]),1)
 y,x=np.indices((540,960));rays=np.einsum("ijk,kl->ijl",np.stack([x,y,np.ones_like(y)],-1),np.linalg.inv(K).T@R)
 front_depth=((.424 if pack else .459)+(R.T@t)[0])/np.maximum(.01,rays[:,:,0])
 shade=cv.cvtColor(np.uint8(255*np.clip(.96-.10*((x-523)/543)**2-.11*((y-223)/540)**2,.7,1)),cv.COLOR_GRAY2RGB)
 q=np.load(O/'state.npz')['qpos'];rows=json.loads((O/'eef_trajectory.json').read_text())
 data=[];examples=[0,55,74,103,128,159,186,222,278,319,370,444];tiles=[]
 if pack:examples=np.linspace(0,len(q)-1,12).astype(int).tolist()
 if not preview:
  video=encoder(O/'robot_reconstructed.mp4',960,540)
  human=encoder(O/'human.mp4',960,540)
  f=cv.VideoCapture(str(source(task)));j=-1
 with mj.Renderer(m,width=960,height=540,max_geom=1800) as ctx:
  for i,row in enumerate(rows):
   if preview and i not in examples:continue
   d.qpos[:]=q[i];mj.mj_forward(m,d)
   ctx.update_scene(d,camera=0,scene_option=opt);rgb=ctx.render()
   ctx.enable_segmentation_rendering();ids=tags[ctx.render()[:,:,0]];ctx.disable_segmentation_rendering()
   ctx.enable_depth_rendering();depth=ctx.render();ctx.disable_depth_rendering()
   behind=(front>0)&(depth>front_depth)
   if not pack:ids[behind]=0
   shadows=np.zeros((270,480),np.uint8)
   def ellipse(pt,rx,ry,angle,val):
    center=np.rint(uv(pt)*.5).astype(int)
    cv.ellipse(shadows,center,(int(rx*.5),int(ry*.5)),angle,0,360,int(val),-1,16)
   for side in B.SIDES:
    ellipse(d.body(side+'_link0').xpos,87,66,0,91)
    xx,yy,zz=d.site(side+'_tcp').xpos
    ellipse([xx-.017,yy,.001],56,31,0,23+24*np.clip(1-zz/.11,0,1))
    p=R@d.site(side+'_tcp').xpos+t
    row[side].update(pos_xyz_cam=p,pixel_uv=(K@p)[:2]/p[2])
   if pack:
    for obj,ry,theta in [('obj_sponge',35,-33),('obj_tube',13,53)]:
     xx,yy,zz=d.body(obj).xpos
     ellipse([xx+.009,yy,.001],49,ry,theta,12+71*np.clip(1-(zz-.02)/.10,0,1))
   else:
    xx,yy,zz=d.body('obj_tray').xpos
    ellipse([xx-.009,yy,.006],91,59,1,20+57*np.clip(1-zz/.105,0,1))
   pen=cv.resize(cv.GaussianBlur(shadows,(0,0),6),(960,540))
   pen[front>0]=0
   scene=cv.multiply(bg,cv.cvtColor(255-pen,cv.COLOR_GRAY2RGB),scale=1/255)
   rgb=cv.multiply(rgb,shade,scale=1/255)
   cv.copyTo(cv.addWeighted(rgb,.58,scene,.42,5),np.uint8(ids==2),rgb)
   if pack:cv.copyTo(cv.addWeighted(rgb,.55,scene,.45,0),np.uint8(behind),rgb)
   contact=cv.GaussianBlur(np.uint8(ids==1)*127,(13,13),2.8);contact[ids<=1]=0
   rgb=cv.multiply(rgb,cv.cvtColor(255-contact,cv.COLOR_GRAY2RGB),scale=1/255)
   cv.copyTo(scene,np.uint8(ids==0),rgb)
   cv.copyTo(cv.GaussianBlur(rgb,(5,5),.82),np.uint8(ids>0),rgb)
   data.append(dict(frame=i,source_frame=row['source_frame_idx'],sponge_uv=uv(d.body('obj_sponge').xpos),tube_uv=uv(d.body('obj_tube').xpos),tray_uv=None if pack else uv(d.body('obj_tray').xpos),visible_sponge_px=int((ids==3).sum()),visible_tray_px=int((ids==2).sum()),unchanged_source_fraction=np.mean(np.all(rgb==bg,axis=-1)&~repaired),photographic_coverage=np.mean(ids==0)))
   if i in examples:
    cv.imwrite(str(O/f'frame{i}.png'),rgb[:,:,::-1]);tiles.append(cv.resize(rgb[:,:,::-1],(378,213),interpolation=cv.INTER_AREA))
   if not preview:
    while j<row['source_frame_idx']:ok,ref=f.read();assert ok;j+=1
    human.send(ref[:,:,::-1].copy());video.send(rgb)
 cv.imwrite(str(O/'overview.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
 if not preview:
  video.close();human.close();f.release();B.to_csv(O,rows)
  B.write(O/'eef_trajectory.json',rows)
  B.write(O/'frame_metrics.json',data)
  B.write(O/'camera.json',dict(K=K,R=R,t=t,world_to_opencv='K @ (R @ xyz + t), divide by depth',size=[960,540],reference=112 if pack else 106,donor=191 if pack else 40,mean_source_fraction=np.mean([r['unchanged_source_fraction'] for r in data]),render_seconds=time.perf_counter()-tic))
if __name__=='__main__':paint('--preview' in sys.argv)
