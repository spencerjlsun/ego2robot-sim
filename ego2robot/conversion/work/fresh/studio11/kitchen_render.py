"""Photographic YouCook2 replay. Wire contact uses the independently integrated particle layer."""
from kitchen import *
import math
W,H=960,540
C=np.array([.477,-.035,.073]);cv.setNumThreads(1)
def to8(x):return np.uint8(np.clip(x,0,255))
def clip(eid,i):
 f=cv.VideoCapture(str(R/'corpus/clips'/(eid+'.mp4')));f.set(1,i);ok,im=f.read();f.release();assert ok
 return im[:,:,::-1].copy()
def plate(eid,a):
 if a:
  raw=clip(eid,0)
  # Borrow an unobstructed arc on the opposite side of this bowl.
  h,w=raw.shape[:2];y,x=np.indices((h,w));mask=(np.clip((x-538.)/42,0,1)*np.clip((137-y)/67,0,1))[...,None]
  clean=cv.remap(raw,np.float32(1038-x),np.float32(y),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
  raw=to8(raw*(1-mask)+clean*mask)
 else:
  raw=clip(eid,96);donor=clip(eid,176)
  h,w=raw.shape[:2];y,x=np.indices((h,w))
  # Granite and towel are supported in alternate frames.
  # Keep the photographed cloth, glass and granite. Replace only the whisk, arm and yolks.
  raw[:117,:300]=donor[:117,:300]
  tmp=clip(eid,96)
  raw[:117,275:371]=tmp[:117,275:371]
  raw[:58,262:345]=clip(eid,176)[:58,262:345]
  raw[:44,285:352]=donor[:44,365:432]
  m=np.zeros((h,w),np.uint8)
  cv.fillConvexPoly(m,np.int32([[0,52],[100,52],[154,92],[153,221],[0,250]]),255)
  g=cv.GaussianBlur(m,(0,0),4)/255.
  patch=cv.warpAffine(tmp,np.float32([[1,0,-413],[0,1,14]]),(w,h),borderMode=1)
  raw=to8(raw*(1-g[...,None])+patch*g[...,None])
  mask=np.zeros((h,w),np.uint8)
  cv.ellipse(mask,(281,178),(38,47),-24,0,360,255,-1)
  cv.rectangle(mask,(166,82),(182,132),255,-1)
  raw=cv.inpaint(raw,mask,4,cv.INPAINT_TELEA)
 return cv.resize(raw,(W,H),interpolation=cv.INTER_CUBIC)
def generate(k,preview=False):
 start=time.perf_counter();eid,key,lo,hi,_,title=spec[k];a=key=='A';name=k;wide=False
 folder=E/'episodes'/k;data=dict(np.load(folder/'training.npz'))
 assert read(folder/'gate.json')['passed']
 m=mj.MjModel.from_xml_path(str(folder/'scene.xml'));d=mj.MjData(m)
 # Hide only visual proxies. All contacts and joint state samples are unchanged.
 for j in range(m.ngeom):
  n=m.geom(j).name
  if (m.geom_bodyid[j]==0 or n.startswith(('grain','tine'))):m.geom_rgba[j,3]=0;m.geom_matid[j]=-1
  if n.startswith('wire'):m.geom_size[j,0]=.00094
 if wide:az,el,roll,dist,span,cx,cy=(.81 if a else -.81),.695,0,1.28,.133,(.366 if a else .634),.750
 else:az,el,roll,dist,span,cx,cy=(1.16,.945,.06,.91,.721,.609,.459) if a else (-1.28,.879,-.10,.914,.346,.453,.385)
 r=np.array([-np.sin(az),np.cos(az),0]);z=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]);u=np.cross(z,r)
 R=np.stack([np.cos(roll)*r+np.sin(roll)*u,np.sin(roll)*r-np.cos(roll)*u,-z]);eye=C+dist*z
 f=W*span*dist/.20;K=np.array([[f,0,cx*W],[0,f,cy*H],[0,0,1]])
 id=m.camera('hero').id;m.cam_pos[id]=eye;m.cam_quat[id]=np.roll(Rotation.from_matrix((np.diag([1,-1,-1])@R).T).as_quat(),1)
 m.cam_fovy[id]=np.rad2deg(2*np.arctan(.5*H/f))
 def project(p):
  x=np.einsum("ij,...j->...i",K@R,np.asarray(p)-eye);return x[...,:2]/x[...,2:]
 t=np.arange(720)*np.pi/360
 def circle(rad,h):return project(np.array([C[0]+rad*np.cos(t),C[1]+rad*np.sin(t),h+0*t]).T)
 ring=circle(.10,.073);bb=np.r_[ring.min(0),ring.max(0)]/[W,H,W,H]
 info={'name':name,'K':K.tolist(),'R':R.tolist(),'t':(-R@eye).tolist(),'size':[W,H],'projected_rim_xyxy':bb.round(5).tolist(),'clock_hz':30,'qpos_source':key+'/training.npz','liquid':'Visual interpolation of grain distribution and tip path. Contact dynamics use the original granular surrogate.'}
 info['qpos_source']='training.npz'
 save(folder/'camera.json',info)
 base=plate(eid,a)
 cv.imwrite(str(folder/'plate.png'),base[:,:,::-1])
 # Plane texture coordinates, varying with calibrated camera.
 level=.035;radius=.082 if a else .061
 rim=circle(radius,level);x0,y0=np.maximum(0,rim.min(0).astype(int)-3);x1,y1=np.minimum([W,H],rim.max(0).astype(int)+4)
 Y,X=np.indices((y1-y0,x1-x0),dtype='f');X+=x0;Y+=y0
 ray=(np.stack([X,Y,1+X*0],-1)@np.linalg.inv(K).T@R).astype('f')
 uv=(eye-C)[:2]+ray[:,:,:2]*((level-eye[2])/ray[:,:,2:]);u,v=np.float32(uv/radius).transpose(2,0,1)
 rad=cv.magnitude(u,v);angle=cv.phase(u,v)
 edge=np.clip((1-rad)*span*W*.15,0,1)[:,:,None]
 rng=np.random.default_rng(123);N=224
 yy,xx=(np.indices((N,N),dtype='f')-N/2)/(N/2);rho=cv.magnitude(xx,yy);phi=cv.phase(xx,yy)
 noise=rng.normal(size=(N,N)).astype('f');grain=rng.normal(size=(N,N)).astype('f');fine=cv.GaussianBlur(grain,(3,3),.75)
 bubbles=np.zeros_like(xx)
 for j in range(130):
  bx,by=rng.integers(0,N,2);cv.circle(bubbles,(bx,by),rng.choice([1,1,1,2,3]),float(rng.uniform(.16,.96)),1,16)
 mx=np.float32((u+1)*N/2);my=np.float32((v+1)*N/2)
 def surface(i):
  # The two material groups are advected in MuJoCo. Filter the projected distribution to give a continuous appearance.
  g=(data['grain_xy_m'][i]-C[:2])/radius; pts=np.int32((g+1)*N/2).clip(0,N-1);h=np.zeros((N,N),'f')
  np.add.at(h,(pts[:,1],pts[:,0]),np.where(data['group_a'].reshape(-1),1.,-1.))
  h=cv.GaussianBlur(h,(0,0),6)*115
  px,py=(data['tip_xyz_base'][i,:2]-C[:2])/radius
  run=np.clip((i-32)/25,0,1)*np.clip((len(data['qpos'])-i-35)/25,0,1)
  mix=np.clip(.61*(i-33)/170+.39*(data['opposite_neighbors'][i]-.05)/.32,0,1)
  sep=np.clip(1-(i-27)/96,0,1) if k!='batter_out' else 0.
  if k=='batter_out':mix=1.
  rr=cv.magnitude(xx-np.float32(px),yy-np.float32(py));ripp=np.sin(22*rho-3*phi+.13*i)*run
  wet=cv.GaussianBlur(h,(0,0),3)
  flow=np.float32(.37*wet+.51*ripp+.12*fine*(1-.85*mix)+.91*run*np.sin(rr*31-.22*i)*np.exp(-rr*3)+.3*bubbles)
  sx=cv.Sobel(flow,-1,1,0,ksize=3);sy=cv.Sobel(flow,-1,0,1,ksize=3)
  shine=np.maximum(0,sx*.84-sy*.64)
  bright=np.maximum(0,(shine-.32)*.7)**2
  shade=np.float32(19*wet*(1-.63*mix)+10*shine+15*flow-24*rho**4+165*bright+16*np.exp(-((rho-.981)*65)**2))
  if a:
   dust=np.clip((rho-.56+.06*h+.19*fine)*6,0,1)*(1-mix)**2
   rgb=np.float32([182,168,117])+np.float32([43,36,66])*dust[:,:,None]+np.float32([16,19,10])*mix
   shade+=noise*15*dust
   yolk=(xx**2+(yy-.04)**2<.032)*sep
   rgb+=np.float32([-13,-39,-80])*yolk[:,:,None]
   shade+=yolk*(53*np.exp(-((xx+.066)**2+(yy-.104)**2)/.0014)-19*(xx+.1)*4)
  else:
   yy1=np.clip((.25-cv.magnitude(xx+.14,yy-.185))*34,0,1);yy2=np.clip((.23-cv.magnitude(xx-.152,yy+.194))*34,0,1)
   yl=np.maximum(yy1,yy2)*sep
   rgb=np.float32([223,202,50])+np.float32([-90,-65,73])*(1-yl[:,:,None])*sep+np.float32([8,-22,-45])*yl[:,:,None]
   shade+=42*np.exp(-((yy-.218)**2+(xx+.21)**2)*90)*sep+58*np.exp(-((yy+.122)**2+(xx-.123)**2)*250)*sep
  rgb+=shade[:,:,None];rgb=np.float32(rgb)
  out=cv.remap(rgb,mx,my,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
  if not a and sep:
   op=.59*sep*(1-cv.remap(np.float32(np.maximum(yy1,yy2)),mx,my,cv.INTER_LINEAR))[:,:,None]
   out=out*(1-op)+base[y0:y1,x0:x1]*op
  return out
 pick=[0,83,174,len(data['qpos'])-1];samples=[];ret=[]
 if not preview:
  writer=ff.write_frames(str(folder/'robot_reconstructed.mp4'),(W,H),fps=30,codec='libx264',macro_block_size=1,output_params=['-crf','16','-threads','2','-preset','fast','-movflags','+faststart']);writer.send(None)
 with mj.Renderer(m,H,W,max_geom=2048) as ctx:
  for i,q in enumerate(data['qpos']):
   if preview and i not in pick:continue
   d.qpos[:]=q;mj.mj_forward(m,d);ctx.update_scene(d,camera='hero')
   for cam in ctx.scene.camera:
    unit=(cam.frustum_top-cam.frustum_bottom)/H
    cam.frustum_center=unit*W*(.5-cx);cam.frustum_top+=unit*H*(cy-.5);cam.frustum_bottom+=unit*H*(cy-.5)
   im=ctx.render().copy()
   canvas=base.copy();area=canvas[y0:y1,x0:x1];field=surface(i)
   area[:]=to8(field*edge+area*(1-edge))
   # Mask only metal below the liquid free surface.
   mk=np.uint8(np.max(im,axis=2)>3)*255
   if data['tip_xyz_base'][i,2]<level:
    ctx.enable_depth_rendering();dep=ctx.render()[y0:y1,x0:x1];ctx.disable_depth_rendering()
    below=(ray[:,:,2]*dep+eye[2])<level
    mk[y0:y1,x0:x1][below&(rad<1)]=0
   sh=cv.resize(mk,(W//8,H//8));shadow=cv.GaussianBlur(sh,(0,0),max(1.8,span*6.7))
   shadow=cv.warpAffine(shadow,np.float32([[1,0,-2],[0,1,3]]),(W//8,H//8))
   canvas=to8(canvas*(1-.29*cv.resize(shadow,(W,H))[:,:,None]/255.))
   cv.copyTo(im,mk,canvas)
   if i in pick:samples.append(cv.resize(canvas,(512,288),interpolation=3))
   if not preview:writer.send(canvas)
 if not preview:writer.close()
 cv.imwrite(str(folder/'preview.jpg'),np.vstack([np.hstack(samples[:2]),np.hstack(samples[2:])])[:,:,::-1],[1,95])
 if preview:return
 v=cv.VideoCapture(str(E.parents[1]/'corpus/clips'/(eid+'.mp4')))
 f=ff.write_frames(str(folder/'human.mp4'),(W,H),fps=30,codec='libx264',macro_block_size=1,output_params=['-crf','16','-threads','2','-movflags','+faststart']);f.send(None)
 j=-1
 for i in data['source_frame_idx']:
  while j<i:ok,b=v.read();j+=1;assert ok
  f.send(cv.resize(b,(W,H),interpolation=cv.INTER_CUBIC)[:,:,::-1].copy())
 v.release();f.close()
 gate=read(folder/'gate.json')
 save(folder/'summary.json',dict(title=title,goal='Lift the whisk clear of the bowl.' if k=='batter_out' else 'Move the whisk through both material regions and keep it in the bowl.',notes='One continuous shot. The whisk is fixed in the hand. Planar particles model redistribution. Turn count and direction are prescribed.',source_start=lo,source_end=hi,source_id=eid,arms=['arm'],objects=['adapter_whisk'],poster=len(data['qpos'])-1 if a else 82,elapsed_s=time.perf_counter()-start+sum(gate['timing'].values()),mode='tool contact'))
 print(k,len(data['qpos']),time.perf_counter()-start,flush=True)
if __name__=='__main__':
 for k in [t for t in sys.argv[1:]if not t.startswith('-')] or spec:generate(k,'--preview' in sys.argv)