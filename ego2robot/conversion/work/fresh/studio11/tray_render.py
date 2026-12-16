"""Reproject the physical trajectory into a fixed clean view of this specific take."""
from tray_align import *
import mujoco as mj
import imageio_ffmpeg as ff
sys.path.insert(0,str(ROOT.parent/'v6/workcells'))
import details as decor

def visual(O):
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
 out=ff.write_frames(str(path),(w,h),fps=hz,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','veryfast','-threads','1','-movflags','+faststart','-metadata','artist=Jianli Sun','-metadata','comment=Institute of Automation, Chinese Academy of Science'])
 out.send(None);return out
def paint(k):
 start=time.perf_counter();O=folder(k)
 desc=load(O/'camera.json')
 K,R,t=[np.array(desc[key])for key in ('K','R','t')]
 bg,weights,donor=patch(k)
 cv.imwrite(str(O/'plate.png'),bg);cv.imwrite(str(O/'donor_mask.png'),np.uint8(weights*255))
 bg=bg[:,:,::-1].copy();unaltered=weights==0
 m=visual(O);d=mj.MjData(m);tags,opt=shot(m,K,R,t)
 def project(at):
  p=K@(R@at+t);return p[:2]/p[2]
 front=np.zeros((540,960),np.uint8)
 cv.fillConvexPoly(front,np.int32(desc['basket_landmarks_px'])[[3,2,5,4]],1)
 y,x=np.indices((540,960));D=np.linalg.inv(K).T@R
 front_depth=(.459+(R.T@t)[0])/np.maximum(.01,x*D[0,0]+y*D[1,0]+D[2,0])
 shade=cv.cvtColor(np.uint8(255*np.clip(.962-.095*((x-504)/543)**2-.11*((y-224)/540)**2,.7,1)),cv.COLOR_GRAY2RGB)
 q=np.load(O/'state.npz')['qpos'];rows=load(O/'eef_trajectory.json')
 data=[];targets=set(np.rint(np.linspace(0,len(q)-1,12)).astype(int));tiles=[]
 video=encoder(O/'robot_reconstructed.mp4',960,540)
 human=encoder(O/'human.mp4',960,540)
 f=cv.VideoCapture(str(INPUT/('hoyer_tray-'+k+'.mp4')));j=-1
 try:
  with mj.Renderer(m,width=960,height=540,max_geom=1600) as ctx:
   for i,row in enumerate(rows):
    d.qpos[:]=q[i];mj.mj_forward(m,d)
    ctx.update_scene(d,camera=0,scene_option=opt);rgb=ctx.render()
    ctx.enable_segmentation_rendering();ids=tags[ctx.render()[:,:,0]];ctx.disable_segmentation_rendering()
    ctx.enable_depth_rendering();depth=ctx.render();ctx.disable_depth_rendering()
    ids[(front>0)&(depth>front_depth)]=0
    shadows=np.zeros((270,480),np.uint8)
    def ellipse(pt,rx,ry,angle,val):
     center=np.rint(project(pt)*.5).astype(int)
     cv.ellipse(shadows,center,(round(rx*.5),round(ry*.5)),angle,0,360,int(val),-1,16)
    for side in B.SIDES:
     ellipse(d.body(side+'_link0').xpos,87,66,0,91)
     xx,yy,zz=d.site(side+'_tcp').xpos
     ellipse([xx-.017,yy,.001],56,31,0,23+24*np.clip(1-zz/.11,0,1))
     p=R@d.site(side+'_tcp').xpos+t
     row[side].update(pos_xyz_cam=p,pixel_uv=(K@p)[:2]/p[2])
    xx,yy,zz=d.body('obj_tray').xpos
    edge=d.body('obj_tray').xmat.reshape(3,3)[:,1]
    angle=np.degrees(np.arctan2(*((project(d.body('obj_tray').xpos)-project(d.body('obj_tray').xpos+.08*edge))[::-1])))
    ellipse([xx+.009,yy,.006],92,61,angle,27+51*np.clip(1-zz/.105,0,1))
    pen=cv.resize(cv.GaussianBlur(shadows,(0,0),6),(960,540));pen[front>0]=0
    scene=cv.multiply(bg,cv.cvtColor(255-pen,cv.COLOR_GRAY2RGB),scale=1/255)
    rgb=cv.multiply(rgb,shade,scale=1/255)
    cv.copyTo(cv.addWeighted(rgb,.58,scene,.42,5),np.uint8(ids==2),rgb)
    contact=cv.GaussianBlur(np.uint8(ids==1)*127,(13,13),2.8);contact[ids<=1]=0
    rgb=cv.subtract(rgb,cv.cvtColor(contact,cv.COLOR_GRAY2RGB))
    cv.copyTo(scene,np.uint8(ids==0),rgb)
    cv.copyTo(cv.GaussianBlur(rgb,(5,5),.76),np.uint8(ids>0),rgb)
    data.append(dict(frame=i,source_frame=row['source_frame_idx'],sponge_uv=project(d.body('obj_sponge').xpos),
      tube_uv=project(d.body('obj_tube').xpos),tray_uv=project(d.body('obj_tray').xpos),
      visible_sponge_px=int((ids==3).sum()),visible_tray_px=int((ids==2).sum()),
      unchanged_source_fraction=float(((ids==0)&(pen==0)&unaltered).mean()),photographic_coverage=np.mean(ids==0)))
    while j<row['source_frame_idx']:
     ok,ref=f.read();assert ok;j+=1
    if i in targets:
     tiles.append(np.hstack([cv.resize(z,(280,157))for z in [ref,rgb[:,:,::-1]]]))
    human.send(ref[:,:,::-1].copy());video.send(rgb)
 finally:video.close();human.close();f.release()
 elapsed=time.perf_counter()-start
 cv.imwrite(str(DST/k/'review.jpg'),np.vstack([np.hstack(tiles[i:i+2])for i in range(0,len(tiles),2)]),[1,94])
 B.write(O/'eef_trajectory.json',rows);B.write(O/'frame_metrics.json',data)
 desc.update(donor_homography=donor,world_to_opencv='K @ (R @ xyz + t); divide xy by depth',
  mean_source_fraction=np.mean([r['unchanged_source_fraction'] for r in data]),
  photo_fraction=np.mean([r['photographic_coverage']for r in data]),render_seconds=elapsed)
 B.write(O/'camera.json',desc)
 print(k,len(rows),round(elapsed,2),round(desc['photo_fraction'],3),flush=True)
if __name__=='__main__':
 import traceback
 for k in (sys.argv[1:]or CASES):
  try:paint(k)
  except Exception:traceback.print_exc()
