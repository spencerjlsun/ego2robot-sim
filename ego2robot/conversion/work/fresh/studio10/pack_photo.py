"""Reproject independent sponge and tube motion onto the source work surface."""
import photo as P
from photo import B,E,A,np,cv,source,time,sys,json,so,mj,decor
from observations import R
import shutil
O=E/'pack';O.mkdir(exist_ok=True)
def fit():
 world=np.array([[.586,.109,.065],[.586,-.109,.065],[.424,-.109,.065],[.424,.109,.065],[.302,.092,.038],[.312,-.123,.017],[.505,0,.065]])
 obs=np.array([[365,159],[531,157],[539,243],[356,242],[367,335],[568,333],[449,198]])
 def proj(v):
  u,b,y,p,roll,f,z=v
  y,p,roll=np.deg2rad([y,p,roll])
  s,c=np.sin(y),np.cos(y)
  R=B.Rot.from_rotvec([0,0,roll]).as_matrix()@np.array([[s,-c,0],[-c*np.sin(p),-s*np.sin(p),-np.cos(p)],[c*np.cos(p),s*np.cos(p),-np.sin(p)]])
  K=np.array([[f,0,479.5],[0,f,269.5],[0,0,1.]])
  return K,R,np.linalg.solve(K,[u,b,1])*z-R@[.505,0,.065]
 init=np.array([449,198,3,55,-1,530,.681])
 def err(v):
  K,R,t=proj(v)
  h=(world@R.T+t)@K.T
  return np.r_[((h[:,:2]/h[:,2:]-obs)*np.array([.5,.5,.5,.5,2,2,1.5])[:,None]).ravel(),(v-init)/[10,10,4,4,2,60,.10]]
 v=so.least_squares(err,init).x;K,R,t=proj(v)
 def uv(pt):
  Q=(R@pt+t);return (K@Q)[:2]/Q[2]
 print('camera',v.round(3),'projection',np.stack([uv(pt)for pt in world]).round(1),flush=True)
 return K,R,t,uv
def plate():
 f=cv.VideoCapture(str(source('pack')))
 for i in range(192):
  ok,b=f.read()
  if i==112:a=b.copy()
 f.release()
 warp=cv.getPerspectiveTransform(np.float32([[327,96],[590,96],[397,283],[561,282]]),np.float32([[300,62],[570,66],[366,245],[530,242]]))
 donor=cv.warpPerspective(b,warp,(960,540),borderMode=1)
 mask=np.zeros(a.shape[:2],np.uint8)
 for pts in [[[285,318],[365,265],[423,267],[449,311],[421,371],[351,418],[288,382]],[[507,276],[543,271],[590,295],[617,380],[571,394],[530,340]]]:
  cv.fillConvexPoly(mask,np.int32(pts),255)
 m=cv.GaussianBlur(mask,(0,0),5)/255.
 # Photometric correction from a strip visible in both frames.
 gain=np.median(a[305:405,457:499].astype(float)-donor[305:405,457:499],axis=(0,1))
 bg=np.uint8(np.clip(a*(1-m[...,None])+(donor.astype(float)+gain)*m[...,None],0,255))
 return bg[:,:,::-1].copy(),m>0
def visual():
 root=B.ET.parse(O/'scene.xml').getroot()
 a=root.find('asset');w=root.find('worldbody')
 for sky in list(a.findall('texture')):
  if sky.get('type')=='skybox':a.remove(sky)
 sponge=w.find("body[@name='obj_sponge']")
 foam=sponge.find("geom[@name='yellow_foam']");foam.attrib.pop('rgba');foam.set('material','cellulose')
 decor.el(a,'texture',name='pores',type='2d',file='pores.png')
 decor.el(a,'material',name='cellulose',texture='pores',texrepeat=[1,1],specular=.07,shininess=.25)
 tube=w.find("body[@name='obj_tube']")
 for i in range(11):
  theta=i*.59
  for j in range(5):
   p=np.array([.001+j*.002,.01312*np.sin(theta),.01312*np.cos(theta)])
   decor.decor(tube,'box',p,[.00048,.0037,.00025],[170,193,182],euler=[-theta,0,0])
  decor.decor(tube,'box',[-.006,.01316*np.sin(theta),.01316*np.cos(theta)],[.004,.002,.00031],[33,121,107],euler=[-theta,0,0])
 rng=np.random.default_rng(44)
 pores=rng.normal(0,18,(224,224));pores[rng.random(pores.shape)>.946]-=78
 tex=np.uint8(np.clip(np.array([54,190,216])+pores[...,None],0,255))
 return mj.MjModel.from_xml_string(B.ET.tostring(root,encoding='unicode'),assets={'pores.png':cv.imencode('.png',tex)[1].tobytes()})
if __name__=='__main__':
 for key in ['gate.json','scene.xml','mount.json','physics.json','kinematics.json','state.npz','eef_trajectory.json','object_states.json','waypoints.json']:
  shutil.copy2(R/'lab10/pack'/key,O/key)
 # Align visible releases after coarse proposal. Do not alter robot states.
 phases=json.loads((O/'waypoints.json').read_text())
 src=[112,120,124,126,134,141,148,152,155,157,161,163,166,171,191]
 assert len(src)==len(phases)
 samples=json.loads((O/'eef_trajectory.json').read_text())
 for stage,idx in zip(phases,src):stage[2]=idx
 for row,k in zip(samples,np.interp(np.arange(len(samples)),[r[0] for r in phases],src)):
  row['source_frame_idx']=round(k);row['source_time_s']=k/30
 B.write(O/'waypoints.json',phases);B.write(O/'eef_trajectory.json',samples)
 P.paint('--preview' in sys.argv,O=O,plate=plate,visual=visual,fit=fit,task='pack')
