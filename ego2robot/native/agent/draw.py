"""Depth-tested CPU rendering of a calibrated scene using the agent's native robot geometry."""
from .fit import *
from functools import lru_cache
import trimesh,re
from sim.selective_renderer import SelectiveRenderer
from scipy.spatial.transform import Rotation
from pathlib import Path
def v(a):return np.ascontiguousarray(a,dtype=np.float64)
@lru_cache(maxsize=4000)
def primitive(kind,S,wall):
 sz=np.array(S,float)
 if kind=='box':obj=trimesh.creation.box(extents=sz)
 elif kind in ('cyl','cylinder'):obj=trimesh.creation.cylinder(radius=sz[0]/2,height=sz[2],sections=36);obj.apply_scale([1,sz[1]/sz[0],1])
 elif kind=='ring':
  obj=trimesh.creation.annulus(max(.00005,sz[0]/2-(wall or .002)),sz[0]/2,height=sz[2],sections=48);obj.apply_scale([1,sz[1]/sz[0],1])
 elif kind=='capsule':
  obj=trimesh.creation.capsule(radius=sz[0]/2,height=max(.00001,sz[2]-sz[0]),count=[10,14]);obj.apply_scale([1,sz[1]/sz[0],1])
 elif kind in ('sphere','ellipsoid'):
  obj=trimesh.creation.icosphere(subdivisions=2,radius=1);obj.apply_scale(sz/2)
 else:raise ValueError(kind)
 return flat(obj,kind in ['capsule','ellipsoid','sphere'])
def flat(obj,smooth=False):
 if smooth:nm=obj.vertex_normals;ni=obj.faces
 else:nm=obj.face_normals;ni=np.repeat(np.arange(len(nm))[:,None],3,1)
 return tuple(np.ascontiguousarray(a,dtype=t)for a,t in zip((obj.vertices,obj.faces,nm,ni),(np.float32,np.int32,np.float32,np.int32)))
def one_part(a):
 typ,pos,sz,color=a[:4]
 rot0=(a[4]if len(a)>4 else None)
 if rot0 is None:rot0=[0,0,0]
 R=Rotation.from_euler('xyz',rot0,degrees=True).as_matrix()
 if typ=='mesh':geometry=flat(trimesh.Trimesh(a[7],a[8],process=False))
 else:geometry=primitive(typ,tuple(sz),a[5] if len(a)>5 else None)
 if isinstance(color,str):color=list(bytes.fromhex(color[1:7]));color=np.array(color)/255
 alpha=a[6] if len(a)>6 else 1
 return np.asarray(pos),R,v([*color[:3],1. if alpha==None else alpha]),geometry
def look(eye,target):
 n=np.subtract(target,eye);n/=np.linalg.norm(n);r=np.cross(n,[0,0,1]);r/=np.linalg.norm(r)
 return v([r,np.cross(n,r),n])
class Renderer:
 def __init__(self,s,f,mod,W,H):
  self.s=s;self.f=f;g=self.g=f.g;self.mod=mod
  self.r=SelectiveRenderer(s,W,H,aa=1);self.w=W;self.h=H
  self.geo=[]
  for entry in [None]+list(g.get('fixtures',[])):
   pos,R=f.object(entry)
   geom=[one_part(x)for x in (entry or g)['parts']]
   self.geo.append((entry,pos,R,geom))
  self.arm=[]
  for gid,color,ar in self.r.items:
   name=s.model.body(s.model.geom_bodyid[gid]).name
   if name=='world':continue
   tint=np.asarray(color).copy()
   if tint[:3].mean()>.83:tint[:3]*=[.88,.905,.93]
   self.arm.append((gid,v(tint),ar))
  floor=f.floor;mobile=s.spec.mobile
  self.back=[]
  if not mobile:
   tc=g.get('table_color','#aaa89b')
   self.back+=[one_part(['box',[.47,0,-.036],[1.52,1.64,.072],tc]),one_part(['box',[.47,0,-.079],[1.48,1.60,.019],'#323f46'])]
   for a in [-.15,.85]:
    for b in [-.66,.66]:self.back.append(one_part(['box',[a,b,-.42],[.056,.056,.68],'#35464e']))
  self.mid=(f.shift.min(0)+f.shift.max(0))/2
  self.mid+=np.array([.29,0,.62 if mobile else .25])
  self.span=max(.0,np.ptp(f.shift,axis=0).max())
  self.weye=self.mid+np.array([1.24,-1.74,1.47])*(1+self.span*.28) * (1.29 if mobile else 1)
  self.wview=look(self.weye,self.mid)
  self.backdrop=np.zeros((H,W,3),np.uint8);self.backdrop[:]=np.linspace([76,92,101],[163,173,174],H)[:,None,:].astype(np.uint8)
  for i in np.arange(-3,3.01,.25):
   for axis in [0,1]:
    points=np.array([[-3,i,-.765],[3,i,-.765]])[:,[axis,1-axis,2]]
    if mobile:points[:,2]=0
    cp=(points-self.weye)@self.wview.T
    if min(cp[:,2])>.05:
     uv=np.int32([W/2,H/2]+cp[:,:2]/cp[:,2:]*H*1.3);cv2.line(self.backdrop,tuple(uv[0]),tuple(uv[1]),(124,139,145),1,cv2.LINE_AA)
 def paint(self,d,i,bgr=None):
  f=self.f;g=self.g;W,H=self.w,self.h;ego=bgr is not None
  if ego:eye,view=f.camera_at(i);foc=f.f*W
  else:eye,view=self.weye,self.wview;foc=H*(1.43 if self.s.spec.mobile else 1.47)
  eye,view=v(eye),v(view)
  rgb=np.empty((H,W,3),np.uint8)
  if ego:rgb[:]=cv2.cvtColor(cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
  else:rgb[:]=self.backdrop
  depth=np.full((H,W),np.inf,np.float32)
  mask=np.zeros((H,W),np.uint8);sha=np.zeros_like(mask)
  args=[W,H,float(foc),depth.ctypes.data,rgb.ctypes.data,mask.ctypes.data,sha.ctypes.data]
  pp=[view.ctypes.data,eye.ctypes.data,float(f.floor if ego or not f.spec.mobile else 0)]
  def draw(pos,R,color,ar,tag):
   p0=v(pos);r0=v(R)
   self.r.draw(*args,color.ctypes.data,tag,len(ar[1]),*(l.ctypes.data for l in ar),r0.ctypes.data,p0.ctypes.data,*pp)
  if not ego and self.back:
   # The wide camera and table remain static. Reuse the exact first RGB/depth pass.
   if not hasattr(self,'table_z'):
    for p0,r0,c,a in self.back:draw(p0,r0,c,a,0)
    self.table_z=depth.copy();self.table_rgb=rgb.copy()
   else:
    rgb[:]=self.table_rgb;depth[:]=self.table_z
  late=[]
  for entry,pos,R,parts in self.geo:
   if ego and entry and not entry.get('ego',True):continue
   at=f.world(i,pos[i]);r=f.brot[i]@R[i]
   # Frozen furniture stays registered to the world if requested.
   if entry and entry.get('fixed_world',False):at=pos[i];r=R[i]
   if entry and hasattr(self.mod,'fixture_parts'):
    change=self.mod.fixture_parts(g['eid'],g,int(round(f.X[i])),entry)
    if change is not None:parts=[one_part(c)for c in change]
   if not entry and hasattr(self.mod,'moving_parts'):
    change=self.mod.moving_parts(g['eid'],g,int(round(f.X[i])))
    if change is not None:parts=[one_part(c) for c in change]
   for pt,rt,c,ar in parts:
    params=(at+r@pt,r@rt,c,ar,3 if entry else 1)
    if c[3]<.998:late.append(params)
    else:draw(*params)
  for gid,color,ar in self.arm:
   draw(d.geom_xpos[gid],d.geom_xmat[gid],color,ar,2)
  for params in sorted(late,key=lambda a:-np.linalg.norm(eye-a[0])):draw(*params)
  small=cv2.resize(sha,(W//4,H//4));small=cv2.GaussianBlur(small,(0,0),2.8)
  shadow=cv2.resize(small,(W,H));shadow[mask!=0]=0
  sh=cv2.cvtColor(cv2.convertScaleAbs(shadow,alpha=.21 if ego else .34,beta=0),cv2.COLOR_GRAY2RGB)
  rgb=cv2.multiply(rgb,cv2.subtract(np.full_like(sh,255),sh),scale=1/255.)
  # Feather only high-frequency geometry edges, keep the source texture intact.
  edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
  soft=cv2.GaussianBlur(rgb,(3,3),.52);cv2.copyTo(soft,edge,rgb)
  bgrout=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
  if ego and hasattr(self.mod,'occlude'):
   bgrout=self.mod.occlude(g,i,f,bgrout,cv2.resize(bgr,(W,H)),mask)
  return bgrout,mask
