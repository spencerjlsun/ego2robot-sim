"""Source-specific calibration and geometric evidence for clear-bin loading."""
from pick_scan import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
# Clockwise from upper left of clear bin. Locations extrapolate rounded rim corners.
corners={
156:(360,173,527,153,541,236,366,260),
510:(386,202,545,192,557,272,389,286),
900:(388,212,544,198,555,277,386,292),
1260:(379,187,531,156,557,236,392,275),
1620:(390,168,547,167,558,251,384,250),
1980:(413,167,566,170,578,251,411,250),
2340:(397,170,550,170,562,251,392,252),
2700:(386,159,546,155,558,237,384,245),
3450:(398,181,549,185,562,264,397,263),
3810:(379,279,554,282,566,390,369,389),
4140:(366,281,539,278,554,384,356,392),
4500:(300,282,473,262,515,369,314,399),
4860:(372,299,541,287,560,393,361,413),
5250:(344,277,509,263,529,365,334,388),
5640:(352,261,521,271,551,384,345,374),
6000:(361,252,529,270,549,378,344,355),
6360:(361,172,529,176,547,275,347,273),
6720:(377,260,536,264,554,357,365,354)}
def source_markers(im):
 h,s,v=cv.split(cv.cvtColor(im,cv.COLOR_BGR2HSV))
 masks=[(h>=18)&(h<=41)&(s>85)&(v>100),(h>=75)&(h<=110)&(s>100)&(v>73)]
 data=[]
 for j,mask in enumerate(masks):
  mask[:80]=False;mask[:,:215]=False;mask[:,740:]=False
  c=cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
  cons=cv.findContours(c,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
  choices=[]
  for co in cons:
   size=cv.contourArea(co)
   rec=cv.minAreaRect(co);u,v=rec[0];mn,mx=sorted(rec[1])
   if not (.27*(700,160)[j]<size<(13500,2600)[j] and mn>6 and mx<151 and 90<v<448):continue
   score=abs(np.log(size/(5800,790)[j]))+abs(np.log(mx/mn/(1.36,2.1)[j]))+abs(size/(mx*mn)-.9)
   choices.append((score,rec))
  if not choices:raise ValueError(j)
  choice=min(choices)[1]
  data.append(cv.boxPoints(choice).astype(float))
 return np.array(data)
def project(K,R,t,pt):
 h=(np.array(pt)@R.T+t)@K.T
 return h[...,:2]/h[...,2,None]
def invert(K,R,t,uv,z):
 ray=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@R
 eye=-R.T@t
 return (eye+ray*((z-eye[-1])/ray[:,2,None]))[:,:2]
def fit(k):
 near=k>=3810
 cx=.338 if near else .502
 world=np.array([[cx+.081,.109,.065],[cx+.081,-.109,.065],[cx-.081,-.109,.065],[cx-.081,.109,.065]])
 measured=np.reshape(corners[k],(4,2))
 initial=measured.mean(0);angle=np.rad2deg(np.arctan2(*(measured[1]-measured[0])[::-1]))
 seed=np.array([*initial,0,54,np.clip(angle,-4,4),551,.66 if near else .75])
 def decode(par):
  u,v,yaw,pitch,roll,f,z=par
  y,p,r=np.deg2rad([yaw,pitch,roll]);s,c=np.sin(y),np.cos(y)
  R=Rot.from_rotvec([0,0,r]).as_matrix()@np.array([[s,-c,0],[-c*np.sin(p),-s*np.sin(p),-np.cos(p)],[c*np.cos(p),s*np.cos(p),-np.sin(p)]])
  K=np.array([[f,0,479.5],[0,f,269.5],[0,0,1.]])
  return K,R,np.linalg.solve(K,[u,v,1])*z-R@[cx,0,.065]
 def err(par):return np.r_[((project(*decode(par),world)-measured)/3).ravel(),(par-seed)/[8,8,12,5,2.4,42,.08]]
 par=least_squares(err,seed).x
 K,Rc,t=decode(par)
 im=cv.imread(str(LAB/f'{k}.png'))
 marks=source_markers(im)
 out={}
 for j,(name,m)in enumerate(zip(['sponge','tube'],marks)):
  xy=invert(K,Rc,t,m,[.037,.021][j])
  v=np.diff(xy,axis=0);d=np.linalg.norm(v,axis=1)
  yaw=np.rad2deg(np.arctan2(*v[d.argmax()][::-1]));yaw=(yaw+90)%180-90
  out[name]=dict(xy=xy.mean(0),yaw=yaw,box=m,size=[d.max(),d.min()])
 return dict(k=k,cx=cx,K=K,R=Rc,t=t,calibration=par,observed_bin_quad=measured,projected_bin_quad=project(K,Rc,t,world),**out)
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,default=lambda x:x.tolist())+'\n')
def compact(p):
 return tuple(np.round(np.r_[p['xy'],p['yaw'],p['size']],3))
if __name__=='__main__':
 for k in windows:
  if k in (2340,3450,4860):cv.imwrite(str(LAB/f'{k}b.png'),frames(k,[windows[k][-1]])[0])
  g=fit(k);print(k,*(np.round(np.r_[g[x]['xy']*1000,g[x]['yaw'],np.array(g[x]['size'])*1000]).astype(int) for x in ('sponge','tube')),g['calibration'].round().astype(int))
  save(LAB/f'fit{k}.json',g)
