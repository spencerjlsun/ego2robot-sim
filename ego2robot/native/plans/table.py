"""Manual grounding of tabletop episodes with source-frame constraints."""
import numpy as np
import cv2 as cv
from math import sin,cos,pi
def box(p,s,c,a=1,r=(0,0,0)):return ['box',p,s,c,r,None,a]
def cyl(z,d,h,c,a=1,p=(0,0),r=(0,0,0)):return ['cyl',[*p,z],[d,d,h],c,r,None,a]
def rim(z,d,h,c,w=.0016,a=1):return ['ring',[0,0,z],[d,d,h],c,None,w,a]
ivory='#d5e1dd';green='#087467';glass='#a9c6c4';silver='#e8fbfa'
def basket(w=.264,d=.147,h=.095,c='#578893',op=1):
 b=[box([0,0,.002],[w,d,.004],c,op)]
 for k in [-1,1]:
  for z in np.linspace(.003,h,9):
   b+=[box([0,k*d/2,z],[w,.003,.003],c,op),box([k*w/2,0,z],[.003,d,.003],c,op)]
  for u in np.linspace(-w*.5,w*.5,int(w/.012)):
   b+=[box([u,k*d/2,h/2],[.003,.003,h],c,op)]
  for v in np.linspace(-d*.5,d*.5,int(d/.012)):
   b+=[box([k*w/2,v,h/2],[.003,.003,h],c,op)]
  for z in [h]:
   b+=[box([0,k*d/2,z],[w,.008,.007],c,op),box([k*w/2,0,z],[.008,d,.007],c,op)]
 return b
def bottle():
 p=[cyl(0,.055,.115,glass,.23),rim(-.056,.055,.006,'#648889',.004,.6),cyl(-.052,.048,.003,silver,.27),rim(.050,.055,.005,ivory,.002,.78)]
 p+=[['ellipsoid',[0,0,.057],[.055,.055,.041],glass,None,None,.40],cyl(.073,.032,.019,glass,.52),cyl(.085,.037,.015,'#c4d4d3',.91),rim(.077,.037,.002,green,.002)]
 for z in [-.049,-.045,-.041,-.037,-.033,.027,.031,.035,.039,.043]:p.append(rim(z,.056,.0017,silver,.0013,.52))
 for k in range(18):
  a=k*2*pi/18;p+=[cyl(.085,.001,.013,'#c8d6cf',.80,(.0185*cos(a),.0185*sin(a)))]
 for a in [0,90,180,270]:
  x,y=sin(a*pi/180),-cos(a*pi/180)
  p+=[box([.027*x,.027*y,0],[.023,.001,.049],'#b9d1cc',.46,[0,0,a]),box([.0275*x,.0275*y,.018],[.019,.001,.014],green,.84,[0,0,a])]
  for z in [-.014,-.010,-.006,.004]:p.append(box([.0277*x,.0277*y,z],[.016,.001,.0015],'#558481',.85,[0,0,a]))
  p.append(box([.0276*x,.0276*y,-.021],[.014,.001,.003],'#a54b52',.67,[0,0,a]))
 for a in [-.72,1.12]:p.append(box([.027*sin(a),-.027*cos(a),.003],[.0015,.0015,.085],silver,.78))
 return p
def bottles(e):
 k=e[-5:]
 # Coordinates are in a stabilized basket frame. The signed roll is independent of planar heading.
 ref,side,bin0,mat,mat2,yaw,roll,marks,rect={
 '04860':(85,-1,(.49,.291),(.443,.627),None,-76,-90,[17,33,39,50,62,71,78,91,101,107,120,132,139,150],[.336,.512,.553,.747]),
 '03780':(0,1,(.446,.286),(.548,.596),(.573,.627),19,-90,[15,28,33,43,51,56,65,87,96,101,111,126,132,142],[.486,.45,.633,.755]),
 '01260':(0,1,(.461,.303),(.551,.547),(.627,.617),-13,0,[2,18,23,32,40,47,56,77,86,94,104,117,122,134],[.465,.428,.611,.697]),
 '00900':(74,1,(.393,.283),(.544,.57),None,-9,0,[6,25,31,39,47,55,63,89,97,104,114,123,129,142],[.419,.42,.608,.697])}[k]
 tobin=mat2 is not None
 u,v0=bin0
 A=[u,v0,.074,0,0];L=[u,v0-.064,.199,0,0]
 def put(pt):return [*pt,.030 if roll else .058,yaw,roll]
 M=put(mat);N=put(mat2 or mat)
 def mid(pt):return [pt[0]*.72+u*.28,pt[1]-.147,.171,yaw*.78,roll*.6]
 pose=([M,M,M,mid(M),L,A,A,A,A,A,L,mid(N),N,N] if tobin else [A,A,A,L,mid(M),M,M,M,M,M,mid(M),A,A,A])
 # independent lift over the front lip in both directions
 if tobin:
  marks.insert(12,marks[11]+3);pose.insert(12,N)
 else:
  marks.insert(11,marks[11]-5);pose.insert(11,L)
 keys=[];obj=[];angles=[]
 for i,(f,p) in enumerate(zip(marks,pose)):
  x,y,z,a,t=p;obj.append([f,x,y,z,a]);angles.append([f,t,0,0])
  closed=i in [2,3,4,5,9,10,11,12]
  if i in (0,6,7,14):
   # No tool drift while a jaw is engaged.
   x+=side*(.115 if i in [6,7] else .175);y+=.11;z=.193
  keys.append([f,x,y,z,a,int(closed)])
 return dict(title={'04860':'Tip a bottle and return it upright','03780':'Recover a bottle from its side','01260':'Move a capped bottle across the basket','00900':'Lift and replace an upright bottle'}[k],subject='Clear ribbed bottle with white cap and green print',action='Cross the basket lip, set down, regrasp and reverse the transfer.',notes='The side-lying cases rotate around the jaw axis. The basket anchors the view. Cap and label pose are approximate.',start=marks[0],end=marks[-1],ref=ref,front={85:(.335,.640),0:(.338,.654) if k=='01260' else (.33,.637),74:(.296,.623)}[ref],robot='panda',span=.84,tilt=63,side=side,mode='track',size=.055,keys=keys,tilt_keys=angles,object_keys=obj,parts=bottle(),patch=[rect],fixtures=[dict(at=[u,v0+.047,0,0],parts=basket(),ego=False)],table_color='#8da4a2')
def pair(e):
 first=e.endswith('03060')
 parts=[box([0,0,-.012],[.060,.076,.006],'#144738'),box([0,0,.002],[.060,.076,.023],'#dac34b'),box([0,0,.0139],[.0595,.075,.001],'#e9d253')]
 rng=np.random.default_rng(13)
 for i in range(42):parts+=[cyl(.0145,.0014,.0003,'#c8af3c',.75,rng.uniform([-.027,-.035],[.027,.035]))]
 tube=[cyl(0,.020,.069,ivory,1,(0,0),[90,0,0]),cyl(0,.0208,.043,'#108780',1,(0,0),[90,0,0]),box([0,-.006,.010],[.009,.013,.001],'#a7cbc6')]
 for y in [-.021,-.018,.013,.017]:tube+=[box([0,y,.010],[.01,.001,.001],ivory)]
 if first:
  t=[104,128,136,145,154,163,169,184,197,205,211,222,230,239,246,258]
  sg=[.409,.67,.016,-55];sm=[.452,.443,.023,-55];tg=[.614,.653,.011,32];tm=[.548,.464,.018,66]
  rect=[[.342,.532,.481,.798],[.56,.545,.667,.784]];ref=103
 else:
  t=[25,43,50,57,64,72,78,90,103,114,121,131,138,151,158,170]
  sg=[.662,.539,.016,3];sm=[.534,.435,.024,-4];tg=[.359,.569,.011,-4];tm=[.466,.451,.017,-30]
  rect=[[.604,.449,.700,.647],[.325,.476,.407,.682]];ref=173
 def get(a,b,side):
  k=[];obj=[]
  for i,n in enumerate(t):
   u,v,z,r=(a if i<=3 or i>=12 else b)
   if i in [3,4,11,12]:z=.138;v-=.101
   obj.append([n,u,v,z,r]);close=i in [2,3,4,5,10,11,12,13]
   if i in [0,7,8,15]:v+=.195;u+=side*.122;z=.152
   k.append([n,u,v,z,r,int(close)])
  return k,obj
 p,so=get(sg,sm,-1 if first else 1);q,to=get(tg,tm,1 if first else -1)
 goals=[p,q] if first else [q,p]
 return dict(title='Pack and unpack a sponge and tube' if first else 'Return a tube and scrub pad to the mat',subject='Yellow scrub sponge, teal tube and clear open bin',action='Lift two items independently. Lower both into the bin, release and restore their order on the mat.',notes='Each pad pair has a separate grasp path. The bin stays in the source plate.',start=t[0],end=t[-1],ref=ref,span=.81,tilt=64,robot='dual_panda',mode='track',size=.059,sizes=[.060,.021] if first else [.021,.060],keys=p,object_keys=so,goals_keys=goals,yaw_keys_per_arm=[[[a[0],a[4]]for a in k]for k in goals],parts=parts,fixtures=[dict(keys=to,parts=tube),dict(at=[.496,.442,0,0],ego=False,parts=basket(.161,.098,.052,ivory,.4))],patch=rect,separation=.132,table_color='#a2b7b6')
def china():
 # Porcelain lid, blue eight-petal medallion and pinstripes.
 blue='#353054';white='#bab4b8'
 p=[cyl(0,.184,.019,'#6c4942'),cyl(.009,.182,.006,white),rim(.013,.182,.005,blue,.003),rim(.013,.173,.003,blue,.0015),rim(.013,.050,.003,blue,.011)]
 for a in np.arange(0,360,45):
  def polar(d,b):return [d*cos(np.deg2rad(a+b)),d*sin(np.deg2rad(a+b))]
  for sign in [-1,1]:
   xy=[polar(.018+i*.064,sign*19*sin(pi*i)) for i in np.linspace(0,1,10)]
   for x,y in zip(xy[:-1],xy[1:]):
    v=np.subtract(y,x)
    p.append(box([*np.mean([x,y],axis=0),.0133],[np.linalg.norm(v)+.001,.0027,.002],blue,1,[0,0,np.rad2deg(np.arctan2(v[1],v[0]))]))
  p+=[cyl(.013,.006,.002,blue,1,polar(.064,22.5)),box([*polar(.055,0),.013],[.059,.002,.002],blue,1,[0,0,a])]
 # Two rim grasps clear the exposed patterned dish.
 obj=[[81,.638,.461,.147,3],[97,.571,.351,.079,1],[138,.571,.351,.079,1],[151,.601,.34,.139,3],[167,.695,.528,.187,-9],[182,.706,.505,.184,-11],[197,.636,.393,.14,-6],[211,.571,.351,.08,0],[219,.571,.351,.08,0]]
 return dict(title='Lift a blue floral lid from the stack',subject='A circular eight-petal porcelain lid and decorated serving dishes',action='Seat the lid, raise it to reveal the patterned dish and return it to the stack.',notes='Two opposed edge clamps replace direct palm support. The lower shelf is a reconstructed occlusion region.',start=81,end=219,ref=170,span=.958,tilt=75,robot='dual_panda',mode='track',size=.014,separation=.178,keys=[k+[1]for k in obj],parts=p,fixtures=[dict(at=[.566,.354,.050,0],parts=[cyl(0,.188,.044,'#715955'),cyl(.022,.185,.006,'#aca0a0')]+[rim(.025,.19-i*.023,.003,blue,.006)for i in range(6)]+[cyl(.026,.009,.002,blue,1,(.075*cos(a),.075*sin(a)))for a in np.linspace(0,2*pi,28)])],table_color='#593531')
def cup():
 p=[cyl(0,.046,.064,'#c5d3d1',.31),rim(-.032,.047,.003,'#dae1de',.002,.72)]
 for j in range(10):p+=[rim(.027+.003*j,.052,.002,'#ebf7f5',.0016,.85)]
 return p
def cups():
 # Belt motion carries the cup stacks down-left. Interception, not a pick and place.
 c=cup();fixtures=[]
 def at(i,j):
  return [[f,x+.049*i-.037*j,y-.045*i-.049*j,.046,-4]for f,x,y in [(151,.704,.34),(195,.699,.374),(219,.659,.508),(241,.63,.607),(266,.596,.632),(269,.595,.633)]]
 for i in range(3):
  for j in range(5):
   if i or j:fixtures+=[dict(keys=at(i,j),parts=c,cup_row=j)]
 fixtures+=[dict(keys=[[151,.19,.754,.026,17],[216,.114,.772,.026,17],[269,-.05,.876,.026,18]],parts=[cyl(0,.063,.329,'#b7b9c1',1,(0,0),[0,90,0])]+[['ring',[x,0,0],[.065,.065,.001],'#ebebed',[0,90,0],.001]for x in np.linspace(-.161,.161,42)])]
 return dict(title='Intercept stacked cups on a conveyor',subject='Translucent ribbed stacks on a green belt',action='Track the incoming rows and close around two leading stacks as the clip ends.',notes='The video ends at first interception. There is no subsequent destination in this window.',start=151,end=269,ref=150,span=1.11,tilt=49,robot='dual_panda',mode='track',size=.05,separation=.121,keys=[[151,.512,.99,.118,0,0],[223,.52,.95,.103,0,0],[238,.552,.88,.103,0,0],[257,.642,.66,.115,15,0],[265,.646,.589,.071,23,.28],[269,.644,.588,.071,23,1]],object_keys=at(0,0),parts=c,fixtures=fixtures,table_color='#135d46')
def build(eid,spec,meta):
 if eid.startswith('hoyer_reorient'):return bottles(eid)
 if eid in ('hoyer_pick-00156','hoyer_pick-03060'):return pair(eid)
 if eid=='humyn_c2f5f31f-01140':return china()
 if eid=='galafinger_04-00450':return cups()
 raise KeyError(eid)
def plate(e,g,im,n):
 h,w=im.shape[:2];mask=np.zeros((h,w),np.uint8)
 if g.get('patch'):
  for x,y,X,Y in g['patch']:
   a,b=np.int32([x*w,y*h]);c,d=np.int32([X*w,Y*h])
   cv.ellipse(mask,((c+a)//2,(b+d)//2),((c-a)*3//5,(d-b)*3//5),0,0,360,255,-1)
  if e.endswith('00156'):
   mask[:,int(w*.703):]=0
  dst=cv.inpaint(cv.resize(im,(w//3,h//3)),cv.resize(mask,(w//3,h//3)),5,cv.INPAINT_NS)
  dst=cv.resize(dst,(w,h))
  if e.endswith("00156"):
   x,y=np.meshgrid(np.arange(w),np.arange(h));use=(x>.584*w)&(x<(0.645+.10*y/h)*w)&(y>h*.425)&(y<h*.68)
   dst[use]=im[y[use],x[use]-int(w*.118)];mask[use]=255
 elif e.startswith('humyn'):
  # Back of shelf repaired with local samples of the dark wood and the unoccluded cabinet edge.
  cv.fillPoly(mask,[np.int32(np.array([(.398,1),(.40,.80),(.388,.699),(.402,.532),(.476,.369),(.56,.372),(.59,.328),(.692,.31),(.785,.362),(.869,.514),(.839,.802),(.913,1)])*[w,h])],255)
  dst=cv.inpaint(cv.resize(im,(w//4,h//4)),cv.resize(mask,(w//4,h//4)),5,cv.INPAINT_NS);dst=cv.resize(dst,(w,h))
  for a,b,y,c in [(.642,.516,.11,(35,26,51)),(.757,.632,.013,(55,44,88)),(.774,.647,.075,(39,25,46)),(.851,.725,.017,(79,58,102))]:
   cv.line(dst,(int(.365*w),int(h*a)),(int(.9*w),int(h*b)),c,int(h*y))
 else:
  cv.fillPoly(mask,[np.int32(np.array(p)*[w,h]) for p in [[(.014,.81),(.024,.917),(.155,.883),(.383,.741),(.361,.601),(.017,.767)],[(.42,.783),(.49,.685),(.565,.68),(.75,.865),(.94,1),(.44,1)],[(.19,1),(.195,.954),(.27,.961),(.295,1)]]],255)
  dst=cv.inpaint(cv.resize(im,(w//3,h//3)),cv.resize(mask,(w//3,h//3)),5,cv.INPAINT_NS);dst=cv.resize(dst,(w,h))
  cv.line(dst,(int(.483*w),h),(int(.731*w),int(.778*h)),(184,185,184),int(h*.017))
 alpha=cv.GaussianBlur(mask,(15,15),3).astype(float)[:,:,None]/255.
 return np.uint8(np.clip(im*(1-alpha)+dst*alpha,0,255)),mask

def fixture_parts(eid,g,n,entry):
 if 'cup_row' in entry and n<178+13*entry['cup_row']:return []
def occlude(g,i,f,render,plate,mask):
 if not g.get('front'):return render
 h,w=mask.shape
 btm=float(f.object()[0][i,2])
 u0,v0=g['front']
 # Depth-order the stationary basket front when the bottle sits behind it.
 if f.project(f.object()[0][i])[1]<.40 and btm<.149:
  y,x=np.ogrid[:h,:w]
  sel=(mask==1)&(y/h>=u0+(x/w-.467)*(-.09 if g['ref']==74 else -.018))&(y/h<u0+.14)
  render[sel]=np.uint8(plate[sel]*.9+render[sel]*.1)
 return render
