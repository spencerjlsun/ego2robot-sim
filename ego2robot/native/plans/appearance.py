"""Unify source silhouettes, with conservative repair of persistent sleeves and hands."""
import cv2 as cv,numpy as np
def configure(g,raw,review):
 a=raw['observation']; subject=a['subject'].lower()
 hand_protection=any(k in (subject+' '+a['action']).lower()for k in ['glove','terminal','grinder','grinding','tool','scrub','wash','arm','sleeve','bore','sink','drawer','connector','circuit','solder'])
 secondary_detail(g,review['review'])
 if hand_protection or g.get('sleeve_protection'):
  polygons=[]
  for p in a['remove']:
   try:xy=np.array(p,float).reshape(-1,2)
   except (ValueError,TypeError):continue
   if len(xy)>=3:polygons.append(np.clip(xy/1000,0,1))
  g['masks']+=polygons
  g['sleeve_protection']=True
 # A thin sheet should have several folds even under a coarse ellipsoid annotation.
 for x in g['fixtures']:
  if not x.get('secondary') or not any(k in x['name'].lower()for k in ['cloth','towel','rag','fabric']):continue
  if len(x['parts'])!=1 or x['parts'][0][0]!='ellipsoid':continue
  _,pos,sz,color,*_=x['parts'][0];x['parts']=[]
  shade=np.array(list(bytes.fromhex(color.lstrip('#'))))
  for j in range(6):
   b='#'+bytes(np.clip(shade*(.79+.05*j),0,255).astype('uint8')).hex()
   x['parts'].append(['ellipsoid',np.array(pos)+sz*[(j-2.5)*.147,.07*np.sin(j*3.8),.15*np.cos(j)],sz*[.27,.85-.07*abs(j-3.),1.2],b,[4,-6+3*j,6*np.sin(j)]])
  if g['source_mode']=='hinge':x['visible_until']=float(np.asarray(x['keys'])[min(2,len(x['keys'])-1),0])
 return g
def protect(frame,mask):
 h,w=mask.shape
 # Recover glove and sleeve borders using connected color regions that intersect the annotation.
 ycc=cv.cvtColor(frame,cv.COLOR_BGR2YCrCb)
 skin=cv.inRange(ycc,(18,132,74),(251,181,128))
 skin=cv.morphologyEx(skin,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
 n,lab,b,_=cv.connectedComponentsWithStats(skin);counts=np.bincount(lab[mask>0],minlength=n)
 for j in np.flatnonzero((counts>.20*b[:,4])&(b[:,4]>.001*w*h)&(b[:,4]<.22*w*h)):
  if j:mask[lab==j]=255
 k=2*max(2,round(w*.012))+1
 return cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
def rescale(g):
 """For large mobile loads, convert absolute floor estimates to mount height and preserve projected size."""
 if not g['dynamic'] or g['raw_span_m']<=1.395 or g.get('rim_plan'):return g
 factor=g['span']/g['raw_span_m']
 g['load_scale']=factor
 for obj in [g]+[d for d in g['fixtures']if d.get('secondary')]:
  for shape in obj['parts']:
   shape[1]=np.array(shape[1])*factor
   shape[2]=np.array(shape[2])*factor
   if len(shape)>5 and shape[5]is not None:shape[5]*=factor
 g['physical_dims_m']=np.asarray(g['physical_dims_m'])*factor
 g['grip_local']=np.array(g['grip_local'])*factor
 if 'goals_keys'in g:
  for i,key in enumerate(g['goals_keys']):
   x=np.asarray(key).copy()
   x[:,3]=np.clip(x[:,3]-(.49 if np.median(x[:,3])>.42 else 0.),.04,.30)
   g['goals_keys'][i]=x
 return g

def planar_restore(ref,plate,mask):
 """Reject ghosts when a stationary payload repeatedly occupies its own removal mask.
 Fit local shading only if the image band around the hole has a dominant substrate.
 """
 dst=plate.copy()
 h,w=mask.shape
 n,lab,rect,_=cv.connectedComponentsWithStats(mask)
 for j in range(1,n):
  x,y,b,a,area=rect[j]
  if not (.0003<area/h/w<.125) or b>.48*w or a>.65*h:continue
  r=max(8,round(.024*w));ys=slice(max(0,y-r),min(h,y+a+r));xs=slice(max(0,x-r),min(w,x+b+r))
  region=np.uint8(lab[ys,xs]==j)
  dist=cv.distanceTransform(1-region,cv.DIST_L2,3)
  u,v=np.nonzero((dist>r*.27)&(dist<r)&(mask[ys,xs]==0))
  if len(u)<60:continue
  colors=ref[ys,xs][u,v].astype(float)
  med=np.median(colors,axis=0);ix=np.max(abs(colors-med),axis=1)<22
  if ix.mean()<.47:continue
  M=np.stack([(u-a/2)/a,(v-b/2)/b,np.ones(len(v))],axis=1)
  coeff=np.linalg.lstsq(M[ix],colors[ix],rcond=None)[0]
  coeff[:2]=np.clip(coeff[:2],-17,17)
  if np.median(abs(np.einsum('ij,jk->ik',M[ix],coeff)-colors[ix]))>5:continue
  i,k=np.nonzero(region)
  shading=coeff[2]+(i[:,None]-a/2)/a*coeff[0]+(k[:,None]-b/2)/b*coeff[1]
  noise=np.random.default_rng(42).normal(0,1.25,size=(len(i),1))
  dst[ys,xs][i,k]=np.clip(shading+noise,0,255).astype(np.uint8)
 return dst

def pale_worktop(g,ref):
 if g['dynamic'] or g.get('sleeve_protection'):return False
 # A homogeneous light, cool mat between darker margins admits local planar reconstruction.
 h,w=ref.shape[:2]
 b,g1,r=cv.split(cv.resize(ref,(96,54)).astype(float))
 good=(b>128)&(g1>117)&(r>87)&(b>=r+12)&(b-r<77)&(abs(g1-b)<28)
 return good[13:44,34:62].mean()>.43 and good[13:44,:18].mean()<.28 and good[13:44,-18:].mean()<.28

def secondary_detail(g,a):
 """Treat ground-referenced secondary heights relative to their work surface.
 Use transparent thin walls for glassware and a seamed package for food packets.
 """
 for o in g.get('fixtures',[]):
  if not o.get('secondary'):continue
  name=o['name'].lower()
  glass=('clear'in name and ('tumbler'in name or 'drinking glass'in name))
  packet='packet'in name
  if not (glass or packet):continue
  track=np.asarray((a.get('secondary')or {}).get('track'),float)
  if len(track) and track.ndim==2 and min(track[:,3])>550:
   points=np.asarray(o['keys']).copy()
   pts=np.interp(points[:,0],track[:,0],track[:,3])
   points[:,3]=np.minimum(.24,(pts-min(pts))/1000+.012)
   o['keys']=points
  typ,pos,sz,color,*_=o['parts'][0];w,h,d=sz
  if glass and typ in ('cyl','cylinder'):
   o['parts']=[['ring',[0,0,d*.5],[w,h,d],color,[0,0,0],.002,.28],
               ['cyl',[0,0,.003],[w*.96,h*.96,.006],'#b1c3c8',[0,0,0],None,.51],
               ['ring',[0,0,d-.0015],[w*1.015,h*1.015,.003],'#e9eff1',[0,0,0],.002,.82]]
   if g['dynamic']:
    g['follow_hand']=True
    o['visible_from']=max(0,int(track[0,0]) - 8)
  if packet and typ=='box':
   # A low-profile, crimped sachet with an inset panel and a printed leaf motif.
   w,h,d=w*.77,h*.78,min(.014,d)
   def part(t,x,y,z,dx,dy,dz,c,r=0):return [t,[x*w,y*h,z*d],[dx*w,dy*h,dz*d],c,[0,0,r]]
   items=[part('box',0,0,.39,.95,.91,.76,'#27633d'),part('ellipsoid',0,0,.47,.96,.92,1.,color)]
   for side in (-1,1):
    items.append(part('box',.47*side,0,.38,.06,.96,.14,'#e2b843'))
    items.append(part('box',0,.43*side,.56,.91,.034,.20,'#97b161'))
   items.extend([part('box',-.18,.18,.97,.41,.28,.043,'#ecce4f',-5),part('ellipsoid',-.18,.18,1.01,.31,.17,.035,'#bd3e23',-5)])
   for i in range(7):
    items.append(part('ellipsoid',.06+.115*(i%3),-.19+.163*(i//3),.99,.19,.1,.06,['#d1dc7c','#348343','#80ad4e'][i%3],(i*37+20)%150))
   o['parts']=items
   g['sleeve_protection']=True
 return g

def hand_margin(frame,mask):
 """Grow the removal only along a brown hand connected to a frame edge."""
 h,w=mask.shape
 small=cv.resize(frame,(360,202),interpolation=cv.INTER_AREA)
 b,g,r=cv.split(small.astype('int16'));hsv=cv.cvtColor(small,cv.COLOR_BGR2HSV)
 arm=np.uint8(((hsv[...,0]<21)|(hsv[...,0]>173))&(r-b>18)&(r-g>9)&(r>39)&(g>b-13)&(hsv[...,1]>51))
 arm=cv.morphologyEx(arm,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
 n,l,st,_=cv.connectedComponentsWithStats(arm)
 m=np.zeros_like(arm)
 for i in range(1,n):
  a,b,wid,ht,area=st[i]
  if (a+wid>340 or b+ht>=192 or a<10) and 275<area<12600 and wid>22:m[l==i]=255
  elif a>188 and b+ht>103 and 320<area<5800 and max(wid,ht)>40:
   m[l==i]=255
 if m.any():
  cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,15)),dst=m)
  mask=cv.max(mask,cv.resize(m,(w,h),interpolation=cv.INTER_NEAREST))
 return mask
