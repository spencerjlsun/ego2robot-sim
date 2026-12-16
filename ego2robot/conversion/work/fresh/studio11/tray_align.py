"""Time alignment and a camera-specific background mosaic. No robot poses are rewritten."""
from tray_model import *
def folder(k):return OUT/('hoyer_tray-'+k)
def load(p):return json.loads(p.read_text())
def apply(cal,p):
 K,R,t=[np.asarray(cal[z]) for z in ('K','R','t')]
 q=(np.asarray(p)@R.T+t)@K.T
 return q[...,:2]/q[...,2:]
def patch(k):
 # An empty basket frame provides the wall, complete bench and basket.
 # Its tray and shadow are replaced only inside the central white panel.
 # Draw near panel material from the start of the same take, below the rim.
 a,b,c=CASES[k]
 anchor=get_source(k,b);donor=get_source(k,a)
 info=load(DST/'scan.json')[k][a]
 cx=info[4]+info[6]/2
 desk_y=info[5]+info[7]+17
 x,y=np.meshgrid(np.arange(960,dtype='float32'),np.arange(540,dtype='float32'))
 u,v,slope,w=PIX[k][-4:]
 left,yl,right,yr=PIX[k][8:12];lim=yl+(x-left)*(yr-yl)/(right-left)
 xmax,xmin=round(u+145),round(u-145)
 lower=min(490,round(v+96))
 # Perspective-correct lateral taper. Keep the blending footprint plastic-free.
 a0=np.array([[cx-116,desk_y],[cx+116,desk_y],[cx+150,496],[cx-150,496]],'float32')
 a1=np.array([[xmin,yl],[xmax,yr],[xmax,lower],[xmin,lower]],'float32')
 mat=cv.getPerspectiveTransform(a0,a1)
 repair=cv.warpPerspective(donor,mat,(960,540),borderMode=cv.BORDER_REFLECT_101)
 def step(a,b,c):
  t=np.clip((c-a)/(b-a),0.,1.);return t*t*(3-2*t)
 q=np.arctan2(slope,w)
 dx=x-u;dy=y-v
 h=abs(dx*np.cos(q)+dy*np.sin(q))
 z=-dx*np.sin(q)+dy*np.cos(q)
 # Feather into the original desk. Protect the blue perforated front.
 tray=step(138,109,h)*step(90,72,z)*step(-124,-99,z)
 shadow=step(129,80,abs(dx))*step(76,50,dy)
 weight=np.maximum(tray,shadow)*step(0,5,y-lim)
 # Use the manually measured near edge to avoid painting outside the desk.
 edge={'00150':(468,-.04),'00540':(491,-.067),'00960':(492,-.061),'01350':(474,-.036),
 '01740':(500,-.052),'02130':(493,-.055),'02910':(502,-.021),'03300':(509,.086),
 '03690':(500,.046),'04080':(496,-.18),'04470':(478,-.10),'04860':(477,-.012),
 '05250':(457,-.047),'05640':(519,.015)}[k]
 weight*=step(2,13,edge[0]+edge[1]*dx-y)
 # Reject green and black panels connected to the outside, never the teal load.
 bad=(anchor[:,:,2]<62).astype('uint8')
 _,cc,stats,_=cv.connectedComponentsWithStats(bad)
 block=(stats[cc,4]>8000)&(cc!=0)
 weight*=step(0,8,cv.distanceTransform(np.uint8(~block),cv.DIST_L2,3))
 # Estimate slowly varying incident light independently of donor texture.
 # A weighted blur of visibly empty white panel samples removes dark tray shadows.
 trusted=(weight<.05)&(y>lim+5)&(y<edge[0]+edge[1]*dx-10)&(anchor[:,:,2]>116)
 def blur(a):
  z=cv.resize(np.float32(a),(120,68),interpolation=cv.INTER_AREA)
  return cv.resize(cv.GaussianBlur(z,(0,0),7.2),(960,540))
 field=blur(anchor*trusted[...,None])/np.maximum(blur(trusted)[...,None],.00001)
 flat=cv.resize(cv.GaussianBlur(cv.resize(repair,(120,68)),(0,0),4.),(960,540))
 grain=repair.astype('float32')-flat
 adjusted=field*.84+(flat.astype('float32')+5)*.16+grain
 composite=np.uint8(np.clip(anchor+(adjusted-anchor)*weight[...,None]+.5,0,255))
 return composite,weight,mat
def measure(k):
 a,b,c=CASES[k];samples=[]
 for i,im in videos(INPUT/('hoyer_tray-'+k+'.mp4')):
  if i<a:continue
  if i>c:break
  B0,G,R=cv.split(im)
  dark=(R<57)&(G<119)&(B0<110)
  roi=cv.cvtColor(im[:,250:718],cv.COLOR_BGR2HSV)
  m=cv.inRange(roi,(19,99,48),(41,255,255))
  m=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((5,5),np.uint8))
  _,_,box,z=cv.connectedComponentsWithStats(m)
  if len(box)<2: samples.append([i,np.nan,np.nan,np.nan,0]);continue
  j=np.argmax(box[1:,4])+1;u,v=z[j];u+=250
  q=np.arange(960)
  ys=np.argmax(dark[:315],axis=0)
  good=(ys>1)&(ys<307)&(((q>160)&(q<245))|((q>690)&(q<810)))
  if box[j,4]<900 or not 305<=u<=685 or good.sum()<30:
   samples.append([i,np.nan,np.nan,np.nan,0]);continue
  # Neglect a cropped corner. Median wall/cloth edges remain stable under occlusion.
  l=ys[good&(q<480)];r=ys[good&(q>=480)]
  if len(l)and len(r):roof=np.interp(u,[200,750],[np.median(l),np.median(r)])
  else:roof=np.median(ys[good])
  samples.append([i,u,v,roof,int(box[j,4])])
 return np.array(samples)
def align(k):
 path=folder(k);cal=load(path/'camera.json');s=load(path/'object_states.json')
 sim=apply(cal,np.array([d['objects']['obj_sponge']['pos_xyz_world']for d in s]))
 a,b,c=CASES[k];wp=load(path/'waypoints.json')
 raw=measure(k);good=np.isfinite(raw[:,1])
 if good.sum()<len(raw)*.92:raise ValueError('insufficient source detections')
 gap=raw[:,2]-raw[:,3]
 y=gaussian_filter1d(np.interp(raw[:,0],raw[good,0],gap[good]),1.1)
 # Synchronize the observed vertical excursion using the two resting states.
 desk_index=np.argmin(np.abs(np.array([w[2] for w in wp])-b))
 q=sim[wp[desk_index][0],1]
 desk_level=np.median(y[b-a-4:min(b-a+5,len(y))])
 start=np.median(y[:5])
 if c-b>20:
  stop=np.median(y[-5:]);baseline=np.interp(raw[:,0],[a,c],[start,stop])
 else:baseline=np.full(len(y),start)
 signal=sim[0,1]+(q-sim[0,1])*(y-baseline)/(desk_level-np.mean(baseline))
 groups=[(3,6)]+([(12,15)]if c-b>20 else [])
 clock=np.array([w[2]for w in wp]);original=clock.copy()
 for first,last in groups:
  trials={int(clock[first-1]):(0.,[])}
  for p in range(first,last+2):
   left,right=wp[p-1][0],wp[p][0]
   idx=np.arange(left+1,right+1)
   options=[int(clock[p])] if p>last else range(max(a,clock[p]-9),min(clock[p]+9,c)+1)
   nexts={}
   for stop in options:
    costs=[]
    for begin,(cost,path0)in trials.items():
     if not (min(4,right-left)<=stop-begin<=right-left):continue
     f=np.rint(np.interp(idx,[left,right],[begin,stop])).astype(int)-a
     penalty=np.sum((signal[f]-sim[idx,1])**2)+12*(stop-clock[p])**2
     costs.append((cost+penalty,path0+[stop]))
    if costs:nexts[stop]=min(costs)
   trials=nexts
  clock[first:last+1]=min(trials.values())[1][:-1]
 robot_frames=np.array([w[0]for w in wp]);m=np.interp(np.arange(len(s)),robot_frames,clock)
 src=np.rint(m).astype(int)
 assert np.array_equal(np.unique(src),np.arange(a,c+1))
 rows=load(path/'eef_trajectory.json')
 for i,row in enumerate(rows):
  row['source_frame_idx']=int(src[i]);row['source_time_s']=m[i]/30.
 for i,w in enumerate(wp):w[2]=int(clock[i])
 B.write(path/'waypoints.json',wp);B.write(path/'eef_trajectory.json',rows)
 B.write(path/'alignment.json',dict(source_frame_indices=src,original_anchors=original,
   anchors=clock,robot_indices=robot_frames,valid_yellow_frames=good.sum(),
   source_observations=np.nan_to_num(raw,nan=-1),signal_px=signal,
   method='The source yellow centroid is measured relative to the far cloth edge. Normalize to the two rest states and choose monotone waypoints using vertical progress. No qpos or physical trajectory is edited.'))
 print(k,clock.tolist(),flush=True)
if __name__=='__main__':
 panels=[]
 for k in (sys.argv[1:]or CASES):
  bg,mask,mat=patch(k)
  small=cv.resize(bg,(448,252));cv.putText(small,k,(8,21),0,.55,(0,150,255),1,16);panels.append(small)
  try:align(k)
  except Exception as exc:print('FAILED',k,exc,flush=True)
 while len(panels)%3:panels.append(np.zeros_like(small))
 cv.imwrite(str(DST/'plates.jpg'),np.vstack([np.hstack(panels[i:i+3])for i in range(0,len(panels),3)]),[1,95])
