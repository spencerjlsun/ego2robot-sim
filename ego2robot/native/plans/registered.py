"""Episode-independent grounding, object-relative retargeting and plate synthesis."""
from core.agent.registration import parse,metric,hexcolor
import numpy as np,cv2 as cv
from pathlib import Path
def build(eid,raw,m):
 d=parse(raw,m);a=raw['observation'];r=d['robot'];t=d['track'];dual=raw['request']['arms']==2;mobile=raw['request']['mobile']
 # Preserve image coordinates. Bound monocular scale using the work envelope.
 tilt=max(44,d['pitch']);span=np.clip(d['span'],.31,1.38 if dual else 1.24)
 dim=d['dims'];zmin=.095 if r=='dexterous_allegro' else (.052 if r=='ur5e' else .034)
 offset=np.clip(d['grasp'],[-.20,-.18,-.18],[.20,.18,.18])
 t[:,3]=np.clip(t[:,3],.005,.30)
 keys=t[:,:6].copy()
 # Keep grasp intent through large between-key translations, with a pause at each seating.
 if a['mode']=='carry':
  extra=[]
  for p,q in zip(keys,keys[1:]):
   dist=np.linalg.norm((p[1:3]-q[1:3])*[span,span*d['aspect']])
   if dist>.047 and q[0]-p[0]>=5 and min(p[5],q[5])<.87:
    for w in (.18,.82):
     z=p+(q-p)*(w if min(p[5],q[5])>.45 else (.06 if w<.5 else .94));z[0]=p[0]+w*(q[0]-p[0]);z[5]=1.
     if min(p[5],q[5])<.2 and abs(p[3]-q[3])<.04:z[3]+=.015
     extra.append(z)
    if max(p[3],q[3])<.07:
     z=(p+q)/2;z[3]+=.062;z[5]=1.;extra.append(z)
  if extra:
   keys=np.vstack([keys,extra]);keys=keys[np.argsort(keys[:,0])]
 mode='carry'if a['mode']in ('carry','slide','hinge','insert','twist')else 'tool'
 yaw=t[:,4].copy()
 if a['mode'] in ('twist','hinge'):yaw=np.clip(yaw-yaw[0],-65,65)
 else:
  yaw=np.rad2deg(np.unwrap(2*np.deg2rad(yaw)))/2
  yaw-=round(np.median(yaw)/90)*90
  yaw=np.clip(yaw,-47,47)
 if a['mode']=='wipe':yaw[:]=np.median(yaw)
 g=dict(eid=eid,robot=r,start=0,end=m['total_frames']-1,ref=d['ref'],subject=a['subject'],title=a.get('title',a['subject']),action=a.get('action',raw['request']['label']),notes=a.get('uncertainty','Monocular scale'),source_signature=raw['signature'],source_mode=a['mode'],mode=mode,span=float(span),tilt=tilt,lens=1.36,reach=.45 if r not in ('iiwa','ur5e')else .52,lateral=0.,incline=6 if dual else 10,splay=9 if dual else 0,keys=keys,object_keys=keys[:,:5],tilt_keys=np.column_stack([t[:,0],t[:,6:8],np.zeros(len(t))]),grip_local=offset,grip_yaw_keys=np.c_[t[:,0],yaw],size=float(np.clip(float(a['gap'])/1000,.007,.076)),parts=d['parts'],fixtures=[],masks=d['masks'],dynamic=mobile,clearance=zmin,approach_m=.068,physical_dims_m=dim,raw_span_m=d['span'],constraints=dict(arm_radius=[.25,.80],speed=.6,angular=1.5,joint=2.175))
 if not dual and not mobile:
  g.update(azimuth=32 if np.median(keys[:,1])<.5 else -32,incline=24 if r!='ur5e' else 16)
 if mobile:g['mobile']=d['base']
 if dual:
  h=d['hands'];g.update(separation=float(np.clip(dim[0]*.82,.17,.49)),base_separation=.54)
  if len(h)>1:
   g.update(goals_keys=[h[:,[0,1,2,3]],h[:,[0,5,6,7]]],grip_keys=[h[:,[0,4]],h[:,[0,8]]])
 if a['kind']=='drawer' and np.ptp(keys[:,2])>.015:
  use=keys[keys[:,5]>.68]
  if len(use)>1 and abs(use[0,2]-use[-1,2])>.01:
   g['rail']=dict(first=use[0,0],last=use[-1,0],axis=[0,1,0])
 fx=a.get('fixture')or {}
 if fx and 'u'in fx and 'v'in fx:
  sz=metric(fx.get('dims',[85,85,50]),.003,1.25);color=hexcolor(fx.get('rgb','acb6ad'))
  shape=fx.get('shape','box');x,y,z=sz
  if shape=='bin':
   pieces=[['box',[0,0,-z/2+.002],[x,y,.004],color]]
   for side in [-1,1]:
    pieces.extend([['box',[side*(x/2-.003),0,0],[.006,y,z],color],['box',[0,side*(y/2-.003),0],[x,.006,z],color]])
  else:pieces=[[shape if shape in ('box','cyl','ring','ellipsoid','capsule')else 'box',[0,0,0],sz,color]]
  g['fixtures'].append(dict(name=fx.get('name','support'),at=[fx['u']/1000,fx['v']/1000,sz[2]/2,0.],ego=False,fixed_world=mobile,parts=pieces))
 return g
def plate(eid,g,frame,index):
 h,w=frame.shape[:2];mask=np.zeros((h,w),np.uint8)
 for p in g['masks']:
  cv.fillPoly(mask,[np.rint(np.array(p)*[w,h]).astype(np.int32)],255)
 from plans.appearance import pale_worktop
 rad=2*round(.011*w)+1 if pale_worktop(g,frame) else 11
 mask=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(rad,rad)))
 if g.get('sleeve_protection'):
  from plans.appearance import protect
  mask=protect(frame,mask)
 if g.get('follow_hand'):
  from plans.appearance import hand_margin
  mask=hand_margin(frame,mask)
 if not mask.any():return frame,mask
 if g.get('dynamic'):
  # Reject stationary reference arm silhouettes far from current hands.
  skin=cv.inRange(cv.cvtColor(frame,cv.COLOR_BGR2YCrCb),(21,137,77),(243,179,125))
  n,labels,stats,_=cv.connectedComponentsWithStats(cv.morphologyEx(skin,cv.MORPH_CLOSE,np.ones((7,7),np.uint8)))
  if 'goals_keys' in g:
   focus=np.zeros_like(skin)
   for ks in g['goals_keys']:
    ks=np.asarray(ks);ctr=tuple(np.int32(np.multiply([np.interp(index,ks[:,0],col)for col in ks[:,1:3].T],[w,h])))
    cv.circle(focus,ctr,max(18,int(.093*w)),255,-1)
   for j in np.unique(labels[focus>0]):
    if j and .002<stats[j,4]/(h*w)<.175:mask[labels==j]=255
  # Keep contemporary background and track the payload footprint through the clip.
  uv=[np.interp(index,np.asarray(g['keys'])[:,0],a) for a in np.asarray(g['keys'])[:,1:3].T]
  dims=g['physical_dims_m']
  cv.ellipse(mask,tuple(np.int32(np.multiply(uv,[w,h]))),tuple(np.int32(np.clip(np.array([dims[0],max(dims[1:])])*w/g['span']*.48,6,w*.23))),0,0,360,255,-1)
 scale=min(1,290/max(w,h))
 small=cv.resize(frame,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
 holes=cv.resize(mask,small.shape[1::-1],interpolation=cv.INTER_NEAREST)
 fill=cv.inpaint(small,holes,4,cv.INPAINT_NS)
 if g.get('sleeve_protection'):
  dist=cv.distanceTransform(holes,cv.DIST_L2,3)
  mix=np.clip(dist/10,0,1)[:,:,None]
  soft=cv.GaussianBlur(fill,(0,0),6.)
  fill=(mix*soft+(1-mix)*fill).astype(np.uint8)
 fill=cv.resize(fill,(w,h),interpolation=cv.INTER_CUBIC)
 frame[mask>0]=fill[mask>0]
 return frame,mask
def components(item):
 out=[]
 for part in item.get('parts',[]):
  if len(part)<4:continue
  shape=part[0] if part[0]in ('box','ring','cyl','ellipsoid','capsule') else 'box'
  size=metric(part[2],.0004,1.6)
  out.append([shape,metric(part[1]),size,hexcolor(part[3]),part[4]if len(part)>=5 else [0,0,0],.002 if shape=='ring'else None])
 return out
def merge_review(g,review):
 from core.agent.registration import seq
 assert g['source_signature']==review['main_signature']
 a=review['review'];g['review_ids']=review['call_ids'];g['review_notes']=a.get('note','')
 mask=[]
 for poly in a['remove']:
  try:p=np.array(poly,float).reshape(-1,2)
  except (ValueError,TypeError):continue
  if len(p)>=3:mask.append(np.clip(p/1000,0,1))
 if mask:
  # The reviewer sees the unscaled individual reference. Retain consistent original outlines.
  g['masks']=mask
 context=a.get('support')
 if context and isinstance(context,dict)and 'u'in context and 'v'in context and (parts:=components(context)):
  hh=np.clip(float(context.get('centerHeight_mm')or 0)/1000,0,.35)
  if hh>=.35:hh=0.
  g['fixtures']=[dict(name=context.get('name','support'),at=[context['u']/1000,context['v']/1000,hh,0],parts=parts,ego=False,fixed_world=g['dynamic'])]
 elif g['fixtures'] and any(v in g['fixtures'][0]['name'].lower() for v in ('tabletop','dining table','work table')):g['fixtures']=[]
 sec=a.get('secondary')
 if sec and isinstance(sec,dict)and (parts:=components(sec)):
  k=seq(sec.get('track'),5,g['end'])
  if len(k)>1:
   k[:,1:4]/=1000;k[:,3]=np.clip(k[:,3],.004,.345)
   g['fixtures'].append(dict(name=sec.get('name','secondary'),keys=k,parts=parts,ego=True,secondary=True))
 from plans.secondary import route
 route(g)
 return g
def temporal_plate(g,clip,m,raw):
 """Only fill erased pixels, with aligned observations from the first inference set."""
 from core.agent.keyframe_distiller import read_frames
 from sim.selective_renderer import stabilize
 import warnings
 filled,mask=plate(g['eid'],g,raw.copy(),g['ref'])
 if g['dynamic']or mask.mean()<1 or g.get('sleeve_protection'):return filled,mask
 h,w=mask.shape;W=min(592,w);H=round(W*h/w)
 ids=[g['ref']]+[i for i in m['image_indices'] if i!=g['ref']]
 frames=[cv.cvtColor(cv.resize(x,(W,H),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)for x in read_frames(clip,ids)]
 mats=[cv.resize(mask,(W,H),interpolation=cv.INTER_NEAREST)]
 for img,i in zip(frames[1:],ids[1:]):
  skin=cv.inRange(cv.cvtColor(img,cv.COLOR_RGB2YCrCb),(20,137,76),(248,181,128))
  ct,lab,stats,_=cv.connectedComponentsWithStats(skin)
  ix=np.flatnonzero((stats[:,4]>.0009*W*H)&(stats[:,4]<.24*W*H))
  masks=np.uint8(np.isin(lab,ix[ix!=0]))
  for ks in [g['keys']]+[k['keys'] for k in g['fixtures'] if k.get('secondary')]:
   track=np.array(ks);uv=[np.interp(i,track[:,0],v)for v in track[:,1:3].T]
   cv.ellipse(masks,tuple(np.int32(np.multiply(uv,[W,H]))),(round(.048*W),round(.069*H)),0,0,360,1,-1)
  mats.append(masks)
 aligned,bad,Ts=stabilize(frames,mats,reject_drift=True)
 valid=(bad[1:]==0);use=(valid.sum(axis=0)>=3)&(mats[0]>0)
 if use.any():
  tmp=aligned[1:,use].astype(np.float32);tmp[~valid[:,use]]=np.nan
  med=np.nanmedian(tmp,axis=0);scatter=np.nanmedian(np.mean(abs(tmp-med[None]),axis=-1),axis=0)
  layer=cv.resize(filled,(W,H));layer[use]=med[:,::-1]
  alpha=np.zeros((H,W),np.float32);alpha[use]=np.clip((22.-scatter)/12.,0,1)
  alpha=cv.GaussianBlur(cv.resize(alpha,(w,h)),(9,9),2.8);alpha[mask==0]=0.
  top=cv.resize(layer,(w,h),interpolation=cv.INTER_CUBIC)
  filled=(top*alpha[:,:,None]+filled*(1.-alpha[:,:,None])).astype(np.uint8)
 from plans.appearance import pale_worktop,planar_restore
 if pale_worktop(g,raw):filled=planar_restore(raw,filled,mask)
 return filled,mask

def fixture_parts(eid,g,i,entry):
 if 'visible_from'in entry and i<entry['visible_from']:return []
 if 'visible_until'in entry and i>entry['visible_until']:return []
 return None
