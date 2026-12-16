"""Sequence concurrent transfers into released intervals of a single native hand."""
import numpy as np
def route(g):
 sec=next((v for v in g['fixtures']if v.get('secondary')),None)
 if not sec or g['dynamic'] or g['robot']=='dual_panda' or g['source_mode'] not in ('carry','slide'):return
 old=np.asarray(sec['keys']);p=np.asarray(g['keys'])
 excursion=np.linalg.norm(np.ptp(old[:,1:3],axis=0)*[1.,.58])*g['span']
 if excursion<.046:return
 # Split transfers at contact breaks. Keep the primary position constant during a handoff.
 holds=[]
 for a,b in zip(p,p[1:]):
  if max(a[5],b[5])<.48 and b[0]-a[0]>=14 and np.linalg.norm((b[1:3]-a[1:3])*[1,.55])<.038:holds.append([a[0],b[0]])
 if g['source_mode']=='slide' and len(p):
  q=p[p[:,5]>.5]
  if len(q) and g['end']-q[-1,0]>=18:holds=[[q[-1,0]+2.,g['end']]]
 sec['observed_keys']=old.tolist()
 if not holds:
  sec['keys']=old[:1];sec['automation']='retain initial state during primary action';return
 # Associate each stable placement with the nearest following free wrist interval.
 now=old[0,1:].copy();now[2]=min(now[2],.052)
 obj=[[0,*now]];path=[];windows=[]
 for lo,hi in holds:
  if hi<old[0,0] or (hi<.12*g['end'] and old[0,0]>.4*hi):continue
  j=int(np.argmin(abs(old[:,0]-(lo+hi)/2)))
  dest=old[j,1:].copy()
  if hi>g['end']*.78:dest=old[-1,1:].copy()
  if np.linalg.norm((dest[:2]-now[:2])*[1,.56])*g['span']<.041:continue
  dest[2]=min(.060,dest[2]);apex=(dest+now)/2;apex[2]=max(now[2],dest[2])+.08
  for fraction,point,cl,wt in [(0,now,0,0),(.17,now,0,1),(.28,now,1,1),(.49,apex,1,1),(.70,dest,1,1),(.82,dest,0,1),(1,dest,0,0)]:
   frame=lo+(hi-lo)*fraction
   obj.append([frame,*point]);path.append([frame,cl,wt])
  now=dest;windows.append([lo,hi])
 sec['keys']=obj
 if path:g.update(secondary_contact=path,secondary_windows=windows,secondary_gap_m=float(np.clip(min(sec['parts'][0][2][:2]),.013,.065)))
 sec['automation']='one arm sequential transfer' if path else 'retain initial state during primary action'
