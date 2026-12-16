"""Retain winding number. Drive short strokes with stationary open returns."""
import numpy as np
def plan(g,raw):
 a=raw['observation']
 if a['kind']!='threaded_cap' or g['robot']!='iiwa':return g
 source=np.asarray(a['track'],float);angle=source[:,4]
 changed=np.where(np.abs(np.diff(angle))>2)[0]
 if len(changed)==0 or np.ptp(angle)<92:return g
 t0=source[changed[0],0];t1=source[changed[-1]+1,0]
 before=source[0,4];after=angle[changed[-1]+1];delta=after-before
 if abs(delta)<45:return g
 n=int(np.ceil(abs(delta)/104));stroke=delta/n
 if t1-t0<6*n:return g
 keys=np.asarray(g['keys']).copy();pose=[];grasp=[]
 for f,u,v,z,_,cl in keys:
  if f<t0 or f>t1:
   pose.append([f,u,v,z,before if f<t0 else after,cl]);grasp.append([f,-stroke*.5 if f<t0 else stroke*.5])
 for i in range(n):
  for part,turn,close,jaw in [(0,0,1,-.5),(.67,1,1,.5),(.76,1,0,.5),(.92,1,0,-.5)]:
   if i==n-1 and part>.67:break
   f=t0+(i+part)*(t1-t0)/n
   u,v,z=[np.interp(f,keys[:,0],a)for a in keys[:,1:4].T]
   pose.append([f,u,v,z,before+stroke*(i+turn),close])
   grasp.append([f,stroke*jaw])
 g.update(keys=sorted(pose),object_keys=[p[:5]for p in sorted(pose)],grip_yaw_keys=sorted(grasp),drive_strokes=n,source_rotation_deg=delta,approach_m=.012)
 for s in g['fixtures']:
  if not s.get('secondary') or not any(term in s.get('name','').lower() for term in ['bottle','flask','vessel','jar']):continue
  s['registered_container']=True
  g['fixtures']=[s]
  height=max(p[1][2]+p[2][2]/2 for p in s['parts'])-min(p[1][2]-p[2][2]/2 for p in s['parts'])
  shift=min(p[1][2]-p[2][2]/2 for p in s['parts'])
  for p in s['parts']:p[1][2]-=shift
  s['seat_height']=height+.012;s['until']=t1
  break
 return g
