from env8 import *
from agent.fit import solve,times
from agent.draw import Renderer
import time
def frame(cap,index):
 cap.set(1,int(index));ok,im=cap.read()
 if not ok:raise IOError(index)
 return im
def clean(md,g,raw,i):
 if hasattr(md,'plate'):
  p=md.plate(g['eid'],g,raw.copy(),i)
  if p is not None:return p
 h,w=raw.shape[:2];mask=np.zeros((h,w),np.uint8)
 for poly in g.get('masks',[]):cv.fillPoly(mask,[np.int32(np.array(poly)*[w,h])],255)
 return cv.inpaint(raw,mask,5,cv.INPAINT_NS),mask
def preview(eid,idx=None):
 start=time.time();g,meta,mod,clip=load(eid);X=times(g,meta)
 s,f,q,e,trials,j=solve(g,meta,X)
 print(eid,'angle',trials[j]['incline'],'mm',e[:,0].max()*1000,'deg',np.rad2deg(e[:,1].max()),'largest arm jump',np.max(np.abs(np.diff(q[:,s.indices(sum(s.arms,[]))],axis=0))),flush=True)
 W=600;H=round(W*f.ar)
 rnd=Renderer(s,f,mod,W,H)
 shots=[]
 v=cv.VideoCapture(str(clip))
 a=frame(v,g['ref'])
 for i in (np.linspace(0,len(q)-1,5,dtype=int) if idx is None else [np.argmin(abs(X-i))for i in idx]):
  n=int(round(X[i]));raw=frame(v,n)
  plate,_=clean(mod,g,raw if g.get('dynamic') else a,n if g.get('dynamic') else g['ref'])
  d=s.data(q[i]);ego,mask=rnd.paint(d,i,plate);wide,_=rnd.paint(d,i)
  row=np.hstack([cv.resize(im,(W,H))for im in [raw,ego,wide]])
  cv.putText(row,str(n),(8,25),0,.7,(0,255,255),2)
  shots.append(row)
 v.release();(P/'qa').mkdir(exist_ok=True);out=P/'qa'/(eid+'-compare.jpg');cv.imwrite(str(out),np.vstack(shots));print(out.name,round(time.time()-start,2))
if __name__=='__main__':
 for k in sys.argv[1:]:
  fields=k.split(':');preview(fields[0],list(map(int,fields[1:])) or None)
