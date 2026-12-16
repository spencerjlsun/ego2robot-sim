"""Decode and verify every original recording. Rank coherent shots by scene stability."""
from proposals import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
D=L/'survey';D.mkdir(exist_ok=True)
def grid(k):
 m=meta[k];p=R/m['local_path'] if (R/m['local_path']).exists() else R/'corpus'/m['local_path']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
 f=cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]);n=int(m['frames'])
 idx=0;delta=[];prev=None;out=[];isweb=k.startswith('v6_')
 intervals=30 if isweb else 9
 times=np.rint(np.linspace(0,n-1,intervals)).astype(int).tolist()
 while True:
  ok,a=f.read()
  if not ok:break
  if idx in times:
   im=cv.resize(a,(214,120)if isweb else (148,96),interpolation=cv.INTER_AREA)
   cv.putText(im,str(idx),(1,18),0,.5,(0,0,0),3,16);cv.putText(im,str(idx),(1,18),0,.5,(255,255,255),1,16)
   out.append(im)
  g=cv.resize(a,(80,48),interpolation=cv.INTER_AREA)
  if prev is not None:delta.append(float(cv.absdiff(prev,g).mean()))
  prev=g;idx+=1
 f.release()
 assert idx==n,(k,n,idx)
 if isweb:out=np.vstack([np.hstack(out[j:j+5]) for j in range(0,30,5)])
 else:out=np.hstack(out)
 cv.imwrite(str(D/(k+'.jpg')),out)
 return dict(id=k,frames=idx,hash_ok=True,top_changes=[(int(j+1),round(delta[j],2))for j in np.argsort(delta)[::-1][:6]],median_change=float(np.median(delta)),fps=float(m['fps']))
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=4)as pool:
  records=list(pool.map(grid,sorted(meta, key=lambda i:(not i.startswith('v6'),i))))
 (E/'survey.json').write_text(json.dumps(records,indent=1))
 keys=sorted(k for k in meta if not k.startswith('v6'))
 for a in range(0,len(keys),10):
  rows=[]
  for k in keys[a:a+10]:
   im=cv.imread(str(D/(k+'.jpg')));im=cv.copyMakeBorder(im,0,0,215,0,cv.BORDER_CONSTANT);cv.putText(im,k,(4,47),0,.54,(255,255,255),1,16)
   rows.append(im)
  cv.imwrite(str(D/f'page{a}.jpg'),cv.resize(np.vstack(rows),(1160,720),interpolation=cv.INTER_AREA))
 print(len(records),sum(r['frames']for r in records))
