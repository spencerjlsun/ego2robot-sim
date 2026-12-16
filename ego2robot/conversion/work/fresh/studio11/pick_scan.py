from pathlib import Path
import cv2 as cv,numpy as np,json,sys
cv.setNumThreads(1)
R=Path(__file__).resolve().parents[1]
LAB=R/'lab11/pick'
CLIPS=sorted((R/'corpus/clips').glob('hoyer_pick-*.mp4'))
def frames(k,idx):
 p=next(p for p in CLIPS if p.stem.endswith(str(k).zfill(5)))
 v=cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]);j=-1;d={}
 for i in sorted(set(idx)):
  if i-j>100:v.set(1,i);j=i-1
  while j<i:v.grab();j+=1
  ok,b=v.retrieve();assert ok;d[i]=b
 v.release()
 return [d[i]for i in idx]
def strip(k,idx,w=126,h=85):
 imgs=frames(k,idx);out=[]
 for i,b in zip(idx,imgs):
  a=cv.resize(b[:,145:815],(w,h),interpolation=cv.INTER_AREA)
  cv.putText(a,str(i),(3,12),0,.39,(0,245,253),1,cv.LINE_AA);out.append(a)
 bar=np.zeros((h,65,3),np.uint8);cv.putText(bar,str(k).zfill(5),(1,h//2),0,.55,(245,245,245),1,cv.LINE_AA)
 return np.hstack([bar]+out)
if __name__=='__main__':
 rows=[]
 for j,p in enumerate(CLIPS):
  k=p.stem[-5:]
  n=int(cv.VideoCapture(str(p)).get(7))
  rows.append(strip(k,np.linspace(0,n-1,15,dtype=int).tolist()))
  if len(rows)==5 or j==len(CLIPS)-1:cv.imwrite(str(LAB/f'overview{j//5}.jpg'),np.vstack(rows));rows=[]
windows={156:(15,101),510:(41,122),900:(0,94),1260:(142,234),1620:(0,95),1980:(25,102),2340:(142,235),2700:(117,193),3450:(47,121),3810:(55,127),4140:(99,166),4500:(25,98),4860:(132,196),5250:(157,243),5640:(163,237),6000:(109,176),6360:(1,73),6720:(38,102)}
def primary():
 for j,(k,(a,b))in enumerate(windows.items()):
  imgs=frames(k,[a,b]);cv.imwrite(str(LAB/f'{k}.png'),imgs[0]);cv.imwrite(str(LAB/f'{k}b.png'),imgs[-1])
def crops():
 for j in range(3):
  tiles=[];pairs=[];steps=[]
  for k in list(windows)[j*6:j*6+6]:
   a,b=windows[k];raw=cv.imread(str(LAB/f'{k}.png'));end=cv.imread(str(LAB/f'{k}b.png'))
   for y in range(100,530,50):
    for x in range(200,750,50):
     cv.circle(raw,(x,y),1,(70,120,229),-1)
     if x%100==0 and y%100==0:cv.putText(raw,f'{x//100}{y//100}',(x+2,y-2),0,.34,(39,62,145),1,cv.LINE_AA)
   cv.putText(raw,str(k),(221,90),0,.69,(254,43,254),2,cv.LINE_AA)
   tiles.append(raw[60:470,200:765]);pairs.append(end[60:470,200:765]);steps.append(strip(k,np.linspace(a,b,11,dtype=int).tolist(),145,99))
  for tag,pics in [('in',tiles),('out',pairs)]:
   cv.imwrite(str(LAB/f'{tag}{j}.jpg'),np.vstack([np.hstack(pics[:3]),np.hstack(pics[3:])]),[1,94])
  cv.imwrite(str(LAB/f'steps{j}.jpg'),np.vstack(steps),[1,93])
