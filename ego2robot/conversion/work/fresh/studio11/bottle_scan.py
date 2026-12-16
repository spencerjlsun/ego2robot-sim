from pathlib import Path
import cv2 as cv,numpy as np
R=Path(__file__).resolve().parents[1]
P=R/'lab11/bottle'
files=sorted((R/'corpus/clips').glob('hoyer_reorient*'))
def scan():
 for a,src in enumerate(files):
  cap=cv.VideoCapture(str(src));n=int(cap.get(7)); print(src.stem,n,cap.get(5),cap.get(3),cap.get(4),flush=True);out=[]
  for i in range(n):
   if not cap.grab():break
   if i%10 not in [0]:continue
   ok,im=cap.retrieve();assert ok
   cv.imwrite(str(P/f'{a:02d}_{i:03d}.jpg'),im,[1,94])
   out.append(cv.resize(im,(208,117),interpolation=cv.INTER_AREA))
  while len(out)%6:out.append(out[-1])
  cv.imwrite(str(P/f's{a}.jpg'),np.vstack([np.hstack(out[j:j+6])for j in range(0,len(out),6)]),[1,95]); cap.release()
if __name__=='__main__':scan()
start=[60,0,80,0,80,0,190,100,40,80,10,60,20,80,10,130]
end=[136,65,144,65,144,68,253,165,102,150,75,136,90,145,85,193]
def review():
 for a in range(0,16,4):
  out=[]
  for i in range(a,a+4):
   im=cv.imread(str(P/f'{i:02d}_{start[i]:03d}.jpg'))
   for j in range(100,960,50):
    for k in range(50,540,50):
     cv.circle(im,(j,k),1,(0,0,240),-1)
     if j%100==k%100==0:cv.putText(im,str(j//100)+str(k//100),(j,k),0,.36,(0,50,210),1,16)
   out.append(im[:500,150:760])
  cv.imwrite(str(P/f'm{a}.jpg'),np.vstack([np.hstack(out[:2]),np.hstack(out[2:])]),[1,95])
