from pathlib import Path
import json,cv2 as cv,numpy as np
ROOT=Path(__file__).resolve().parents[1]
DST=ROOT/'lab11/tray'
INPUT=ROOT/'corpus/clips'
ALL=sorted(INPUT.glob('hoyer_tray-*.mp4'))
cv.setNumThreads(1)
def videos(path):
 cap=cv.VideoCapture(str(path));i=0
 while True:
  ok,img=cap.read()
  if not ok:break
  yield i,img
  i+=1
 cap.release()
def scan():
 DST.mkdir(parents=True,exist_ok=True)
 data={};rows=[]
 for p in ALL:
  k=p.stem[-5:];cells=[];stats=[]
  for i,b in videos(p):
   small=cv.resize(b,(320,180))
   if i%25==0:
    cell=cv.resize(b,(112,63));cv.putText(cell,str(i),(3,11),0,.36,(0,145,255),1,16);cells.append(cell)
   h=cv.cvtColor(small,cv.COLOR_BGR2HSV)
   y=cv.inRange(h,(19,108,54),(40,255,255));y[:,:92]=0;y[:,220:]=0
   s=cv.inRange(h,(0,54,70),(17,224,245))
   a=cv.inRange(h,(84,96,60),(106,255,175));a[:,:95]=0;a[:,230:]=0
   objects=[]
   for m in [a,y]:
    _,_,box,z=cv.connectedComponentsWithStats(cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    if len(box)>1:
     j=1+np.argmax(box[1:,4]);objects.extend([float(z[j,0]*3),float(z[j,1]*3),int(box[j,4]),*map(int,box[j,:4]*3)])
    else:objects.extend([0]*7)
   stats.append([int((s>0).sum()),*objects])
  while len(cells)<16:cells.append(np.zeros_like(cell))
  row=np.hstack(cells[:16]);cv.putText(row,k,(4,57),0,.38,(0,255,255),1,16)
  data[k]=stats;rows.append(row)
  print(k,len(stats),flush=True)
 cv.imwrite(str(DST/'scan.jpg'),np.vstack(rows),[1,95]);(DST/'scan.json').write_text(json.dumps(data))
if __name__=='__main__':scan()
# Source windows: occupied basket, desk, return.
CASES={
'00150':(210,294,379),'00540':(149,231,312),'00960':(216,294,376),
'01350':(139,216,293),'01740':(67,151,233),'02130':(136,212,283),
'02910':(80,151,217),'03300':(104,176,239),'03690':(264,337,341),
'04080':(14,85,153),'04470':(290,356,358),'04860':(23,90,151),
'05250':(140,208,268),'05640':(9,74,144)}
def read(k,i):
 p=INPUT/('hoyer_tray-'+k+'.mp4')
 c=cv.VideoCapture(str(p));c.set(1,i);ok,b=c.read();c.release();assert ok
 return b
def snaps():
 rows=[]
 for k,t in CASES.items():
  z=[]
  for i in t:
   b=read(k,i);cv.imwrite(str(DST/(k+'_'+str(i)+'.png')),b)
   a=cv.resize(b,(416,234));cv.putText(a,k+'  '+str(i),(10,18),0,.55,(0,150,255),1,16);z.append(a)
  rows.append(np.hstack(z))
 for i,a in enumerate([rows[:7],rows[7:]]):
  cv.imwrite(str(DST/f'anchors{i}.jpg'),np.vstack(a),[1,95])
