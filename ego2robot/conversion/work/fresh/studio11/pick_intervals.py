"""Enumerate visible change windows on every Hoyer pick recording."""
from pick_scan import *
def evidence(im):
 z=cv.resize(im[50:486,177:785],(304,218),interpolation=cv.INTER_AREA)
 h,s,v=cv.split(cv.cvtColor(z,cv.COLOR_BGR2HSV))
 skin=(h<18)&(s>41)&(s<187)&(v>49)
 def blob(mask):
  a,b,c,d=cv.connectedComponentsWithStats(mask.astype(np.uint8))
  j=np.argmax(c[1:,4])+1 if a>1 else 0
  return d[j],int(c[j,4])*4 if j else 0
 y,ny=blob((h>=19)&(h<=43)&(s>74)&(v>91))
 t,nt=blob((h>=75)&(h<=112)&(s>93)&(v>78))
 dist=float(np.linalg.norm(y-t)*2)
 area=int(skin.sum())*4
 visible=ny>950 and 95<nt<3000 and area<2300
 state='near'if visible and dist<125 else 'apart'if visible and dist>132 else None
 return dict(state=state,sponge_pixels=ny,tube_pixels=nt,hand_color_pixels=area,distance_px=round(dist,2))
def ranges(data):
 runs=[];j=0
 for i in range(1,len(data)+1):
  if i==len(data)or data[i]['state']!=data[j]['state']:
   if data[j]['state'] and i-j>=4:
    if runs and runs[-1][0]==data[j]['state'] and j-runs[-1][2]<5:runs[-1][2]=i-1
    else:runs.append([data[j]['state'],j,i-1])
   j=i
 return runs
if __name__=='__main__':
 records={}
 for p in CLIPS:
  f=cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
  data=[]
  while True:
   ok,b=f.read()
   if not ok:break
   data.append(evidence(b))
  f.release();runs=ranges(data)
  transitions=[]
  for a,b in zip(runs,runs[1:]):
   if a[0]==b[0]or b[1]-a[2]<15:continue
   transitions.append(dict(start=(a[1]+a[2])//2,end=(b[1]+b[2])//2,kind='load'if a[0]=='apart'else 'unload'))
  records[p.stem]=dict(frames=len(data),stable_brackets=runs,visual_candidates=transitions)
  print(p.stem,len(data),runs,flush=True)
  (LAB/'source_intervals.json').write_text(json.dumps(records,indent=2)+'\n')
