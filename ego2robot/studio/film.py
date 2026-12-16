"""Ego2Robot · research trailer · 25 fps / BT.709. See README for assets and rebuild."""
from pathlib import Path
import os,sys,csv,json,time,math,functools,subprocess
from collections import defaultdict
from PIL import Image,ImageFont,ImageDraw,ImageColor
import numpy as np,cv2 as cv,imageio_ffmpeg as ff
D=Path(__file__).resolve().parent
V=D.parent;T=V/'results'
S=T/'native/episodes';C=V/'corpus/clips'

study=json.loads(Path(os.environ.get('EGO2ROBOT_STUDY',T/'study.json')).read_text())
def rows(n):return list(csv.DictReader((T/(n+'.csv')).open()))
W,H,F=1920,1080,25
ink='#071320';fg='#F4F5EF';mint='#70EFD1';apricot='#FFB682';muted='#AAC1CB';rule='#334A59';blue='#8CB9FF'
cv.setNumThreads(1)
cache=functools.lru_cache
cases='hoyer_pick-00510 v6_open_drawer gridai_04-00720 hoyer_tray-05640 hoyer_reorient-04860 humyn_36258d50-01440 gridai_05-01290 galafinger_00-00630 humyn_terminal-00150 hoyer_pick-00156'.split()
site='https://spencerjlsun.github.io/ego2robot-sim/'
repo='https://github.com/spencerjlsun/ego2robot-sim'
auth='Jianli Sun';inst='Institute of Automation, Chinese Academy of Science'
chapters=[(0,'The problem'),(19,'Ego2Robot'),(25,'Distilling motion'),(31,'Interpreting the interaction'),(37,'Selective reconstruction'),(43,'Retargeting'),(49,'Bounded repair'),(55,'Eight task families'),(87,'Controlled experiments'),(105,'API costs'),(119,'Perturbation tests'),(125,'Policy learning'),(135,'Project resources')]
def ease(u):
 u=max(0,min(1,u));return u*u*(3-2*u)
def f(t,a=0,d=.48):return ease((t-a)/d)
def out(t,a=0,d=.6):return 1-(1-max(0,min(1,(t-a)/d)))**4
@cache(None)
def font(sz,weight):
 fname,i={'m':('HelveticaNeue.ttc',10),'b':('HelveticaNeue.ttc',1),'l':('HelveticaNeue.ttc',7),'r':('HelveticaNeue.ttc',0),'a':('Menlo.ttc',0),'s':('Menlo.ttc',1)}[weight]
 return ImageFont.truetype('/System/Library/Fonts/'+fname,sz,index=i)
@cache(800)
def word(txt,sz,col,wt):
 ft=font(sz,wt);b=ft.getbbox(txt,anchor='lm');p=Image.new('RGBA',(b[2]-b[0]+4,b[3]-b[1]+4))
 ImageDraw.Draw(p).text((2-b[0],2-b[1]),txt,font=ft,anchor='lm',fill=col)
 return p,b
def text(p,x,y,txt,sz=34,col=fg,wt='m',a='l',alpha=1,mx=1920):
 if alpha<=.001:return
 q,b=word(str(txt),sz,col,wt)
 if q.width>mx:
  return text(p,x,y,txt,int(sz*mx/q.width),col,wt,a,alpha,mx)
 if a=='c':x-=q.width/2
 if a=='r':x-=q.width
 if alpha<.999:
  q=q.copy();q.putalpha(q.getchannel('A').point(lambda a:int(a*alpha)))
 p.paste(q,(round(x+b[0]-2),round(y+b[1]-2)),q)
def rise(p,t,x,y,msg,sz,c=fg,wt='b',delay=0,a='l',mx=1810):
 u=out(t,delay,.72)
 text(p,x,y+round(42*(1-u)),msg,sz,c,wt,a,u,mx)
def line(p,x,y,x2,y2,c=rule,w=2):ImageDraw.Draw(p).line((round(x),round(y),round(x2),round(y2)),c,w)
def dot(p,x,y,r,c):ImageDraw.Draw(p).ellipse((x-r,y-r,x+r,y+r),fill=c)
def mark(p,x,y,c=mint):
 d=ImageDraw.Draw(p)
 for i in range(3):
  a=x+14*i;u=y+7*abs(i-1)
  d.rounded_rectangle((a,u-16,a+9,u+10),4,fill=c)
def mast(p,s,l,r=''):
 mark(p,80,73)
 text(p,139,72,'Ego2Robot',32,fg,'b')
 line(p,340,60,340,86,muted,2);text(p,370,73,l.upper(),25,mint,'a')
 if r:text(p,1840,73,r,24,muted,'a','r')
def tint(p,h=0,val=.33):
 return Image.blend(p,Image.new('RGB',p.size,ink),val)
@cache(1)
def field():
 x,y=np.meshgrid(np.linspace(0,1,232),np.linspace(0,1,130))
 arr=np.array([7,15,28])+np.exp(-(np.square(x-.83)*7+np.square(y-.24)*3))[:,:,None]*np.array([3,21,29])
 out=Image.fromarray(np.uint8(arr)).resize((W,H),Image.Resampling.BICUBIC)
 return out
@cache(4)
def grad(w,h,side='left'):
 if side=='left':m=np.repeat(np.array([np.uint8(np.interp(np.linspace(0,1,w),[0,.28,.53,.83,1],[255,242,140,0,0]))]),h,0)
 elif side=='down':m=np.repeat(np.uint8(np.interp(np.linspace(0,1,h),[0,.26,.63,1],[8,0,90,255]))[:,None],w,1)
 else:m=np.repeat(np.uint8(np.interp(np.linspace(0,1,h),[0,.3,.75,1],[200,0,0,100]))[:,None],w,1)
 return Image.fromarray(m)
def shade(p,side='left'):p.paste(ink,(0,0,W,H),grad(W,H,side))
def fill(p,x,y,w,h,c=ink):ImageDraw.Draw(p).rectangle((round(x),round(y),round(x+w)-1,round(y+h)-1),fill=c)
def scan(p,x,y,w,h,u,c=mint):
 if 0<u<1:
  qx=round(x+u*(w-1));line(p,qx,y-6,qx,y+h+6,c,5)
  fill(p,qx-10,y-10,21,5,c);fill(p,qx-10,y+h+5,21,5,c)
def scale(a,w,h,x=.5,y=.5,z=1):
 hh,ww=a.shape[:2];s=min(ww/w,hh/h)/z;tw,th=round(w*s),round(h*s);xx=max(0,min(ww-tw,round(x*ww-tw/2)));yy=max(0,min(hh-th,round(y*hh-th/2)))
 return Image.fromarray(cv.resize(a[yy:yy+th,xx:xx+tw],(w,h),interpolation=cv.INTER_AREA if tw>w*1.25 else cv.INTER_LINEAR))
@cache(48)
def img(p):return cv.cvtColor(cv.imread(str(p)),cv.COLOR_BGR2RGB)
class Reader:
 def __init__(self):self.open={}
 def close(self):
  for v,j,N,a in self.open.values():v.release()
  self.open.clear()
 def frame(self,p,u):
  if p not in self.open:
   v=cv.VideoCapture(str(p));assert v.isOpened(),p;self.open[p]=v,-1,int(v.get(7)),None
  v,j,N,a=self.open[p]
  n=max(0,min(N-1,round(u*(N-1))))
  if n<j or n>j+9:v.set(1,n);j=n-1
  while j<n:assert v.grab(),(p,n,j);j+=1;a=None
  if a is None:
   ok,bgr=v.retrieve();assert ok,(p,n)
   a=cv.cvtColor(bgr,cv.COLOR_BGR2RGB)
  self.open[p]=v,j,N,a
  return a
src=Reader()
def clip(k,name,u):
 if name=='in':p=C/(cases[k]+'.mp4')
 elif k==-1:p=D/(name+'.mp4')
 else:p=S/cases[k]/(name+'.mp4')
 return src.frame(p,u)
def pair(k,u):
 return clip(k,'human',u),clip(k,'robot_reconstructed',u)
def reveal(p,a,b,u,x,y,w,h):
 p.paste(b,(x,y))
 if u>0:p.paste(a.crop((0,0,round(w*u),h)),(x,y))
 scan(p,x,y,w,h,u)
def grid(p,x,y,w,h,rows=4,cols=8):
 for i in range(rows+1):line(p,x,y+i*h/rows,x+w,y+i*h/rows,rule,1)
 for i in range(cols+1):line(p,x+i*w/cols,y,x+i*w/cols,y+h,rule,1)
def brand(p,x,y,sz,alpha=1):
 text(p,x,y,'Ego',sz,fg,'b','l',alpha)
 a=x+font(sz,'b').getlength('Ego')
 text(p,a,y,'2',sz,mint,'b','l',alpha)
 text(p,a+font(sz,'b').getlength('2'),y,'Robot',sz,fg,'b','l',alpha)
def label(p,x,y,a,c=mint):
 dot(p,x+6,y+1,6,c);text(p,x+29,y,a,26,c,'a')
def intro(z):
 t=z
 if t<5:
  k,a,b=(5,0,1.5)if t<1.5 else (2,1.5,3)if t<3 else (7,3,5)
  x=(t-a)/(b-a)
  p=scale(clip(k,'in',.35+x*.23),W,H,.51,.52,1.01+x*.11)
  shade(p,'down');shade(p,'up')
  label(p,80,80,'HUMAN VIDEO',fg);text(p,1840,80,{5:'DINING ROOM',2:'KITCHEN',7:'FACTORY'}[k],25,fg,'a','r')
  rise(p,t,77,804,'What should a robot',95,fg,'b',.25)
  rise(p,t,77,920,'learn from a video?',95,mint,'b',1.35)
  return p
 if t<19:
  i=int((t-5)//3.5);u=(t-5)/3.5-i;d=u*3.5
  k,start,stop,topic,a,b,note=[
   (5,.05,.64,'VIEWPOINT','The camera','moves.','The room shifts in the image as the operator turns.'),
   (8,.11,.66,'OCCLUSION','Fingers can','hide contact.','The instant a part seats can disappear behind a hand.'),
   (4,.14,.45,'EMBODIMENT','Grippers have','different limits.','A human wrist turn can exceed a robot’s joint range.'),
   (2,.25,.61,'SCENE GEOMETRY','What needs','physics?','The tool moves. The surrounding kitchen can stay in the image.')][i]
  p=scale(clip(k,'in',start+(stop-start)*u),W,H,.52,.51,1.035+.055*u)
  shade(p,'left');shade(p,'down')
  text(p,84,96,'0'+str(i+1)+'   /   '+topic,30,apricot,'a')
  for j in range(4):line(p,84+j*107,147,177+j*107,147,mint if j<=i else rule,5)
  rise(p,d,79,435,a,99,fg,'b',0,mx=835)
  rise(p,d,79,548,b,99,mint,'b',.07,mx=846)
  rise(p,d,84,937,note,42,fg,'m',.21)
  return p
 d=t-19
 p=field().copy();p.paste(scale(clip(3,'wide',.15+.58*d/6),1326,H,.54,.59,1.015),(594,0))
 shade(p);shade(p,'down')
 label(p,84,135,'EGOCENTRIC AND INTERNET VIDEO')
 brand(p,73,474,163,out(d))
 rise(p,d,84,655,'Preserve the task.',66,fg,'m',.5)
 rise(p,d,84,736,'Adapt the motion.',66,mint,'m',1.2)
 rise(p,d,84,955,'135 real clips      /      8 task families      /      8 robot configurations',32,fg,'m',1.75)
 return p
def stepbar(p,t):
 mast(p,t,'Ego2Robot-Agent','METHOD     /     FIG. 02')
 for i,l in enumerate(['Distill','Interpret','Reconstruct','Retarget','Verify']):
  u=(t-25)/6-i
  x=80+i*355;col=mint if 0<=u<1 else fg if u>0 else muted
  line(p,x,934,x+332,934,rule,3)
  if u>=0:line(p,x,934,x+332*min(u,1),934,mint,4)
  text(p,x,983,'0'+str(i+1),24,col,'a');text(p,x+53,981,l,33,col,'m')
def method(t):
 p=field().copy()
 i=int((t-25)//6);d=t-25-i*6;u=d/6
 stepbar(p,t)
 title=['Twelve views capture the action.','Which objects interact?','Simulate contact. Keep the room.','One scene, different arms.','A physics check can trigger a repair.'][i]
 rise(p,d,77,205,title,77,fg,'b')
 if i==0:
  for j,k in enumerate([7,65,81,265,292]):
   x=80+j*355;v=out(d,.18+j*.46,.9);y=round(327+55*(1-v))
   if v>0:
    q=scale(clip(9,'in',k/323),338,342,.5,.53,1.06+.018*u)
    if v<1:q=tint(q,val=1-v)
    p.paste(q,(x,y));text(p,x,724,'FRAME  '+str(k).zfill(3),28,mint,'a','l',v)
  rise(p,d,80,843,'Flow reveals object motion after camera drift is removed.',41,fg,'r',.4)
  rise(p,d,1840,843,'12 frames / clip',42,mint,'b',1.3,'r')
 elif i==1:
  a=scale(clip(9,'in',.05+.835*u),874,492)
  p.paste(a,(80,300));scan(p,80,300,874,492,f(d,0,1.9))
  label(p,1022,337,'gpt-6.3-astra')
  for j,(k,x) in enumerate([('Active bodies','Sponge and bin'),('Camera estimate','Intrinsics and support plane'),('Events','Approach, grasp, move, release')]):
   y=429+j*139
   rise(p,d,1025,y,k,29,muted,'m',.26+.61*j)
   rise(p,d,1025,y+58,x,45,fg,'m',.36+.61*j,mx=820)
  text(p,80,848,'A second reading checks six other frames and recovers secondary objects.',36,muted,'r')
 elif i==2:
  q=scale(clip(9,'wide',u),864,486,.46,.5,1.25);p.paste(q,(80,299))
  a=scale(clip(9,'robot_reconstructed',u),864,486)
  b=scale(img(S/cases[9]/'plate.png'),864,486)
  reveal(p,a,b,f(d,2.2,1.42),976,299,864,486)
  label(p,80,837,'ACTIVE 3D BODIES   /   MuJoCo')
  label(p,976,837,('STABILIZED PHOTO' if d<2.24 else 'COMPOSITE')+'   /   SOURCE CAMERA',fg)
 elif i==3:
  for j,k in enumerate(['panda','iiwa','ur5e']):
   x=80+j*594;y=302
   path=V/'results/exp2_native_stills'/('humyn_27c96099-01170__'+k+'__wide.png')
   q=scale(img(path),572,422,.49,.55,1.04+.055*u)
   p.paste(q,(x,y))
   scan(p,x,y,572,422,f(d,.35+j,.51))
   text(p,x,773,['Panda','KUKA iiwa14','UR5e + 2F-85'][j],38,fg,'m')
  rise(p,d,80,857,'Hold the tool path fixed. Change the arm.',39,fg,'m',.12)
  rise(p,d,1839,857,'20 scenes   /   4 arms   /   80 motion checks',34,mint,'m',.4,'r')
 else:
  rise(p,d,80,318,'A local search tests up to two revisions against the same physical goal.',40,muted,'r',.1)
  for j,(pct,a,n,c) in enumerate([(round(study[k]*100/study['n'],2),label,str(study[k])+' / '+str(study['n']),color) for k,label,color in [('strict_pre','Before repair',apricot),('strict_post','After repair',mint)]]):
   y=468+154*j;v=out(d,.3+1.1*j,1.2);x=455;ww=900
   text(p,80,y,a,44,fg,'m')
   for b in range(135):
    xx=x+6.75*b;hh=64 if b<round(pct*1.35*v) else 34
    line(p,xx,y-hh/2,xx,y+hh/2,c if hh==64 else rule,4)
   rise(p,d,1420,y,str(pct)+'%',64,c,'b',.22+j*1.1)
   text(p,1836,y+2,n,26,muted,'a','r')
  rise(p,d,80,817,'Strict acceptance',40,fg,'m',1.3)
  rise(p,d,455,814,'+%.2f percentage points'%((study['strict_post']-study['strict_pre'])*100/study['n']),54,mint,'b',1.5)
 return p
def frame(t):
 return intro(t)if t<25 else method(t)if t<55 else gallery(t)if t<87 else test(t)if t<105 else results(t)if t<135 else end(t)
def movie(a,b):
 start=time.time()
 args=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-vcodec','libx264','-threads','2','-crf','20','-preset','veryfast','-g','50','-movflags','+faststart',str(D/f'video_{a}.mp4')]
 with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
  for k in range(a*F,b*F):
   t=k/F
   if len(src.open)>15:src.close()
   p=frame(t)
   if t<.28:p=tint(p,val=1-f(t,0,.28))
   if t>149:p=tint(p,val=f(t,149,.92))
   if k%125==0:print(t,'/',round(time.time()-start,1),flush=True)
   proc.stdin.write(p.tobytes())
  proc.stdin.close()
  assert not proc.wait()
 src.close()
 print('Done',b-a,round(time.time()-start,1),flush=True)
highlights=[
 ('Pack and unpack a bin','Franka Panda','The agent schedules two objects around the release of one gripper.'),
 ('Pull along the rail','KUKA iiwa14','The drawer joint constrains the path.'),
 ('Stir a pan','UR5e + 2F-85','The registered utensil follows the cooking action against the original kitchen.'),
 ('Share the load','Dual Panda','Both arms support one rigid tray.'),
 ('Reorient a cup','Panda + Allegro','The Allegro hand follows the orientation of the container.'),
 ('Reach from a mobile base','Ridgeback + Panda','The platform moves into reach of a glass beside the serving tray.'),
 ('Adjust a sheet','Ridgeback + Dual Panda','Two arms follow separate contact paths as the base moves.'),
 ('Finish a mold bore','Panda','The tool follows short strokes along the inner lip.')]
def gallery(t):
 i=int((t-55)//4);d=t-55-i*4;u=d/4
 p=field().copy()
 mast(p,t,'Selected reconstructions',f'0{i+1}   /   08')
 name,robot,desc=highlights[i]
 rise(p,d,79,199,name,71,fg,'b',mx=1070)
 rise(p,d,1840,202,robot,53,mint,'m',.08,'r',640)
 x0,x1=80,676
 t0,t1=[(.10,.87),(.01,.96),(.18,.77),(.04,.71),(.05,.79),(.17,.57),(.06,.91),(.08,.41)][i]
 clock=t0+u*(t1-t0)
 human,ego=pair(i,clock)
 wide=clip(i,'wide',clock)
 active=i in (4,5,6)
 hero,small=(wide,ego)if active else (ego,wide)
 kw='MuJoCo' if active else 'EGO COMPOSITE'
 ks='EGO COMPOSITE' if active else 'MuJoCo'
 x,y,z=[(.50,.56,1.04),(.70,.51,1.17),(.51,.54,1.04),(.51,.51,1.015),(.51,.58,1.19),(.51,.53,1.02),(.53,.5,1.06),(.55,.39,1.05)][i]
 p.paste(scale(hero,1164,656,x,y,z+.017*u),(x1,284))
 p.paste(scale(human,577,321,.60 if i==1 else .50,.52,1.04),(x0,284))
 p.paste(scale(small,577,321,.53,.54,1.01 if active or i==1 else 1.21),(x0,619))
 for l,r,msg in [(x0,284,'HUMAN INPUT'),(x0,619,ks),(x1,284,kw)]:
  l+=13;r+=13
  w=round(font(21,'s').getlength(msg))+36
  fill(p,l,r,w,41);text(p,l+17,r+20,msg,21,fg if msg=='HUMAN INPUT' else mint,'s')
 line(p,80,941,1840,941,rule,3);line(p,80,941,80+1760*u,941,mint,4)
 rise(p,d,80,1004,desc,37,fg,'r',.16)
 return p

def comparebar(p,d,y,title,a,b,n):
 text(p,80,y,title,38,fg,'m')
 for j,x in enumerate([a,b]):
  v=out(d,j*.6,1.3)
  col=[apricot,mint][j]
  yy=y+72+j*72
  text(p,80,yy,['Before','After'][j],30,muted)
  line(p,233,yy,700,yy,rule,30)
  line(p,233,yy,233+467*x*v/n,yy,col,30)
  text(p,915,yy,f'{x} / {n}',36,col,'s','r',v)
def test(t):
 i=int((t-87)//6);d=t-87-i*6;u=d/6
 p=field().copy()
 if i==0:
  mast(p,t,'Timing experiment','CONTROLLED TRAJECTORIES    /    20 Hz')
  rise(p,d,77,200,'Timing changes what the arm can execute.',74)
  a=study['native_scale'];n=a['n']
  comparebar(p,d,368,'Within speed limits',a['before_speed_ok'],a['speed_ok'],n)
  comparebar(p,d-.5,660,'All motion checks',a['initial_pass'],a['passed'],n)
  p.paste(scale(clip(5,'wide',u),857,550),(980,331))
  rise(p,d,80,965,'We stretch fast intervals in the 135 controlled programs and keep command order fixed.',38,fg,'r',.2)
 elif i==1:
  mast(p,t,'Transfer','60 CHANGES OF ARM    /    20 CONTROLS')
  rise(p,d,77,200,'How much motion transfers unchanged?',72)
  for j,k in enumerate(['panda','iiwa','ur5e','dexterous_allegro']):
   x=80+j*445
   q=scale(img(T/'exp2_native_stills'/('galafinger_04-00450__'+k+'__wide.png')),426,368,.5,.55,1.02+.035*u)
   p.paste(q,(x,307))
   text(p,x,729,['Panda','iiwa14','UR5e','Panda + Allegro'][j],36,fg)
  a=study['exp2_native']['transfers']
  rise(p,d,80,857,f"{a['perfect_ik']} / {a['n']}   full IK coverage",52,apricot,'b',.35)
  rise(p,d,960,857,f"{a['passed']} / {a['n']}   all motion checks",52,mint,'b',.72)
  text(p,80,976,'The scene, tool-center positions and 20 Hz clock stay fixed across arms.',37,muted,'r')
 else:
  mast(p,t,'Mechanisms','CONTROLLED FIXTURES    /    FIG. 05')
  rise(p,d,77,195,'A rail constrains the path. A bore constrains alignment.',61)
  a=rows('exp3_correction')
  for j,(key,column,unit,factor,title) in enumerate([('drawer','opening_m','mm',1000,'Drawer travel'),('insertion','engaged_depth_mm','mm',1,'Pin engagement'),('board_wipe','surface_coverage_fraction','%',100,'Board coverage')]):
   x=80+599*j
   text(p,x,347,title,42,mint,'b')
   values=[float(r[column] or 0)*factor for r in a if r['mechanism']==key]
   for l,v in enumerate(values):
    b=out(d,.23+l*.58,.98);y=458+158*l;c=[apricot,muted,mint][l]
    text(p,x,y,['Direct','Filtered','Corrected'][l],34,fg)
    text(p,x+516,y,f'{v:.1f} {unit}',36,c,'s','r',b)
    line(p,x,y+55,x+516,y+55,rule,24)
    if v>0:line(p,x,y+55,x+516*v/max(values)*b,y+55,c,24)
  rise(p,d,81,963,'Seven mechanisms   /   Three strategies per mechanism   /   21 physics trials',37,fg,'r',.4)
 return p

def results(t):
 p=field().copy()
 if t<114:
  mast(p,t,'API costs','INFERENCE     /     FIG. 06')
  d=t-105
  rise(p,d,77,201,'What does one conversion cost?',76)
  label(p,80,355,'FULL CORPUS   /   135 CLIPS')
  rise(p,d,72,503,'$%.2f'%(study['usd']/study['n']),163,mint,'b',.18)
  rise(p,d,80,650,'per episode on average',44,fg,'r',.32)
  text(p,80,761,'Max registration + visual review',34,muted,'r')
  text(p,80,817,'%.2f%% strict acceptance'%(study['strict_post']*100/study['n']),34,muted,'r')
  line(p,725,319,725,877)
  label(p,820,355,'MATCHED COMPARISON   /   30 CLIPS')
  text(p,820,442,'Inference strategy',32,muted)
  text(p,1525,442,'USD / ep.',32,muted,'m','r')
  text(p,1836,442,'Strict pass',32,muted,'m','r')
  for j,(k,r) in enumerate([(0,'Medium, single pass'),(1,'High, single pass'),(5,'Max + local repair'),(3,'Medium, then Max')]):
   y=536+j*91
   v=out(d,.6+j*.42,.65)
   a=rows('exp4_agent_ablation')[k]
   col=fg if j in (1,2) else apricot if j==0 else mint
   line(p,820,y-48,1840,y-48)
   text(p,820,y,r,37,col,'m','l',v)
   text(p,1525,y,'$%.3f'%float(a['mean_usd_per_episode']),40,col,'a','r',v)
   text(p,1836,y,'%.1f%%'%(100*float(a['strict_pass_rate'])),40,col,'a','r',v)
  rise(p,d,80,966,'The matched routes compare planning costs. The full conversion also includes visual review.',39,fg,'m',2.2)
 elif t<119:
  d=t-114;u=d/5
  mast(p,t,'Image agreement','SIX ADDITIONAL VIEWS   /   PER CLIP')
  rise(p,d,80,200,'Where does the object go?',80)
  h=study['holdout']
  for j,(lab,k,col)in enumerate([('Keep the first position','baseline_median_pct',apricot),('Follow the object','median_pct',mint)]):
   x=80+j*905
   rise(p,d,x,390,lab,41,fg,'m',.2+.3*j)
   rise(p,d,x,556,f"{h[k]:.2f}%",125,col,'b',.5+.3*j)
   line(p,x,700,x+760,700,rule,26)
   line(p,x,700,x+760*h[k]/max(h['median_pct'],h['baseline_median_pct'])*out(d,.5+.3*j),700,col,26)
  rise(p,d,80,839,'Median position difference as a fraction of the frame diagonal',44,fg,'m',1.15)
  rise(p,d,80,935,f"{h['comparable']} comparable views   /   Independent readings by the same model",37,muted,'r',1.6)
 elif t<125:
  d=t-119
  mast(p,t,'Robustness','OPEN LOOP    /    720 TRIALS')
  rise(p,d,78,202,'What survives a change in the scene?',74)
  for j,r in enumerate(rows('exp5_robustness')):
   x=82+900*(j//4);y=360+147*(j%4);v=out(d,j*.16,.72);b=float(r['pass_rate_pct'])
   c=mint if b>80 else apricot
   text(p,x,y,['Panda','iiwa14','UR5e','Dual Panda','Panda + Allegro','Mobile Panda','Mobile dual','Pin insertion'][j],36,fg)
   text(p,x+823,y,f'{b:.1f}%',40,c,'s','r',v)
   line(p,x,y+53,x+823,y+53,rule,24)
   line(p,x,y+53,x+823*b/100*v,y+53,c,24)
  rise(p,d,80,961,'Offsets up to 10 mm per axis   /   Varying inertia and friction   /   90 trials per configuration',36,fg,'r',.23)
 elif t<135:
  d=t-125;u=d/10
  mast(p,t,'Closed-loop behavior cloning','MuJoCo     /     FIG. 07')
  rise(p,d,76,191,'How many demonstrations help?',74)
  text(p,80,295,'60 policies across five tasks   /   3,000 held-out simulation rollouts using privileged state',37,muted,'r')
  label(p,80,415,'FIVE TASKS   /   MEAN COMPLETION')
  line(p,1300,399,1300,877)
  by=lambda key:[float(r['mean_success_rate'])*100 for r in rows('exp5_policy') if r['embodiment']==key]
  for j,(a,b) in enumerate(zip(['Direct mapping','One corrected demo','10 variants','25 variants'],np.mean([by(k)for k in ('panda','iiwa','precision_panda','dexterous_allegro','mobile_bimanual')],axis=0))):
   x=522;y=521+102*j
   v=out(d,.18+.62*j,1.07);w=520;c=apricot if j==0 else fg if j==1 else mint
   text(p,80,y,a,38,fg,'m')
   line(p,x,y,x+w,y,rule,27)
   if b:line(p,x,y,x+w*v*b/100,y,c,27)
   text(p,1233,y,f'{b:.1f}%',46,c,'b','r',v)
  label(p,1360,417,'TASK DETAIL  /  25×')
  for j,(a,b)in enumerate([('Cup reorientation','%.1f%%'%by('dexterous_allegro')[-1]),('Mobile tray','%.1f%%'%by('mobile_bimanual')[-1])]):
   rise(p,d,1360,513+188*j,a,35,fg,'m',2+j*.35)
   rise(p,d,1360,600+188*j,b,70,apricot,'b',2.1+j*.35)
  text(p,80,977,'Each result averages three seeds and 50 unseen configurations per seed.',36,muted,'r')
 return p
@cache(2)
def qr(url):
 a=cv.QRCodeEncoder_create().encode(url)
 a=cv.resize(cv.copyMakeBorder(a,4,4,4,4,cv.BORDER_CONSTANT,value=255),None,fx=7,fy=7,interpolation=cv.INTER_NEAREST)
 assert cv.QRCodeDetector().detectAndDecode(a)[0]==url
 return Image.fromarray(a).convert('RGB')
def end(t):
 d=t-135
 p=field().copy()
 if d<6:
  for j,k in enumerate([0,1,3,7,2,4,6,8]):
   x=18+476*(j%4);y=18 if j<4 else 744
   v=out(d,j*.12,.72)
   a=clip(k,'wide' if j in (1,5,6,7) else 'robot_reconstructed',.24+.44*d/6)
   q=scale(a,456,318,.5,.54,1 if j not in (1,5,6,7)else 1.10)
   p.paste(q,(x,y+round((1-v)*(-345 if j<4 else 345))))
  old=json.loads((T/'legacy_mobile.json').read_text())
  depth=float(rows('legacy_controls_terminal')[-1]['min_insertion_depth_mm'])
  rise(p,d,960,466,'Replaying the earlier benchmarks',69,fg,'b',.18,'c')
  rise(p,d,960,590,f"{old['navigation']['path_m']:.2f} m route     /     Three glasses carried     /     {depth:.2f} mm insertion",48,mint,'m',.71,'c')
 else:
  dd=t-141
  mark(p,84,85);text(p,149,85,'ROBOTICS    /    RESEARCH FILM',27,mint,'a')
  brand(p,76,267,155,out(dd))
  rise(p,dd,82,434,'Object-Centric Replay of',55,fg,'m',.06)
  rise(p,dd,82,511,'Human Video Across',55,fg,'m',.1)
  rise(p,dd,82,588,'Robot Embodiments',55,fg,'m',.14)
  line(p,83,715,1153,715,rule)
  rise(p,dd,82,823,auth,58,mint,'b',.21)
  rise(p,dd,83,914,inst,39,fg,'r',.23,mx=1090)
  for j,(url,name) in enumerate([(site,'PROJECT PAGE'),(repo,'GITHUB')]):
   y=77+j*474
   p.paste(qr(url),(1445,y))
   text(p,1589,y+335,name,29,mint,'s','c')
   text(p,1589,y+385,url.split('//')[1].rstrip('/'),25,fg,'m','c',mx=590)
 return p
def master():
 zones=[0,55,105,135,150]
 (D/'parts.txt').write_text(''.join(f"file 'video_{a}.mp4'\n"for a in zones[:-1]))
 meta=';FFMETADATA1\ntitle=Ego2Robot\nartist=Jianli Sun\ncomment=Original score — Glass / Contact.\n'
 for j,(a,title) in enumerate(chapters):
  b=(chapters+[(150,'')])[j+1][0]
  meta+=f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={a*1000}\nEND={b*1000}\ntitle={title}\n'
 (D/'chapters.meta').write_text(meta)
 subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','concat','-safe','0','-i',str(D/'parts.txt'),'-i',str(D/'Glass_Contact.wav'),'-i',str(D/'chapters.meta'),'-map','0:v','-map','1:a','-map_metadata','2','-map_chapters','2','-c:v','copy','-c:a','aac','-b:a','224k','-movflags','+faststart',str(D/'Ego2Robot.mp4')],check=True)
if __name__=='__main__':
 if len(sys.argv)==3:movie(int(sys.argv[1]),int(sys.argv[2]));sys.exit()
 if len(sys.argv)==2:master();sys.exit()
 for a,b in [(0,55),(55,105),(105,135),(135,150)]:movie(a,b)
 master()
