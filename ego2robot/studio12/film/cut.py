"""Editorial cut. Every demonstration is decoded at its recorded robot time."""
import sys,math,wave,subprocess,functools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import *
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg as ff
WIDTH,HEIGHT=1440,810
ink='#112C2C';night='#0D2426';paper='#F6F6EF';mint='#9CE4C7';muted='#B3C7C2';rust='#EB7147';sea='#136B60'
F=Path('/System/Library/Fonts/Supplemental')
@functools.lru_cache(None)
def font(size,style='normal'):
 path=F/({'bold':'Arial Bold','mono':'Andale Mono','serif':'Georgia','normal':'Arial'}[style]+'.ttf')
 try:return ImageFont.truetype(str(path),size)
 except OSError:return ImageFont.truetype({'bold':'DejaVuSans-Bold','mono':'DejaVuSansMono','serif':'DejaVuSerif','normal':'DejaVuSans'}[style]+'.ttf',size)
def txt(im,pos,v,size,co=paper,style='normal',a='lt'):
 d=ImageDraw.Draw(im);d.text(pos,v,font=font(size,style),fill=co,anchor=a)
def crop(im,w,h,fit=False):
 sc=(min if fit else max)(w/im.shape[1],h/im.shape[0]);sx,sy=round(sc*im.shape[1]),round(sc*im.shape[0])
 q=cv.resize(im,(sx,sy),interpolation=cv.INTER_AREA if sc<1 else cv.INTER_CUBIC)
 if fit:
  b=np.zeros((h,w,3),np.uint8);b[:]=[30,53,52];b[(h-sy)//2:(h-sy)//2+sy,(w-sx)//2:(w-sx)//2+sx]=q;return b
 return q[(sy-h)//2:(sy-h)//2+h,(sx-w)//2:(sx-w)//2+w]
def framepath(k,tag):
 if tag=='iiwa':return D/'media'/k/'iiwa.mp4'
 return D/'media'/k/(tag+'.mp4')
def soundtrack(sec):
 sr=44100;N=round(sec*sr);rng=np.random.default_rng(2112);music=np.zeros((N,2),np.float64)
 def note(at,pitch,dur,amp,pan,kind):
  i=int(at*sr);j=min(N,i+round(dur*sr))
  if j<=i:return
  t=np.arange(j-i)/sr;h=2*np.pi*440*2**((pitch-69)/12);env=np.exp(-t/dur*4)*np.minimum(1,t*220)*np.minimum(1,(dur-t)*35)
  if kind=='keys':wave1=env*(np.sin(h*t+.17*np.sin(h*2*t))+.19*np.sin(h*2.003*t)+.08*np.sin(3*h*t))
  elif kind=='pad':wave1=np.sin(np.pi*t/dur)**2*(np.sin(h*t)+.43*np.sin(.998*h*t)+.17*np.sin(1.002*h*2*t))
  elif kind=='click':wave1=rng.standard_normal(t.size)*env*.3
  elif kind=='beat':wave1=np.sin(2*np.pi*(51*t+1.8*(1-np.exp(-30*t))))*env
  else:wave1=(np.sin(h*t)+.11*np.sin(h*t*2))*env
  music[i:j]+=wave1[:,None]*np.array([1-pan,1+pan])*amp
 chords=[[50,57,61,64,66],[45,52,56,59,64],[47,54,57,61,66],[43,50,57,59,62]]
 spb=.5
 for j in range(math.ceil(sec/4)):
  ch=chords[j%4];t=j*4
  for i,p in enumerate(ch):note(t,p,4.8,.033,(i-2)*.2,'pad')
  for z in [0,3,4,7]:
   note(t+z*spb,ch[0]-12,1.9,.15 if z in [0,4] else .064,0,'bass')
  for z,p in enumerate([1,3,2,4,3,1,2,4]):
   if z%3==1 and j%2==1:continue
   note(t+z*spb+.007*(z%2),ch[p]+(12 if z in (1,5,7) else 0),1.55,.097 if z%2==0 else .062,(-1)**z*.28,'keys')
  if t>=4 and t<sec-5:
   for off in [0,1,2,3]:note(t+off,45,.36,.17,0,'beat')
   for off in [.25,.75,1.25,1.75,2.25,2.75,3.25,3.75]:note(t+off,40,.095,.048,.34,'click')
 m=round(sr*.8);music[:m]*=np.linspace(0,1,m)[:,None];music[-3*m:]*=np.linspace(1,0,3*m)[:,None]
 with wave.open(str(L/'theme.wav'),'wb')as f:
  f.setparams((2,2,sr,0,'NONE','NONE'));f.writeframes(np.int16(np.tanh(music*1.48)*28900).tobytes())
def render():
 b=read(S/'manifest.json');x=read(B/'scale/visual.json');g=read(B/'control/grip_summary.json')['overall'];q=read(B/'transfer/bottles.json')['cases'];r=read(S/'audit/tray_wrist_feedback.json')
 shots=[
 ('intro',6,'hoyer_reorient-03060',64,'ego','wide','Ego2Robot','Object-centric robot replay from human video'),
 ('pair',10,'hoyer_pick-03810',32,'human','ego','Two objects, two releases','Pack the tube first. Turn the sponge onto its edge.'),
 ('pair',7,'drawer',13,'human','ego','A drawer follows one axis','Constrain the pull to the rail. Release the handle before reaching for the block.'),
 ('pair',7,'drawer',110,'ego','wide','One trajectory, two cameras','Keep the photographed room in one view and inspect the arm geometry in the other.'),
 ('pair',8,'hoyer_tray-03300',20,'human','ego','Carry the tray as one load',f"Independent wrist paths lost pad pressure in {r['independent']['missing_pad_force']} of 14 transfers. Shared rotation kept contact in all 14."),
 ('pair',7,'tallcap',364,'human','ego','Brace, regrasp, lift','One arm stabilizes the bottle while the other turns the cap.'),
 ('pair',7,'polish',255,'human','wide','Follow the inner wall','Six adjacent video segments form a single replay with two loaded passes.'),
 ('pair',7,'batter_out',70,'ego','wide','From cooking video to tool motion','YouCook2  /  A fixed whisk redistributes particles inside a bowl.'),
 ('pair',8,'hoyer_reorient-03060',21,'wide','iiwa','Where the robot stands matters',f"Moving the iiwa mount back 200 mm raised strict bottle passes from {q[1]['task_and_motion']}/16 to {q[-1]['task_and_motion']}/16."),
 ('result',8,'hoyer_pick-02340',93,'ego','wide','Measure what moved',''),
 ('end',6,'hoyer_tray-03690',45,'ego','wide','Ego2Robot','')]
 hz=30;total=sum(a[1]*hz for a in shots);cards=[];written=0
 stream=ff.write_frames(str(L/'picture.mp4'),(WIDTH,HEIGHT),fps=hz,pix_fmt_in='rgb24',codec='libx264',quality=None,output_params=['-crf','17','-preset','veryfast','-threads','3','-movflags','+faststart'],macro_block_size=1);stream.send(None)
 labels={'human':'Human video','ego':'Source view','wide':'Workcell view','iiwa':'KUKA iiwa   /   +200 mm'}
 for chapter,(kind,sec,k,start,one,two,title,sub)in enumerate(shots):
  count=sec*hz;cards.append(dict(title=title,frame=written,episode=k,at=written/hz))
  rec=read(S/k/'task_analysis.json');left,right=[capture(framepath(k,t))for t in (one,two)]
  rate=rec['hz'];assert left.isOpened()and right.isOpened()and start+round(sec*rate)<=rec['frames'],k
  for cap in (left,right):cap.set(1,start)
  base=Image.new('RGB',(WIDTH,HEIGHT),night);d=ImageDraw.Draw(base)
  txt(base,(58,42),'Ego2Robot',27,paper,'bold');txt(base,(1382,46),f'{chapter+1:02d}  /  {len(shots):02d}',20,mint,'mono','rt');d.line((58,92,1382,92),'#3b5555',1)
  if kind=='pair':
   txt(base,(59,127),title,52,paper,'serif')
   for j,name in enumerate((one,two)):
    l=58+668*j
    txt(base,(l,220),('01   'if not j else'02   ')+(('Panda' if j==0 else 'KUKA iiwa   /   +200 mm')if two=='iiwa' else ('Tool view'if k=='batter_out' and j==0 else labels[name])).upper(),18,mint if j else muted,'mono')
   txt(base,(58,674),sub,26,paper);txt(base,(58,749),('CONTACT DYNAMICS     960 Hz     /     '+str(rate)+' Hz REPLAY'),16,muted,'mono')
  elif kind=='intro':
   base=Image.new('RGB',(WIDTH,HEIGHT),paper)
   txt(base,(66,64),'JIANLI SUN    /    ROBOTICS',19,sea,'mono')
   txt(base,(62,186),'Ego2Robot',84,ink,'bold')
   txt(base,(66,313),'Object-centric robot',42,ink,'serif');txt(base,(66,370),'replay from human video',42,ink,'serif')
   txt(base,(66,670),'Institute of Automation,',23,ink);txt(base,(66,706),'Chinese Academy of Science',23,ink)
  elif kind=='result':
   txt(base,(58,134),title,51,paper,'serif')
   for v,line,y in [(f"{x['total']['fixed_pct']:.2f}%  →  {x['total']['median_pct']:.2f}%",'Image error, fixed versus replay',257),(f"{g['median_drift_mm']:.2f} mm",'Median grasp drift in simulation',388),(f"{b['frames']:,}",'Robot frames across 59 trajectories',519)]:
    txt(base,(58,y),v,44,mint,'bold');txt(base,(60,y+58),line,22,paper)
   txt(base,(58,721),'Image error is median sponge-center distance as a share of image diagonal, over 2,725 visible pairs.',20,muted)
  else:
   base=Image.new('RGB',(WIDTH,HEIGHT),paper)
   txt(base,(66,81),'Ego2Robot',80,ink,'bold')
   txt(base,(68,220),'59 trajectories',45,sea,'serif');txt(base,(68,281),'Two views per replay',45,sea,'serif')
   txt(base,(68,426),'Jianli Sun',29,ink,'bold')
   txt(base,(68,480),'Institute of Automation, Chinese Academy of Science',21,ink)
   txt(base,(68,715),'spencerjlsun.github.io/ego2robot-sim',23,sea,'mono')
  bg=np.asarray(base);f0=None
  for i in range(count):
   ind=start+i*rate//hz
   if ind!=f0:
    ok,a=left.read();ok2,c=right.read();assert ok and ok2
    out=bg.copy()
    if kind=='pair':
     for j,im in enumerate((a,c)):
      fit=im.shape[0]/im.shape[1]>.8;im=crop(im,656,369,fit)
      out[262:631,58+j*668:714+j*668]=im[:,:,::-1]
     phase=next(r[2]for r in rec['segments']if r[0]<=ind<=r[1]).replace('_',' ').upper()
     cv.putText(out,phase,(1380-cv.getTextSize(phase,0,.65,1)[0][0],765),0,.65,(161,226,199),1,cv.LINE_AA)
    elif kind=='intro':
     out[:,627:]=crop(a,813,810)[:,:,::-1];out[514:518,68:545]=(204,215,204)
    elif kind=='result':
     out[223:659,598:1382]=crop(a,784,436)[:,:,::-1]
    else:out[128:645,668:]=crop(c,772,517)[:,:,::-1]
    f0=ind
   frame=out.copy()
   if kind=='intro':frame[514:518,68:68+int(i/count*477)]=(221,92,55)
   else:frame[-5:,:round(WIDTH*(written+1)/total)]=(225,110,68)
   fade=min(1.,(i+1)/(15 if chapter==0 else 4),(count-i)/(25 if chapter==len(shots)-1 else 4))
   if fade<1:frame=cv.convertScaleAbs(frame,alpha=fade)
   if i==count//2:cv.imwrite(str(L/('film%02d.jpg'%chapter)),frame[:,:,::-1],[1,95])
   stream.send(frame);written+=1
  for cap in (left,right):cap.release()
  print(chapter,k,written,flush=True)
 stream.close();soundtrack(total/hz)
 subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-i',str(L/'picture.mp4'),'-i',str(L/'theme.wav'),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-metadata','artist=Jianli Sun','-metadata','title=Ego2Robot','-metadata','comment=Institute of Automation, Chinese Academy of Science','-movflags','+faststart',str(D/'film.mp4')],check=True)
 dump(D/'film_chapters.json',cards);cap=capture(D/'film.mp4');n=0
 while cap.grab():n+=1
 cap.release();assert n==written==total;print('checked',total,total/hz)
if __name__=='__main__':render()
