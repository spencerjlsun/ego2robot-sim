"""Camera examples, method diagram, and quantitative plots for the paper.

Run from the repository root with python paper/source/figures.py.
Override --docs or --tables to render from an alternate release directory.
"""
from pathlib import Path
import argparse, csv, json
import cv2 as cv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle,Polygon,FancyBboxPatch
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--docs',type=Path,default=ROOT.parents[1]/'docs')
parser.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
parser.add_argument('--web',type=Path,help='Export additional PNGs')
args=parser.parse_args()
D,T,F=args.docs,args.tables,ROOT/'figures'
F.mkdir(exist_ok=True)
if args.web:args.web.mkdir(exist_ok=True,parents=True)
cv.setNumThreads(1)
ink='#102835'; soft='#3D5461'; stroke='#c0cfd4'; mist='#edf3f4'
green='#00786d'; mint='#c4e4dd'; orange='#c75023'; warm='#fae7d9'
blue='#3469a5'; pale='#e7f0fa'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.labelsize':7.8,
 'text.color':ink,'axes.labelcolor':soft,'xtick.color':soft,'ytick.color':soft,
 'axes.edgecolor':stroke,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titleweight':'bold','axes.titlesize':8.6,'axes.titlepad':7,'xtick.labelsize':7.2,
 'ytick.labelsize':7.2,'legend.fontsize':7.3,'legend.frameon':False,'pdf.fonttype':42,
 'lines.solid_capstyle':'round','figure.dpi':110,'savefig.dpi':335})
def read(k):return json.loads((T/k).read_text())
def table(k):return list(csv.DictReader((T/k).open()))
def save(f,k):
 f.savefig(F/(k+'.pdf'),metadata={'CreationDate':None, 'ModDate':None})
 if args.web:
  f.savefig(args.web/(k+'.png'),dpi=330)
 plt.close(f)
def sample(k,view,i):
 cap=cv.VideoCapture(str(D/'media'/k/(view+'.mp4')),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
 cap.set(cv.CAP_PROP_POS_FRAMES,int(i));ok,im=cap.read();cap.release()
 if not ok:raise OSError((k,view,i))
 return cv.cvtColor(im,cv.COLOR_BGR2RGB)
def hand_frame(fname,i):
 cap=cv.VideoCapture(str(D/'hand'/fname),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
 cap.set(cv.CAP_PROP_POS_FRAMES,int(i));ok,im=cap.read();cap.release()
 if not ok:raise OSError((fname,i))
 return cv.cvtColor(im,cv.COLOR_BGR2RGB)
def plate(k,view,i):
 # Use a consistent 16:9 crop without stretching square 704x704 reference clips.
 im=sample(k,view,i)
 if k=='erase':
  # Center both crops on the board and the tool.
  h,w=im.shape[:2]
  x,y,side=(.056,.381,.754)if view=='human'else(.104,.315,.714)
  im=im[round(y*h):round((y+side*9/16)*h),round(x*w):round((x+side)*w)]
 return im
def canvas(h):
 # Coordinates below are in print points, from the upper left corner.
 f=plt.figure(figsize=(510/72,h/72))
 ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,510),ylim=(h,0));ax.axis('off')
 def label(x,y,t,c=ink,size=8,bold=False,ha='left',**kw):
  ax.text(x,y,t,fontsize=size,weight='bold' if bold else 'regular',color=c,ha=ha,va='center',**kw)
 def box(x,y,w,height,color,lw=0,ec=None,r=0):
  if r>0:
   ax.add_patch(FancyBboxPatch((x,y),w,height,boxstyle=f'round,pad=0,rounding_size={r}',fc=color,ec=ec or color,lw=lw,zorder=1))
  else:
   ax.add_patch(Rectangle((x,y),w,height,fc=color,ec=ec or color,lw=lw,zorder=1))
 def arrow(x,y,end,v,c=soft,lw=1):
  ax.add_artist(FancyArrowPatch((x,y),(end,v),arrowstyle='-|>',mutation_scale=7.5,linewidth=lw,color=c,shrinkA=.6,shrinkB=.6,zorder=8))
 def photo(x,y,w,img,border=True):
  ax.imshow(img,extent=(x,x+w,y+w*9/16,y),aspect='auto',zorder=2)
  if border:
   ax.add_patch(Rectangle((x,y),w,w*9/16,fill=False,ec=stroke,lw=.48,zorder=5))
 def axes(x,y,w,height):
  b=f.add_axes((x/510,(h-y-height)/h,w/510,height/h))
  b.tick_params(length=0,pad=2.4);b.grid(axis='x',lw=.5,color=stroke,alpha=.75);b.set_axisbelow(True)
  return b
 def pill(x,y,text,fc,tc='white',size=5.8,ha='left'):
  ax.text(x,y,text,fontsize=size,weight='bold',color=tc,ha=ha,va='center',zorder=10,
          bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.28',fc=fc,ec='none',alpha=.90))
 return f,ax,label,box,arrow,photo,axes

def hero():
 f,ax,t,b,arrow,photo,axes=canvas(214)
 pill=lambda x,y,text,fc,tc='white',size=5.8,ha='left':ax.text(x,y,text,fontsize=size,weight='bold',color=tc,ha=ha,va='center',zorder=10,bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.28',fc=fc,ec='none',alpha=.90))
 with np.load(D/'data/hoyer_tray-03300.npz') as z:
  uv=z['eef_uv_px'].copy()
 # Column headers
 for x,s in [(0,'(a)  Monocular human video'),(130,'(b)  Selective code world'),(290,'(c)  Verified multi-embodiment outputs')]:
  t(x,6.5,s,ink,7.6,True)
 # (a) Human inputs + challenge badge
 photo(0,16,114,sample('hoyer_tray-03300','human',138))
 pill(3,73,'Bimanual · wearable RGB',ink,size=5.45)
 photo(0,85,114,sample('dice-15494','human',105))
 pill(3,142,'Cluttered ego · small object',ink,size=5.45)
 b(0,154,114,17,warm,lw=.55,ec='#e4b59c',r=3)
 t(57,162.5,'1:1 hand copy & full-3D fail',orange,6.2,True,'center')
 arrow(116,86,128,86,green,1.35)
 # (b) Core selective code-world architecture
 b(130,16,144,155,'#f5f8f9',lw=.65,ec=stroke,r=4.5)
 b(136,21,132,28,pale,lw=.55,ec='#a6c4e5',r=3)
 t(141,30,'VLM Object Program',ink,7.1,True)
 pill(264,30,'Astra Max',blue,size=5.4,ha='right')
 t(141,41.5,'State transition · contacts · goals',soft,5.95)
 # Split into Active 3D Core + Real Photo Plate
 ax.plot([202,202],[49,53],c=soft,lw=.9,zorder=6)
 ax.plot([167.5,236.5],[53,53],c=soft,lw=.9,zorder=6)
 arrow(167.5,53,167.5,57.5,soft,.9)
 arrow(236.5,53,236.5,57.5,soft,.9)
 b(136,58,63,61,'white',lw=.7,ec=green,r=3)
 photo(139,61,57,sample('hoyer_tray-03300','wide',138))
 t(167.5,101.5,'Active 3D Core',green,6.3,True,'center')
 t(167.5,111,'MuJoCo 960 Hz',soft,5.7,False,'center')
 b(205,58,63,61,'white',lw=.7,ec=blue,r=3)
 photo(208,61,57,sample('hoyer_tray-03300','human',0))
 t(236.5,101.5,'Real Photo Plate',blue,6.3,True,'center')
 t(236.5,111,'64.8% real pixels',soft,5.7,False,'center')
 ax.text(202,77,'+',fontsize=7.2,weight='bold',color=ink,ha='center',va='center',zorder=10,
         bbox=dict(boxstyle='circle,pad=0.16',fc='white',ec=stroke,lw=.6))
 ax.plot([167.5,236.5],[121.5,121.5],c=green,lw=.9,zorder=6)
 ax.plot([167.5,167.5],[119,121.5],c=green,lw=.9,zorder=6)
 ax.plot([236.5,236.5],[119,121.5],c=green,lw=.9,zorder=6)
 arrow(202,121.5,202,125.5,green,.95)
 b(136,126,132,39,'#dff1ec',lw=.65,ec='#76baa9',r=3)
 t(141,134.5,'Non-1:1 Contact Adaptation',green,7.0,True)
 t(141,145.5,'Object-frame: T_i(t) = T_o(t) G_i',ink,6.0)
 t(141,156.5,'960 Hz load, clearance & goal gates',green,5.85,True)
 arrow(276,86,288,86,green,1.35)
 # (c) 2x2 gallery of verified multi-embodiment outputs
 w_c=107
 photo(290,16,w_c,sample('hoyer_tray-03300','ego',138))
 for j,col in enumerate([orange,blue]):
  w=uv[64:139,j]
  u=290+w[:,0]*w_c/960;v=16+w[:,1]*w_c/960
  ax.plot(u,v,c='white',lw=1.9,zorder=7);ax.plot(u,v,c=col,lw=1.15,zorder=8)
  ax.scatter([u[-1]],[v[-1]],c=col,s=15,ec='white',lw=.65,zorder=9)
 t(290+w_c/2,81.5,'Dual Panda · Coupled 14/14',ink,6.45,True,'center')
 photo(403,16,w_c,hand_frame('panda_dice-15494.mp4',105))
 t(403+w_c/2,81.5,'16-DoF Allegro · 10/10 grasp',ink,6.45,True,'center')
 photo(290,90,w_c,plate('erase','ego',159))
 t(290+w_c/2,155.5,'Single Panda · 3.57 N load',ink,6.45,True,'center')
 photo(403,90,w_c,hand_frame('iiwa_suz_011.mp4',123))
 t(403+w_c/2,155.5,'KUKA iiwa14 + Allegro',ink,6.45,True,'center')
 t(400,167,'30 Hz RGB  ·  joints & TCP  ·  forces  ·  source index s(k)',soft,5.85,False,'center')
 # Bottom 4-badge contribution strip
 badges=[
  (green,'4.98% Visual Error','Halved vs. 11.11% fixed baseline'),
  (blue,'64.77% Real Pixels','Static photo context preserved'),
  (green,'13 → 45/128  ·  10/10','Allegro motion & free-object grasp'),
  (orange,'+40.69 pp  ·  $13.97','Recentering gain · total API spend'),
 ]
 for idx,(col,head,sub) in enumerate(badges):
  bx=idx*129
  b(bx,179,123,32,'#f7fafa',lw=.55,ec=stroke,r=3.5)
  b(bx,179,3.2,32,col,r=1)
  t(bx+8,189,head,col,7.4,True)
  t(bx+8,202,sub,soft,6.05)
 save(f,'hero')

def method():
 f,ax,t,b,arrow,photo,axes=canvas(218)
 pill=lambda x,y,text,fc,tc='white',size=5.8,ha='left':ax.text(x,y,text,fontsize=size,weight='bold',color=tc,ha=ha,va='center',zorder=10,bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.28',fc=fc,ec='none',alpha=.90))
 k='hoyer_tray-03300';i=138
 with np.load(D/'data'/(k+'.npz'))as z:
  uv=z['eef_uv_px'].copy();tm=z['timestamp_s'];normals=z['pad_normals_N']
 # Stage headers
 for num,x,w,label in [(1,0,96,'Video corpus (140)'),(2,106,112,'VLM object program'),(3,228,156,'Selective 3D & adaptation'),(4,394,116,'Verified outputs')]:
  b(x,0,12.5,12.5,green,r=2.8);t(x+6.25,6.5,str(num),'white',7.3,True,'center')
  t(x+16,6.5,label,ink,7.75,True)
  b(x,15,w,.85,stroke)
 # Stage 1: Video corpus with accurate "Reference Ego" provenance
 for j,(title,sub,ep,vi,ix) in enumerate([
   ('Public Ego','135 RGB clips','hoyer_pick-03810','human',125),
   ('Reference Ego','3 tabletop clips','erase','human',159),
   ('Internet','2 YouCook2',None,None,None)]):
  y=22+j*41
  b(0,y,96,35,'white',lw=.5,ec=stroke,r=3)
  if ep:
   photo(3.5,y+7.5,35,plate(ep,vi,ix))
  else:
   b(3.5,y+7.5,35,19.7,pale,lw=.45,ec=stroke,r=2)
   ax.add_patch(Polygon([[17,y+11.5],[17,y+21],[26,y+16.2]],closed=True,color=blue,zorder=3))
   b(7.5,y+23.5,27,.8,blue);b(7.5,y+23.5,11,.8,orange)
  t(41,y+12.5,title,ink,6.05,True)
  t(41,y+23.5,sub,soft,5.65)
  ax.plot([96,100.5],[y+17.5,y+17.5],c=stroke,lw=.85,zorder=2)
 ax.plot([100.5,100.5],[39.5,121.5],c=stroke,lw=.85,zorder=2)
 arrow(100.5,56,105,56,soft,.95)
 b(0,152,96,45,mist,lw=.55,ec=stroke,r=3.5)
 t(48,162,'Screen 140 clips',soft,6.4,True,'center')
 t(48,174,'→ 64 trajectories',green,6.9,True,'center')
 t(48,186,'Rigid-contact filter',soft,6.1,False,'center')
 # Stage 2: VLM Object Program + visual grounding
 photo(106,22,112,sample(k,'human',i))
 # Visual grasp anchor markers & subtle tray ROI box framed around tray
 ax.add_patch(Rectangle((137,51.5),46,23.5,fill=False,ec='#33d6b8',ls='--',lw=1.0,zorder=6))
 ax.scatter([139,180.5],[63.5,64.5],c=orange,s=18,ec='white',lw=.65,zorder=8)
 pill(109,30,'Phase: carry tray',ink,size=5.4)
 # Phase timeline bar
 b(106,88.5,36,8.5,mist,ec=stroke,lw=.4,r=1.5);t(124,92.8,'t0: approach',soft,5.2,False,'center')
 b(144,88.5,36,8.5,'#dff1ec',ec='#76baa9',lw=.4,r=1.5);t(162,92.8,'t1: carry load',green,5.2,True,'center')
 b(182,88.5,36,8.5,mist,ec=stroke,lw=.4,r=1.5);t(200,92.8,'t2: place',soft,5.2,False,'center')
 # Code-world YAML/spec card
 b(106,102,112,44,'#f2f6fb',lw=.55,ec='#b8cee8',r=3.5)
 pill(110,110,'Astra Max',blue,size=5.2)
 t(146.5,110,'Object program',ink,6.35,True)
 for ln,txt in enumerate(['task: loaded_tray','bodies: [tray, sponge, tube]','frame: T_o(t), grasp: G_L, G_R']):
  ax.text(110,120.5+ln*8.6,txt,fontsize=5.4,family='DejaVu Sans Mono',color=ink,va='center',zorder=4)
 # Vector ray-plane grounding graphic
 b(106,152,112,45,'white',lw=.55,ec=stroke,r=3.5)
 t(110.5,160.5,'Ray-plane calibration (Eq. 1)',ink,6.1,True)
 ax.add_patch(Polygon([[137,189],[205,189],[211,175],[147,175]],closed=True,fc='#e3f3ef',ec='#76baa9',lw=.65,zorder=3))
 ax.add_patch(Polygon([[113,174],[122,170],[122,178]],closed=True,fc=blue,ec=ink,lw=.45,zorder=4))
 ax.plot([122,172],[174,183],c=orange,lw=1.1,ls='--',zorder=6)
 ax.scatter([172],[183],c=orange,s=16,ec='white',lw=.5,zorder=7)
 t(117,184,'c',soft,5.9,True)
 t(148,171,'d',orange,5.9,True)
 t(178,182,'p',orange,6.1,True)
 t(198,183,'z=h',green,5.6,True)
 arrow(219,56,227,56,soft,.95)
 # Stage 3: Selective 3D + real background + embodiment adaptation + closed-loop gate
 photo(228,22,74,sample(k,'wide',i))
 pill(230.5,30,'Active 3D Core',green,size=5.3)
 t(265,70,'MuJoCo 960 Hz',green,6.1,True,'center')
 photo(310,22,74,sample(k,'human',0))
 pill(312.5,30,'Photo Plate',blue,size=5.3)
 t(347,70,'64.8% real pixels',blue,6.1,True,'center')
 ax.text(306,42.8,'+',fontsize=7.6,weight='bold',color=ink,ha='center',va='center',zorder=10,
         bbox=dict(boxstyle='circle,pad=0.16',fc='white',ec=stroke,lw=.6))
 # Two visual embodiment-adaptation cards
 # Card A: Top-down coupled bimanual tray graphic
 b(228,79,74,78,'#f3faf8',lw=.55,ec='#9cd2c6',r=3.5)
 t(265,87.5,'Dual-arm coupled tray',ink,6.1,True,'center')
 b(247,96,36,24,'white',lw=.8,ec=green,r=3)
 b(253,102,11,12,'#f0d46b',lw=.45,ec='#b3942a',r=1.5)
 b(268,104,9,8,'#75b3d6',lw=.45,ec='#3469a5',r=1.5)
 b(242,102,4.5,12,orange,r=1);b(283.5,102,4.5,12,blue,r=1)
 ax.plot([249,281],[108,108],c=ink,ls=':',lw=.7,zorder=5)
 t(265,128,'T_i(t) = T_o(t) G_i',ink,5.8,False,'center')
 t(265,140,'Coupled wrists: 14/14',green,6.1,True,'center')
 t(265,150,'vs. 11/14 uncoupled',soft,5.6,False,'center')
 # Card B: Real Allegro 3-finger crop
 b(310,79,74,78,'#f4f7fc',lw=.55,ec='#b8cee8',r=3.5)
 t(347,87.5,'Allegro 3-finger tripod',ink,6.1,True,'center')
 photo(316,95,62,hand_frame('panda_dice-15494.mp4',105))
 t(347,140,'Free-object: 10/10',blue,6.1,True,'center')
 t(347,150,'Fixed mount: 13 → 45/128',soft,5.55,False,'center')
 # Closed-loop verification gate bar
 b(228,163,156,34,warm,lw=.55,ec='#ebbca2',r=3.5)
 t(306,173.5,'960 Hz Verification Gates',orange,6.65,True,'center')
 t(306,186,'Goal  ·  Pad/Tip Load  ·  Clearance  ·  IK Limits',ink,5.8,False,'center')
 # Feedback loop from Verifier back to VLM Object Program / Grasps
 ax.plot([306,306,161],[197,209,209],c=orange,lw=1.0,zorder=6)
 arrow(161,209,161,198,orange,1.0)
 t(233.5,209,' Revise grasp / clearance on fail ',orange,6.15,True,'center',
   bbox={'facecolor':'white','edgecolor':'none','pad':.6},zorder=10)
 arrow(385,56,393,56,green,.95)
 # Stage 4: Verified outputs
 photo(394,22,116,sample(k,'ego',i))
 pill(397,30,'Registered composite',ink,size=5.4)
 for j,col in enumerate([orange,blue]):
  w=uv[64:i+1,j]
  u=394+w[:,0]*116/960;v=22+w[:,1]*116/960
  ax.plot(u,v,c='white',lw=1.95,zorder=7);ax.plot(u,v,c=col,lw=1.15,zorder=8)
  ax.scatter([u[-1]],[v[-1]],c=col,s=15,ec='white',lw=.65,zorder=9)
 # Real telemetry plot matching hoyer_tray-03300 bilateral pad load
 t(394,95.5,'Pad normal load (N)',green,6.3,True)
 p_ax=axes(410,104,97,36)
 lpad=normals[:,0,0]+normals[:,0,1]
 rpad=normals[:,1,0]+normals[:,1,1]
 p_ax.plot(tm,lpad,c=orange,lw=.95,label='Left')
 p_ax.plot(tm,rpad,c=blue,lw=.95,label='Right')
 p_ax.axvline(tm[i],ls='--',c=ink,lw=.85)
 p_ax.set(xlim=(0,tm[-1]),ylim=(0,max(lpad.max(),rpad.max())*1.18),xticks=[0,5,10,15])
 p_ax.tick_params(labelsize=5.6,pad=1.5)
 p_ax.legend(ncol=2,loc='upper right',bbox_to_anchor=(1.02,1.22),handlelength=1.0,columnspacing=.6,fontsize=5.5)
 # 2x2 data stream pills
 streams=[(394,152,'q_k, dq_k','Joint states'),(454,152,'T_k, w_k','TCP & jaw'),
          (394,176,'C_k, F_k','Contacts'),(454,176,'s(k), X_k','Sync & 6D')]
 for sx,sy,sym,desc in streams:
  b(sx,sy,56,21,mist,lw=.5,ec=stroke,r=2.5)
  t(sx+28,sy+7.5,sym,green,6.2,True,'center')
  t(sx+28,sy+15.8,desc,soft,5.5,False,'center')
 save(f,'method')

def chart(x1,x2,x3,h=147):
 f,a,t,b,arrow,panel,axes=canvas(h);rows=[]
 for i,(title,ylabel) in enumerate([x1,x2,x3]):
  x=171*i
  t(x+2,7,title,ink,8.35,True)
  q=axes(x+28,24,135,h-51)
  q.grid(axis='x',visible=False);q.grid(axis='y',color=stroke,lw=.45,zorder=0,alpha=.75)
  q.set_ylabel(ylabel,labelpad=3)
  rows.append(q)
 return f,*rows
def bar(ax,xticks,values,names,colors,maxval,step):
 n=len(xticks)
 ax.set(xlim=(-.52,n-.48),ylim=(0,maxval*1.32),xticks=np.arange(n),xticklabels=xticks,yticks=np.arange(0,maxval+.001,step))
 w=.73/len(values)
 for k,(series,col,label) in enumerate(zip(values,colors,names)):
  x=np.arange(n)+(k-(len(names)-1)/2)*w
  rect=ax.bar(x,series,width=w*.91,fc=col,label=label,zorder=3)
  if n==4 and maxval>500 and k==0 and len(values)==2:
   labels=['' if v==v2 else str(v) for v,v2 in zip(series,values[1])]
   ax.bar_label(rect,labels=labels,padding=1.6,fontsize=6.9)
  elif n==4 and maxval>500 and k==1 and len(values)==2:
   for i,(v,v2) in enumerate(zip(values[0],series)):
    ax.text(i if v==v2 else x[i],v2+18,str(v2),ha='center',va='bottom',fontsize=6.9)
  else:ax.bar_label(rect,padding=1.6,fontsize=6.9,fmt='%g')
 ax.legend(ncol=len(values),loc='upper center',bbox_to_anchor=(.50,1.072),columnspacing=.87,handlelength=1.10,handletextpad=.48)
def agreement():
 f,a,b,c=chart(('(a)  Visible object centers','Cumulative share'),('(b)  Error per trajectory','Replay error (%)'),('(c)  Transfer with iiwa','Strict passes / 21'))
 r=[x for x in table('scale/points.csv') if x['eligible']=='True']
 a.axhline(.5,color=stroke,ls=':',lw=.75,zorder=1)
 for k,n,color in [('frozen_pct_diag','Fixed start',orange),('error_pct_diag','Replay',green)]:
  v=np.sort([float(x[k]) for x in r]);med=np.median(v)
  a.plot(v,np.arange(1,len(v)+1)/len(v),c=color,lw=1.45,label=n,zorder=3)
  a.scatter([med],[.5],c=color,s=17,zorder=5)
  if k=='error_pct_diag':
   a.annotate(f'{med:.2f}%',xy=(med,.5),xytext=(1.6,.80),color=color,fontsize=6.9,weight='bold',ha='left',va='center',
              arrowprops=dict(arrowstyle='-',color=color,lw=.75,shrinkA=2,shrinkB=2))
  else:
   a.text(med+1.3,.485,f'{med:.2f}%',color=color,fontsize=6.9,weight='bold',ha='left',va='center')
 a.set(xlim=(0,34),ylim=(0,1.04),yticks=[0,.25,.5,.75,1],xlabel='Image error (% of diagonal)')
 a.legend(loc='lower right',handlelength=1.4)
 for key,label,col,mark in [('Two objects','Packing',green,'o'),('Loaded tray','Tray',orange,'^'),('Ego5','Ego5',blue,'s')]:
  rr=[x for x in table('scale/clips.csv') if x['group']==key]
  b.scatter([float(x['mean_fixed_pct']) for x in rr],[float(x['mean_pct']) for x in rr],marker=mark,s=17,c=col,edgecolors='white',lw=.35,label=label,zorder=4)
 b.plot([0,22],[0,22],'--',lw=.82,color=soft)
 b.set(xlim=(0,22),ylim=(0,22),xlabel='Fixed start error (%)')
 b.legend(loc='upper left',handlelength=.7)
 d=read('transfer/summary14.json')['motion_and_contact']['pooled'][1:]
 xx=[round(1000*x['setback_m']) for x in d];yy=[x['task_and_motion'] for x in d]
 c.plot(xx,yy,c=green,lw=1.45,ms=4.2,marker='o',zorder=3)
 c.set(xlim=(-12,214),xticks=xx,ylim=(0,23),yticks=[0,5,10,15,20],xlabel='Mount setback (mm)')
 for x,y in zip(xx,yy):c.text(x,y+1.0,str(y),ha='center',fontsize=7.2,weight='bold' if y==19 else 'regular',color=green if y==19 else ink)
 save(f,'agreement')
def control():
 f,a,b,c=chart(('(a)  Control strategy','Passes / 7'),('(b)  Object-relative grasp','Residual (mm)'),('(c)  Inference and local fit','Strict passes / 35'))
 outcomes=read('control/control_summary.json')['exp3_mechanisms']['outcomes']
 bar(a,['Direct','Smooth','Constrained'],[[r[k] for r in outcomes] for k in ('task_pass','motion_task_pass')],['Task','Task + motion'],[mint,green],7,2)
 g=read('control/grip_summary.json')['overall']
 bar(b,['Median','95th percentile'],[[round(g[x+'_'+metric+'_mm'],2) for x in ('median','p95')] for metric in ('drift','lag1')],['Aligned','One frame late'],[green,orange],12,3)
 q=table('inference/policies.csv')
 for idx,ix,iy in [(0,-7,-5),(1,1,5),(2,5,-1),(5,4,1)]:
  row=q[idx];x=100*float(row['usd_each']);y=int(row['strict'])
  c.scatter([x],[y],s=24,c=green if idx==5 else blue,ec='white',lw=.5,zorder=3)
  c.annotate(['Medium','High','Max','','','Max + fit'][idx],(x,y),xytext=(ix,iy),textcoords='offset points',fontsize=7.4,ha='right' if idx==1 else 'left',va='bottom'if iy>0 else 'top',weight='bold' if idx==5 else 'regular',color=green if idx==5 else ink)
 c.annotate('',xy=(3.258,33.86),xytext=(3.258,31.14),arrowprops=dict(arrowstyle='-|>',color=green,lw=1.15))
 c.text(3.38,32.5,'+3 strict\n($0 extra)',fontsize=6.7,color=green,weight='bold',va='center')
 c.set(xlim=(2.28,5.36),ylim=(28.6,35),xticks=[2.5,3,3.5,4,4.5,5],yticks=[29,30,31,32,33,34,35],xlabel='Generation cost (US cents)')
 save(f,'control')
def robustness():
 f,a,b,c=chart(('(a)  Dynamics perturbations','Pass rate (%)'),('(b)  Paired translations','Passes / 145'),('(c)  Frozen policy evaluation','Passes / 750'))
 r=table('robust/exp5_robustness.csv')[1:5]
 bar(a,['Pack','Bottle','Tray','Ego5'],[[round(100*int(x[k])/int(x['trials'])) for x in r] for k in ('task','strict')],['Task','Strict'],[mint,green],100,25)
 r=table('robust/stress_paired.csv')
 bar(b,['Task','Strict','Contact'],[[int(x[k]) for x in r] for k in ('fixed','shifted')],['Fixed','Recentered'],[orange,green],145,30)
 b.text(1.18,158,'+40.7 pp',fontsize=6.9,weight='bold',color=green,ha='center')
 r=table('robust/exp5_policy.csv')[:4]
 bar(c,['1 direct','1 corr.','10 corr.','25 corr.'],[[int(x[k]) for x in r]for k in ('task_success','motion_valid')],['Task','Valid task'],[mint,green],600,150)
 c.set_xlabel('Demonstrations per policy')
 save(f,'robustness')
def extension():
 episodes=[('block-27082','Block'),('dice-15494','Die'),('stapler-8135','Stapler'),('tape_measure-15517','Tape measure'),('suz_011','Bottle')]
 f,a,t,b,arrow,photo,axes=canvas(187)
 w=95.75
 for col,(k,title) in enumerate(episodes):
  x=19+col*98.5
  t(x+w/2,6,title,ink,8.3,True,'center')
  cap=cv.VideoCapture(str(D/'media'/k/'ego.mp4'),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
  n=int(cap.get(cv.CAP_PROP_FRAME_COUNT)); cap.release()
  if n<=0:raise OSError('Missing registered replay for '+k)
  j=round(n*(.65 if k=='suz_011' else .435))
  for row,(view,idx) in enumerate([('human',j),('ego',j),('wide',n-1)]):
   y=16+row*56.5
   photo(x,y,w,sample(k,view,idx))
   if col==0:t(8,y+27,['Human','Robot','Final state'][row],ink,7.8,True,'center',rotation=90)
 save(f,'extension')

def dexterity():
 f,a,t,b,arrow,photo,axes=canvas(198)
 demos=[('panda','dice-15494','Panda   /   green die',[43,105,188]),('iiwa','suz_011','iiwa 14   /   bottle',[43,123,244])]
 data=table('hand/signals.csv')
 for r,(bot,key,name,frames) in enumerate(demos):
  y=14+96*r
  t(0,y-8,name,ink,8.4,True)
  sub=[s for s in data if s['robot']==bot and s['id']==key]
  cap=cv.VideoCapture(str(D/'hand'/(bot+'_'+key+'.mp4')))
  for j,idx in enumerate(frames):
   cap.set(1,idx);ok,img=cap.read();assert ok
   photo(113*j,y,110,cv.cvtColor(img,cv.COLOR_BGR2RGB))
   t(113*j+55,y+70,['Grasp','Carry','Released'][j]+'   '+format(idx/30,'.2f')+' s',soft,7.2,False,'center')
  cap.release()
  ax=axes(386,y+1,120,60)
  times=np.array([float(s['timestamp_s'])for s in sub])
  for j in frames:ax.axvline(j/30,lw=.7,color=soft,ls='--')
  for label,col in [('thumb',green),('index',orange),('middle',blue)]:
   ax.plot(times,[float(s[label+'_N']) for s in sub],color=col,lw=.95,label=label.title())
  ax.set_xlim(0,times[-1]);ax.set_ylim(bottom=-.1);ax.set_ylabel('Force (N)',labelpad=2)
  ax.set_xticks(range(0,round(times[-1])+1,2))
  ax.set_xlabel('Time (s)',labelpad=1)
  ax.tick_params(length=2,pad=1)
  if r==0:ax.legend(ncol=3,bbox_to_anchor=(.47,1.31),loc='upper center',columnspacing=.9,handlelength=1.1,handletextpad=.35,fontsize=7.1)
 save(f,'dexterity')
if __name__=='__main__':
 for fn in [hero,method,agreement,control,robustness,extension,dexterity]:fn()
 from webplots import website_plots
 if args.web:website_plots(T,args.web)
