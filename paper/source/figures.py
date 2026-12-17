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
def plate(k,view,i):
 # Use a consistent aspect ratio without stretching square head-camera images.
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
   ax.add_patch(FancyBboxPatch((x,y),w,height,boxstyle=f'round,pad=0,rounding_size={r}',fc=color,ec=ec or color,lw=lw))
  else:
   ax.add_patch(Rectangle((x,y),w,height,fc=color,ec=ec or color,lw=lw))
 def arrow(x,y,end,v,c=soft,lw=1):
  ax.add_artist(FancyArrowPatch((x,y),(end,v),arrowstyle='-|>',mutation_scale=7.5,linewidth=lw,color=c,shrinkA=.6,shrinkB=.6))
 def photo(x,y,w,img,border=True):
  ax.imshow(img,extent=(x,x+w,y+w*9/16,y),aspect='auto',zorder=0)
  if border:
   ax.add_patch(Rectangle((x,y),w,w*9/16,fill=False,ec=stroke,lw=.48,zorder=5))
 def axes(x,y,w,height):
  b=f.add_axes((x/510,(h-y-height)/h,w/510,height/h))
  b.tick_params(length=0,pad=2.4);b.grid(axis='x',lw=.5,color=stroke,alpha=.75);b.set_axisbelow(True)
  return b
 return f,ax,label,box,arrow,photo,axes

def hero():
 f,a,t,b,arrow,panel,axes=canvas(204)
 for x,s in [(0,'(a)  Human demonstration'),(161,'(b)  Registered robot replay'),(334,'(c)  Synchronized measurements')]:
  t(x,6,s,size=8.2,bold=True)
 for j,(k,i) in enumerate([('hoyer_pick-03810',225),('erase',159)]):
  y=16+j*96
  for x,view in [(0,'human'),(161,'ego')]:
   panel(x,y+2,156,plate(k,view,i))
  with np.load(D/'data'/(k+'.npz'))as z:
   tm=z['timestamp_s'];now=tm[i]
   if j==0:
    t(334,y+4,'Gripper contact',green,8,True)
    ax=axes(364,y+16,141,45)
    for idx_i,(name,col,level)in enumerate([('Sponge',green,2),('Tube',blue,1)]):
     flags=z['contact_flag'][:,idx_i].astype(bool)
     on=tm[np.where(flags)[0][0]];off=tm[np.where(flags)[0][-1]+1]
     ax.barh(level,tm[-1],height=.55,fc=mist)
     ax.barh(level,off-on,left=on,height=.55,fc=col)
    ax.set(xlim=(0,tm[-1]),ylim=(.45,2.6),yticks=[1,2],yticklabels=['Tube','Sponge'],xticks=[0,3,6,9,12])
    ax.spines['left'].set_visible(False)
    t(434,y+76,'Robot time (s)',soft,7.1,ha='center')
   else:
    t(334,y+4,'Board normal force (N)',green,8,True)
    ax=axes(349,y+16,156,47)
    ax.set(xlim=(0,10),ylim=(0,4.25),yticks=[0,2,4],xticks=[0,2,4,6,8,10])
    ax.fill_between(tm,z['board_normal_N'],0,color=mint)
    ax.plot(tm,z['board_normal_N'],c=green,lw=1.25)
    fnorm=float(z['board_normal_N'][i])
    ax.scatter([now],[fnorm],color=orange,s=17,zorder=9)
    ax.text(now+0.35,fnorm+0.15,f'{fnorm:.2f} N',fontsize=6.9,weight='bold',color=orange,va='bottom')
    t(430,y+81,'Robot time (s)',soft,7.1,ha='center')
   ax.axvline(now,ls='--',color=orange,lw=1.2,dashes=(2,1.65),zorder=8)
   t(505,y+4,f'{now:.2f} s',orange,7.8,True,'right')
 save(f,'hero')

def method():
 f,ax,t,b,arrow,photo,axes=canvas(228)
 k='hoyer_tray-03300';i=138
 with np.load(D/'data'/(k+'.npz'))as z:
  uv=z['eef_uv_px'].copy();tm=z['timestamp_s'];flags=z['bilateral_contact']
 # Four linked stages with rounded headers, screenshot tiles, and closed-loop repair card.
 for num,x,w,label in [(1,0,98,'Video sources'),(2,112,125,'Vision agent'),(3,247,125,'Contact simulation'),(4,382,128,'Replay & outputs')]:
  b(x,0,13,13,green,r=3);t(x+6.5,6.8,str(num),'white',7.6,True,'center')
  t(x+17,6.8,label,ink,8.45,True)
  b(x,15.5,w,.9,stroke)
 for j,(name,sub,ep,vi,ix) in enumerate([
   ('Public ego video','Wearable RGB','hoyer_pick-03810','human',125),
   ('Project recordings','Head camera','erase','human',159),
   ('Internet excerpts','Cooking clips',None,None,None)]):
  y=25+j*46
  if ep:
   photo(0,y,39,plate(ep,vi,ix))
  else:
   b(0,y,39,22,pale,lw=.48,ec=stroke,r=2)
   ax.add_patch(Polygon([[16,y+5],[16,y+15],[25,y+10]],closed=True,color=blue))
   b(4,y+18,31,.75,blue);b(4,y+18,12,.75,orange)
  t(43,y+5,['Public ego','Project','Internet'][j],ink,7.25,True)
  t(43,y+16,['RGB clips','Head camera','YouCook2'][j],soft,7.05)
  ax.plot([97,103],[y+11,y+11],c=stroke,lw=.9)
 ax.plot([103,103],[36,128],c=stroke,lw=.9)
 arrow(103,58,111,58)
 for x,view,tag in [(112,'human','Source observation'),(247,'wide','Active 3D contact core'),(382,'ego','64.8% real photo context')]:
  photo(x,24,125,sample(k,view,i))
  t(x,102,tag,green,7.5,True)
 for j,color in enumerate([orange,blue]):
  w=uv[64:i+1,j]
  u=382+w[:,0]*125/960;v=24+w[:,1]*125/960
  ax.plot(u,v,c='white',lw=2.1);ax.plot(u,v,c=color,lw=1.3)
  ax.scatter([u[-1]],[v[-1]],c=color,s=20,ec='white',lw=.75,zorder=9)
 for start in [237.2,372.2]:arrow(start,58,start+9,58)
 for x,text in [(112,['Select active state transition','Propose objects & grasp order','Anchor surface landmarks']),
                (247,['Fit tray, payloads & support','Solve robot arm trajectories','Verify load, clearance & goal']),
                (382,['Joint angles & tool poses','Jaw width & contact forces','Object poses & source index'])]:
  for j,line in enumerate(text):t(x,115+j*10.2,line,ink,7.2)
 # Bottom paired intervention card showing closed-loop failure repair.
 b(0,151,98,51,mist,lw=.55,ec=stroke,r=4)
 t(7,161,'Case: Loaded tray',soft,7.6,True)
 t(7,174,'Shared rigid body',ink,7.2)
 t(7,185,'Two gripper sites',ink,7.2)
 t(7,196,'One object frame',ink,7.2)
 b(112,151,125,51,pale,lw=.55,ec='#c6d9ef',r=4)
 b(247,151,125,51,warm,lw=.55,ec='#f0cbb2',r=4)
 b(382,151,128,51,mint,lw=.55,ec='#9cd2c6',r=4)
 for x,tag,first,second,c in [(112,'Object program','Grip opposing tray edges.','Keep both items supported.',ink),
       (247,'Contact check','Independent paths lost','pad load in 3 of 14 trials.',orange),
       (382,'Coupled wrists','Shared tray frame kept','all pads loaded in 14 of 14.',green)]:
  t(x+7,161,tag,c,7.8,True);t(x+7,175,first,ink,7.15);t(x+7,187,second,ink,7.15)
 arrow(237.2,176,246.2,176);arrow(372.2,176,381.2,176,green)
 ax.plot([309.5,309.5,174.5],[202,217,217],c=orange,lw=.95)
 arrow(174.5,217,174.5,203,orange,.95)
 t(242,217,' Revise grasp plan ',orange,7.15,True,ha='center',bbox={'facecolor':'white','edgecolor':'none','pad':.5})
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
 for k,n,color,dx,ha in [('frozen_pct_diag','Fixed start',orange,1.2,'left'),('error_pct_diag','Replay',green,-1.1,'right')]:
  v=np.sort([float(x[k]) for x in r]);med=np.median(v)
  a.plot(v,np.arange(1,len(v)+1)/len(v),c=color,lw=1.45,label=n,zorder=3)
  a.scatter([med],[.5],c=color,s=17,zorder=5)
  a.text(med+dx,.535,f'{med:.2f}%',color=color,fontsize=6.9,weight='bold',ha=ha)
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
