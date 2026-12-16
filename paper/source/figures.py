"""Rebuild publication graphics from fresh tables and actual source / robot frames."""
from pathlib import Path
import csv,sys,json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
D=Path(__file__).resolve().parent;P=D.parent;T=P/'tables';F=D/'figures';A=D/'panels'
F.mkdir(exist_ok=True);A.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.9,'axes.titlesize':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'pdf.fonttype':42,'axes.labelcolor':'#325268','axes.titlecolor':'#122f42','text.color':'#173346','xtick.color':'#345161','ytick.color':'#345161','xtick.major.size':0,'ytick.major.size':0})
ink='#12364c';green='#01796b';orange='#c2622d';muted='#8eabba';light='#e0ecec'
def rows(name):return list(csv.DictReader((T/(name+'.csv')).open()))
def data(name):return json.loads((T/(name+'.json')).read_text())
def yn(v):return str(v).lower()in ('1','true')
def save(f,n):
 f.savefig(F/f'fig{n}.pdf',bbox_inches='tight',pad_inches=.06,dpi=230)
 f.savefig(F/f'fig{n}.png',bbox_inches='tight',pad_inches=.06,dpi=210)
 plt.close(f)
def label(ax,t):ax.set_title(t,loc='left',pad=9);ax.grid(axis='y',color=light,lw=.7)
def fig1():
 f,axs=plt.subplots(3,3,figsize=(8.9,4.95),gridspec_kw={'hspace':.045,'wspace':.026})
 for i,tag in enumerate(['Transfer','Constraint','Coordination']):
  for j,title in enumerate(['A   Source video','B   Registered view','C   Robot workspace']):
   ax=axs[i,j];ax.imshow(Image.open(A/f'panel_{i}_{j}.jpg'),aspect='auto');ax.axis('off')
   if not i:ax.set_title(title,loc='left',pad=7,fontsize=10.5)
 save(f,1)
def fig2():
 f=plt.figure(figsize=(9.25,3.5));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 for j,(tag,t,detail)in enumerate([('01  /  OBSERVE','Motion and keyframes','Dense flow • 12 views'),('02  /  REGISTER','Scene program','Parts • events • grasp'),('03  /  RETARGET','Native robot','IK • timing • base path'),('04  /  VERIFY','Replay and score','FK • task predicates')]):
  x=.003+j*.255
  ax.text(x,.977,tag,weight='bold',color=green,va='top');ax.text(x,.852,t,weight='bold',fontsize=10.6)
  im=f.add_axes([x,.446,.223,.355]);im.imshow(Image.open(A/f'method{j}.jpg'),aspect='auto');im.axis('off')
  ax.text(x,.377,detail,fontsize=8.6)
  if j<3:ax.annotate('',(x+.255,.625),(x+.222,.625),arrowprops=dict(arrowstyle='-|>',lw=1.15,color=green))
 for x,j,s,t,col in [(.002,0,'Independent image review','Six other frames • masks and secondary objects',green),(.514,1,'Physical replay','Fixed goal • two bounded control updates',ink)]:
  ax.add_patch(FancyBboxPatch((x+.011,.021),.46,.234,boxstyle='round,pad=.011,rounding_size=.014',facecolor='#eef5f5',edgecolor='none'))
  ax.text(x+.017,.165,s,weight='bold',color=col,fontsize=9.6)
  ax.text(x+.017,.067,t,fontsize=8.35)
 save(f,2)
names={'panda':'Panda','ur5e':'UR5e','iiwa':'iiwa','dexterous_allegro':'Allegro','dual_panda':'Dual','mobile_panda':'Mobile','mobile_bimanual':'Mobile dual','precision_panda':'Precision'}
def fig3():
 f,(l,r)=plt.subplots(1,2,figsize=(9.2,2.95),gridspec_kw={'width_ratios':[1.45,1]});f.subplots_adjust(wspace=.37)
 a=rows('exp2_cross_embodiment');b=[p for p in rows('exp2_native_transfer')if not yn(p['reference'])]
 for ax,z,t,metric in [(l,a,'A   Task completion in controlled scenes','task_success'),(r,b,'B   Changed arm, fixed TCP path','motion_check')]:
  keys=list(dict.fromkeys(q['target_embodiment']for q in z));xx=np.arange(len(keys))
  for i,k in enumerate(keys):
   v=[q for q in z if q['target_embodiment']==k];tot=len(v);num=sum(yn(q[metric]) for q in v)
   ax.bar(i,100*num/tot,color=green if ax is l else ink,width=.62);ax.text(i,100*num/tot+3,f'{num}/{tot}',ha='center',fontsize=8.3,weight='bold')
  label(ax,t);ax.set(ylim=(0,117),ylabel='Pass rate (%)',yticks=[0,25,50,75,100]);ax.set_xticks(xx,[names[k] for k in keys],rotation=25,ha='right')
 save(f,3)
def fig4():
 f,axes=plt.subplots(1,3,figsize=(9.25,2.8));f.subplots_adjust(wspace=.36)
 allrows=rows('mechanism_samples')
 for i,(ax,key,tag,unit)in enumerate(zip(axes,['cap','insertion','mobile_tray'],['A   Cap rotation','B   Terminal seating','C   Tray tilt'],['Angle (deg)','Insertion (mm)','Tilt (deg)'])):
  z=[p for p in allrows if p['mechanism']==key];label(ax,tag)
  for j,v in enumerate(dict.fromkeys(p['variant']for p in z)):
   part=[p for p in z if p['variant']==v];x=np.array([float(p['time_s'])for p in part]);y=np.array([float(p['value'])for p in part])
   txt=(['Closed','Open','Tripod']if i==0 else ['Direct','Filtered','Corrected'])[j]
   ax.plot(x,y,lw=1.45,color=[orange,muted,green][j],ls=[':','--','-'][j],label=txt)
  if i==1:ax.set_ylim(-5,max(14,ax.get_ylim()[1]))
  ax.set(xlabel='Time (s)',ylabel=unit);ax.legend(frameon=False,fontsize=7.8,loc='best',handlelength=1.7)
 save(f,4)
def fig5():
 a=rows('exp4_agent_ablation');f,(l,r)=plt.subplots(1,2,figsize=(9,2.75),sharey=True);f.subplots_adjust(wspace=.15)
 labels=['Medium','High','Max','Medium → Max','High → Max','Max + local repair']
 for i,(ax,k,t)in enumerate([(l,'mean_usd_per_episode','A   API cost per clip (USD)'),(r,'strict_pass_rate','B   Strict pass rate (%)')]):
  y=np.arange(len(a));x=np.array([float(q[k]) for q in a])*(100 if i else 1)
  ax.barh(y,x,color=[muted,muted,ink,green,green,green],height=.55)
  for j,v in enumerate(x):ax.text(v+max(x)*.024,j,f'{v:.1f}'if i else f'{v:.3f}',va='center',fontsize=8.6)
  ax.set_yticks(y,labels);ax.set(xlim=(0,max(x)*1.21),ylim=(5.55,-.55));ax.set_title(t,loc='left',pad=9);ax.grid(axis='x',color=light)
 save(f,5)
def fig6():
 a=rows('exp5_policy');f,(l,r)=plt.subplots(1,2,figsize=(9.05,3.12),gridspec_kw={'width_ratios':[1.1,1.55]});f.subplots_adjust(wspace=.38)
 keys=list(dict.fromkeys(x['regime']for x in a));tasks=list(dict.fromkeys(x['episode_id']for x in a))
 tbl=np.array([[100*float(next(x['mean_success_rate'] for x in a if x['regime']==k and x['episode_id']==t))for k in keys]for t in tasks])
 label(l,'A   Five-task mean');x=np.arange(4)
 for j,key in enumerate(['mean_success_rate','motion_valid_rate']):
  v=[np.mean([100*float(p[key])for p in a if p['regime']==k])for k in keys]
  l.bar(x+(j-.5)*.37,v,.345,color=[muted,green][j],label=['Task','Task + motion'][j])
 l.set_xticks(x,['Direct','1×','10×','25×']);l.set(ylim=(0,100),ylabel='Success (%)');l.legend(frameon=False,fontsize=8.1,ncol=2,loc='upper center')
 r.imshow(tbl,aspect='auto',vmin=0,vmax=100,cmap=mpl.colors.LinearSegmentedColormap.from_list('sea',['#eff6f5','#007568',ink]))
 r.set_xticks(x,['Direct','1×','10×','25×']);r.set_yticks(range(5),[{'panda':'Transfer','iiwa':'Drawer','precision_panda':'Insert','dexterous_allegro':'Reorient','mobile_bimanual':'Tray'}[next(v['embodiment']for v in a if v['episode_id']==t)]for t in tasks])
 for i,j in np.ndindex(tbl.shape):r.text(j,i,f'{tbl[i,j]:.1f}',color='white' if tbl[i,j]>39 else ink,ha='center',va='center',weight='bold')
 r.set_title('B   Task completion by demonstration set (%)',loc='left',pad=9)
 save(f,6)
def fig7():
 a=[q for q in rows('holdout')if yn(q['compared'])];f,(l,r)=plt.subplots(1,2,figsize=(9,2.52));f.subplots_adjust(wspace=.36)
 for k,c,n in [('first_point_pct',muted,'First position'),('error_pct',green,'Retargeted path')]:
  x=np.sort([float(q[k])for q in a]);l.step(x,100*np.arange(1,len(x)+1)/len(x),color=c,label=n,where='post',lw=1.8)
 l.set(xlim=(0,30),ylim=(0,103),xlabel='Tolerance (% of frame diagonal)',ylabel='Frames within tolerance (%)');l.legend(frameon=False,loc='lower right',fontsize=8);label(l,'A   Six additional views per clip')
 b=rows('validation');z=np.array([float(q['mean_unmasked_plate_fraction'])*100 for q in b]);r.hist(z,bins=np.arange(0,101,5),color=ink,rwidth=.87);r.axvline(z.mean(),color=orange,lw=1.6);label(r,'B   Photographic background retained');r.set(xlim=(0,100),xlabel='Unmasked source area (%)',ylabel='Clips')
 save(f,7)
if __name__=='__main__':
 for i in map(int,sys.argv[1:] or range(1,8)):globals()['fig'+str(i)]()
