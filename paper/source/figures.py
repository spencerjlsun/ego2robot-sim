"""Vector study figures. Run in any directory with ../tables and ./panels present."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image
D=Path(__file__).resolve().parent
T=D.parent/'tables'
F=D/'figures';F.mkdir(exist_ok=True)
navy='#132c42';teal='#067968';amber='#c16a37';sky='#4c78a8';steel='#496576';gray='#d1dce2';bg='#edf3f5'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','text.color':navy,'axes.edgecolor':gray,'axes.labelcolor':steel,'xtick.color':steel,'ytick.color':steel,'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':8.4})
def rows(k):
 return list(csv.DictReader((T/(k+'.csv')).open()))
def save(f,i):
 f.savefig(F/f'fig{i}.pdf',dpi=280,bbox_inches='tight',pad_inches=.04)
 f.savefig(F/f'fig{i}.png',dpi=189,bbox_inches='tight',pad_inches=.04)
 plt.close(f)
def panel(ax,key):
 ax.imshow(Image.open(D/'panels'/(key+'.jpg')),aspect='auto');ax.axis('off')
def title(ax,x):
 ax.set_title(x,loc='left',fontsize=10.3,pad=8,fontweight='bold')
def clean(ax,axis='y'):
 ax.grid(axis=axis,color=gray,lw=.6,alpha=.75);ax.set_axisbelow(True)
def text(f,x,y,s,sz=10,c=navy,align='left',w='bold'):
 f.text(x,y,s,fontsize=sz,color=c,ha=align,va='center',fontweight=w)
def fig1():
 f=plt.figure(figsize=(10.2,4.48))
 pairs=['Bin sorting','Drawer opening','Stirring','Tray transport','Cup rotation','Table clearing','Sheet adjustment','Bore finishing']
 names=['Panda','iiwa14','UR5e','Dual Panda','Allegro','Mobile Panda','Mobile dual','Panda']
 for i in range(8):
  y=.91-.494*(i//4);x=(i%4)*.251
  text(f,x,y,chr(65+i),9.5,teal);text(f,x+.021,y,pairs[i],9.6)
  for j in range(2):panel(f.add_axes([x+.123*j,y-.294,.121,.26]),f'v{i}_{j}')
  text(f,x,y-.334,'Source',8.6,steel,w='normal')
  text(f,x+.123,y-.334,names[i],8.6,teal)
 save(f,1)
def fig2():
 f=plt.figure(figsize=(10.2,4.4))
 for i,(a,b,key,c) in enumerate([('Observe','Flow + five frames','s0','RGB video'),('Separate','Mask + camera fit','plate','Photographic plate'),('Plan','Object path + IK','s2','Native geometry'),('Replay','Depth + time map','s1','Camera composite')]):
  x=.252*i
  text(f,x,.97,'0'+str(i+1),10,teal);text(f,x+.038,.97,a,12)
  text(f,x,.894,b,9.2,steel,w='normal')
  panel(f.add_axes([x,.523,.235,.325]),key)
  text(f,x,.463,c,9)
  if i<3:text(f,x+.244,.685,'›',17,teal,'center')
 ax=f.add_axes([0,.0,.991,.375]);ax.set(xlim=(0,100),ylim=(0,20));ax.axis('off')
 from matplotlib.patches import Rectangle
 for x,w,l,b in [(0,23,'Scene specification','Objects, joints, events'),(26,22,'Compile','MuJoCo + controller'),(51,23,'Check','Task, pose, contact'),(77,23,'Select','Lowest verified cost')]:
  ax.add_patch(Rectangle((x,8),w,11,facecolor=bg if x<77 else '#e1f1ec',edgecolor='none'))
  ax.text(x+1.35,15.3,l,fontsize=10,fontweight='bold',va='center',color=teal if x==77 else navy)
  ax.text(x+1.35,11.55,b,color=steel,fontsize=8.9,va='center')
  if x:ax.annotate('',xy=(x-.1,13.5),xytext=(x-3.1,13.5),arrowprops=dict(arrowstyle='->',color=steel))
 ax.plot([62,62,11.5],[7.4,2.3,2.3],color=amber,lw=1.4)
 ax.annotate('',xy=(11.5,8),xytext=(11.5,2),arrowprops=dict(arrowstyle='->',lw=1.4,color=amber))
 ax.text(37,2.35,'  Revise up to twice using verifier feedback  ',ha='center',va='center',fontsize=9.1,color=amber,bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
 save(f,2)
def fig3():
 f=plt.figure(figsize=(10.2,4.3))
 data=rows('exp2_native_transfer');got=rows('exp2_cross_embodiment')
 for i,k in enumerate(['panda','iiwa','ur5e','dexterous_allegro']):
  x=i*.251;panel(f.add_axes([x,.592,.243,.39]),f'r{i}')
  text(f,x,.532,['Panda','KUKA iiwa14','UR5e + 2F-85','Panda + Allegro'][i],10)
  z=[d for d in data if d['target_embodiment']==k and d['reference']=='False']
  for j,(name,count,c) in enumerate([('Full IK',sum(float(d['ik_rate'])==1 for d in z),sky),('All checks',sum(d['motion_check']=='True'for d in z),teal)]):
   y=.416-.123*j
   text(f,x,y,name,8.7,steel,w='normal')
   ax=f.add_axes([x+.082,y-.02,.094,.038]);ax.barh([0],[1],color=bg);ax.barh([0],[count/len(z)],color=c);ax.axis('off');ax.set_xlim(0,1)
   text(f,x+.233,y,f'{count}/{len(z)}',9,c,'right')
 ax=f.add_axes([0,0,.99,.17]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
 ax.axhline(.98,color=gray)
 ax.text(0,.49,'Dynamics',fontsize=9.2,va='center',fontweight='bold')
 for i,k in enumerate(['panda','iiwa','ur5e','dexterous_allegro','dual_panda','mobile_panda','mobile_bimanual']):
  z=[d for d in got if d['target_embodiment']==k];n=sum(d['task_success']=='True'for d in z)
  x=.162+.127*i
  ax.text(x,.68,['Panda','iiwa14','UR5e','Allegro','Dual','Mobile','Mobile dual'][i],ha='center',va='center',color=steel,fontsize=8.7);ax.text(x,.24,f'{n}/{len(z)}',ha='center',va='center',fontweight='bold')
 save(f,3)
def fig4():
 f,axes=plt.subplots(1,3,figsize=(10.2,2.57));f.subplots_adjust(wspace=.34)
 raw=rows('exp3_traces')
 for j,(kind,key,heading,unit) in enumerate([('insertion','rim_load_N','a    Insertion','Rim load (N)'),('cap','rotation_deg','b    Cap rotation','Rotation (°)'),('mobile_tray','tray_tilt_deg','c    Mobile carry','Tray tilt (°)')]):
  ax=axes[j];clean(ax);title(ax,heading)
  groups=list(dict.fromkeys(d['variant']for d in raw if d['mechanism']==kind))
  for i,g in enumerate(groups):
   a=np.array([(float(d['time_s']),float(d[key]))for d in raw if d['mechanism']==kind and d['variant']==g])
   label=(['Closed reset','Open reset','Allegro']if j==1 else ['Direct','Gaussian','Corrected'])[i]
   ax.plot(*a.T,color=[amber,sky,teal][i],ls=['-','--','-'][i],lw=1.35,label=label)
  if not j:ax.set_yscale('symlog',linthresh=1);ax.set_yticks([0,1,10,100],['0','1','10','100'])
  ax.set_ylabel(unit);ax.set_xlabel('Time (s)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.24),ncol=3,fontsize=7.7,handlelength=1.15,columnspacing=.72,handletextpad=.36)
 save(f,4)
def fig5():
 f,(ax,b)=plt.subplots(1,2,figsize=(10.2,3.12),gridspec_kw=dict(width_ratios=[1.09,1]));f.subplots_adjust(wspace=.57)
 title(ax,'a    Cost and strict acceptance');clean(ax);v=rows('exp4_agent_ablation')
 for i,a in enumerate(v):
  x=float(a['mean_usd_per_episode']);y=float(a['strict_pass_rate'])*100
  col=[sky,sky,sky,amber,amber,teal][i]
  ax.scatter(x,y,s=43,c=col,zorder=4,marker=['o','o','o','^','^','s'][i])
  dx,dy=[(6,4),(6,-7),(-55,4),(-84,8),(-64,23),(-77,-17)][i]
  ax.annotate(['Medium','High','Max','Medium → Max','High → Max','Max + critic'][i],(x,y),xytext=(dx,dy),textcoords='offset points',color=col,fontsize=8.1,arrowprops=dict(arrowstyle='-',lw=.6,color=col)if i>2 else None)
 ax.set(xlim=(0,3.5),ylim=(0,78),xlabel='Metered USD per episode',ylabel='Strict pass (%)');ax.set_yticks(range(0,71,10))
 title(b,'b    Strict passes by family');clean(b,'x')
 z=rows('paired');families=['dexterous','precision','tabletop_rigid','internet_wild','bimanual','articulated','mobile_nav_manip','mobile_bimanual']
 for i,k in enumerate(families):
  a=[d for d in z if d['family']==k];p,q=[sum(int(d['strict_'+t])for d in a)for t in ['pre','post']]
  b.barh(i,q,color=teal,height=.57);b.barh(i,p,color='#9cb5c7',height=.57)
  b.text(q+.45,i,f'{q}/{len(a)}',fontsize=8.5,va='center')
 b.set_yticks(range(8),['Dexterous','Precision','Tabletop','Internet','Bimanual','Articulated','Mobile','Mobile dual']);b.set_xlim(0,23);b.set_xticks([0,5,10,15,20]);b.invert_yaxis();b.set_xlabel('Episodes   •   gray initial, green recovered')
 save(f,5)
def fig6():
 f=plt.figure(figsize=(10.2,3.03))
 a,b,c=[f.add_axes(r) for r in [(.07,.19,.20,.70),(.40,.19,.226,.70),(.73,.19,.26,.70)]]
 title(a,'a    Open loop');title(b,'b    Known XY shift');title(c,'c    Feedback policies')
 stress=rows('exp5_robustness')
 a.set_yticks(range(8),['Panda','iiwa','UR5e','Dual','Allegro','Mobile','M. dual','Pins'],fontsize=8.4);a.invert_yaxis()
 for i,r in enumerate(stress):
  x=float(r['pass_rate_pct']);a.barh(i,x,color=teal if x>=80 else amber,height=.55);a.text(x+2.5,i,f'{x:.0f}',fontsize=8,va='center')
 a.set_xlim(0,127);a.set_xticks([0,50,100]);a.set_xlabel('Task success (%)');clean(a,'x')
 d=rows('native_sensitivity_runs')
 for i,k in enumerate(dict.fromkeys(r['method']for r in d)):
  x=sorted(float(r['rms_error_mm'])for r in d if r['method']==k)
  b.step(x,np.arange(1,len(x)+1)/len(x)*100,where='post',color=[amber,teal][i],label=['Fixed joints','IK update'][i],lw=1.65)
 b.set(xscale='log',xlabel='Path RMS (mm)',ylabel='Cumulative share (%)',ylim=(0,104));clean(b)
 b.legend(frameon=False,loc='center',bbox_to_anchor=(.55,.34),fontsize=8)
 data=rows('exp5_policy')
 for i,k in enumerate(dict.fromkeys(r['embodiment']for r in data)):
  q=[r for r in data if r['embodiment']==k]
  name={'panda':'Pick','iiwa':'Rail','mobile_bimanual':'Carry','precision_panda':'Pins','dexterous_allegro':'Cup'}[k]
  c.plot(range(4),[float(z['mean_success_rate'])*100 for z in q],lw=1.45,marker=['o','s','^','D','x'][i],markersize=4,color=[teal,navy,sky,amber,'#96639d'][i],label=name)
 c.set_ylim(-4,105);c.set_ylabel('Task success (%)');c.set_xticks(range(4),['Direct','Plan','10×','25×'],fontsize=8.4);clean(c);c.legend(ncol=3,loc='upper center',bbox_to_anchor=(.47,-.10),fontsize=7.7,frameon=False,handlelength=1.2,columnspacing=.7,handletextpad=.4)
 save(f,6)
if __name__=='__main__':
 import sys
 for i in (map(int,sys.argv[1:])if len(sys.argv)>1 else range(1,7)):globals()['fig'+str(i)]()
