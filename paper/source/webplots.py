"""Vector figures and website panels rebuilt directly from the evidence tables."""
import numpy as np,json,csv,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
def read(s):return json.loads((T/s).read_text())
def tab(s):return list(csv.DictReader((T/s).open()))
teal='#087b6d';rust='#cd542e';ink='#142f3d';gray='#566975';light='#dae3e0';mint='#c9e4da'
pl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.labelsize':8,'text.color':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':light,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.titleweight':'bold','axes.titlesize':9.5,'axes.titlepad':11,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'legend.fontsize':7.6,'legend.frameon':False,'pdf.fonttype':42})
def make(h=2.55):
 fig,(a,b)=pl.subplots(1,2,figsize=(7.52,h));fig.subplots_adjust(left=.082,right=.976,bottom=.205,top=.805,wspace=.33)
 for ax in a,b:
  ax.grid(axis='y',color=light,lw=.55);ax.set_axisbelow(True);ax.tick_params(length=0,pad=4)
 return fig,a,b
def save(fig,k):
 fig.savefig(WEB/f'plot{k}.png',dpi=230,bbox_inches='tight',pad_inches=.19)
 pl.close(fig)
def grouped(ax,names,values,labels,colors,maxy,fmt='%g'):
 ax.set_xlim(-.55,len(names)-.45);ax.set_ylim(0,maxy*1.28)
 ax.set_xticks(range(len(names)),names);width=.72/len(values)
 for i,ys in enumerate(values):
  x=np.arange(len(names))+width*(i-(len(values)-1)/2)
  rect=ax.bar(x,ys,width*.91,label=labels[i],color=colors[i],zorder=4)
  ax.bar_label(rect,padding=2,fontsize=7.1,fmt=fmt)
 ax.legend(ncol=len(values),loc='upper center',bbox_to_anchor=(.5,1.063),columnspacing=1.1,handlelength=1.15)
def label(ax,title,unit):
 ax.set_title(title,loc='left');ax.set_ylabel(unit,labelpad=3)
def plot1():
 f,a,b=make(2.7);z=read('scale/visual.json');rows=[x for x in tab('scale/points.csv')if x['eligible']=='True']
 a.axhline(.5,color=light,lw=.9,ls=':',zorder=1)
 for k,name,col in [('frozen_pct_diag','Fixed start',rust),('error_pct_diag','Replay',teal)]:
  d=np.sort([float(x[k])for x in rows]);med=np.median(d)
  a.plot(d,np.arange(1,len(d)+1)/len(d),color=col,lw=1.7,label=name,zorder=3)
  a.scatter(med,.5,c=col,s=18,zorder=5)
  if k=='error_pct_diag':
   a.annotate(f'{med:.2f}%',xy=(med,.5),xytext=(1.5,.81),color=col,fontsize=7.3,weight='bold',ha='left',va='center',
              arrowprops=dict(arrowstyle='-',color=col,lw=.8,shrinkA=2,shrinkB=2))
  else:
   a.text(med+1.3,.485,f'{med:.2f}%',color=col,fontsize=7.3,weight='bold',ha='left',va='center')
 a.set(xlim=(0,32),ylim=(0,1.04),xlabel='Image error (% of diagonal)');a.legend(loc='lower right');label(a,'A   Visible center error','Cumulative share')
 for j,(k,col)in enumerate([('Two objects',teal),('Loaded tray',rust),('Ego5','#3469a5')]):
  rr=[x for x in tab('scale/clips.csv')if x['group']==k]
  b.scatter([float(x['mean_fixed_pct'])for x in rr],[float(x['mean_pct'])for x in rr],s=17,edgecolors='white',linewidths=.4,c=col,label=k,zorder=5)
 b.plot([0,22],[0,22],'--',lw=.8,color=gray);b.set(xlim=(0,22),ylim=(0,22),xlabel='Fixed start (%)');b.legend(loc='upper left',handletextpad=.1);label(b,'B   One mean per replay','Replay (%)')
 save(f,1)
def plot2():
 f,a,b=make(2.6);z=read('transfer/summary.json');names=['panda','iiwa','ur5e','dexterous_allegro','iiwa_allegro']
 grouped(a,['Panda','iiwa','UR5e','Panda\nAllegro','iiwa\nAllegro'],[[z['fixed'][n][v]for n in names]for v in ('ik','passed')],['All-frame IK','Motion'],[mint,teal],64)
 a.set_yticks([0,16,32,48,64])
 label(a,'A   Fixed mounts and timing','Passes / 64');d=read('transfer/summary14.json')['motion_and_contact']['pooled'][1:];x=[round(1000*y['setback_m'])for y in d]
 b.plot(x,[r['task_and_motion']for r in d],marker='o',lw=1.7,color=teal,ms=4)
 b.set(xticks=x,ylim=(0,22),yticks=[0,5,10,15,20],xlabel='Mount setback (mm)');label(b,'B   Free-object transfer with iiwa','Strict passes / 21')
 for u,r in zip(x,d):b.text(u,r['task_and_motion']+.86,str(r['task_and_motion']),ha='center',fontsize=7.5)
 save(f,2)
def plot3():
 f,a,b=make(2.62);q=read('control/control_summary.json')['exp3_mechanisms']['outcomes']
 grouped(a,['Direct','Smoothed','Constrained'],[[r[key]for r in q]for key in ('task_pass','motion_task_pass')],['Task','Task + motion'],[mint,teal],7);label(a,'A   Mechanism controls','Passes / 7');a.set_yticks([0,2,4,6])
 g=read('control/grip_summary.json')['overall']
 grouped(b,['Median','95th percentile'],[[round(g[x+'_'+metric+'_mm'],2)for x in ('median','p95')]for metric in ('drift','lag1')],['Aligned','One frame late'],[teal,rust],12,'%.2f')
 label(b,'B   Object-relative grasp','Position residual (mm)');save(f,3)
def plot4():
 f,a,b=make(2.6);rows=tab('inference/policies.csv');v=[rows[i]for i in [0,1,2,5]];nm=['Medium','High','Max','Max + fit']
 grouped(a,nm,[[int(x['task'])for x in v],[int(x['strict'])for x in v]],['Task','Strict'],[mint,teal],35);a.set_yticks([0,10,20,30,35]);label(a,'A   Matched programs','Passes / 35')
 grouped(b,nm,[[round(float(x['usd_each'])*100,2)for x in v]],['Generation cost'],[rust],5.2,'%.2f');label(b,'B   Cost per program','US cents');save(f,4)
def plot5():
 f,a,b=make(2.62);r=tab('robust/exp5_robustness.csv')[1:5]
 grouped(a,['Packing','Bottle','Tray','Ego5'],[[round(100*int(x[y])/int(x['trials']),1)for x in r]for y in ('task','strict')],['Task','Strict'],[mint,teal],100,'%.1f');a.set_yticks([0,25,50,75,100]);label(a,'A   Perturbed dynamics','Pass rate (%)')
 r=tab('robust/stress_paired.csv');grouped(b,['Task','Strict','Contact'],[[int(x[y])for x in r]for y in ('fixed','shifted')],['Fixed','Recentered'],[rust,teal],145);b.set_yticks([0,35,70,105,145]);label(b,'B   Paired initial translations','Passes / 145');save(f,5)

def website_plots(tables,destination):
 global T,WEB
 T,WEB=tables,destination
 for fn in (plot1,plot2,plot3,plot4,plot5):fn()
