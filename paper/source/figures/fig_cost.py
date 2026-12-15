"""Figure 5: Exp 4 accuracy-cost frontier, token composition / frame cost, and Exp 1 per-family lift."""
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

from common import (INK, NAVY, TEAL, ORANGE, SLATE, MID, GRID, WHITE, FAM, FAM_ORDER, RES,
                    load, rows, exp1_physics)

SHORT = {'Single-Pass Medium (cached)': 'Medium',
         'Single-Pass High (cached)': 'High',
         'Single-Pass Max (cached, no critic)': 'Max (no critic)',
         'Adaptive Router (Medium -> Max Critic on failure)': 'Med→Max',
         'Adaptive Router (High -> Max Critic on failure)': 'High→Max',
         'Ego2Robot-Agent Full (All-Max + Prompt Cache + Critic)': 'All-Max+Critic'}
from matplotlib.lines import Line2D
from common import CARD, EDGE, SECONDARY, heading, plot_at
W,H = 9.92,3.22
TOP,HEIGHT = .645,2.168


def frontier(fig,V):
    left = plot_at(fig,.438,TOP,.644,HEIGHT)
    right = plot_at(fig,1.21,TOP,1.978,HEIGHT)
    left.set_xlim(.175,.35)
    right.set_xlim(2.405,3.382)
    left.set_xticks([.2,.3])
    right.set_xticks([2.5,2.75,3,3.25],['2.5','2.75','3','3.25'])
    left.set_ylabel(f"Success on {V[0]['episodes']} episodes (%)",fontsize=7.4)
    for ax in (left,right):
        ax.set_ylim(0,102)
        ax.set_yticks([0,20,40,60,80,100])
        ax.grid()
    right.spines['left'].set_visible(False)
    right.tick_params(axis='y',labelleft=False)
    for x in [1.115,1.168]:
        fig.add_artist(Line2D([(x-.021)/W,(x+.021)/W],
                              [(H-TOP-HEIGHT-.045)/H,(H-TOP-HEIGHT+.045)/H],
                              color=SECONDARY,lw=.94,transform=fig.transFigure))
    fig.text(1.81/W,.082/H,'USD per episode',ha='center',fontsize=7.5,color=SECONDARY)

    # Text coordinates in inches and success %, anchored to the nearest series.
    anchors = [(.895,60,'center'),(.575,28,'left'),(1.84,70,'center'),
               (2.183,91,'center'),(3.157,99,'right'),(2.86,16,'center')]
    pts = []
    for r,(tx,ty,align) in zip(V,anchors):
        cost = float(r['mean_usd_per_episode'])
        ax = left if cost<1 else right
        s,p = [100*float(r[f]) for f in ('strict_pass_rate','physics_success_rate')]
        ax.plot([cost,cost],[s,p],color=EDGE,lw=1.45,zorder=1.8)
        ax.plot(cost,p,'s',ms=5.3,mfc=WHITE,mec=TEAL,mew=1.28,zorder=5)
        ax.plot(cost,s,'o',ms=6,mfc=NAVY,mec=WHITE,mew=.65,zorder=5)
        if r['variant'].startswith('Single-Pass High'):
            tx,ty,align=.567,14,'center'
        ax.annotate(SHORT[r['variant']],xy=(cost,p if ty>p else s),
                    xytext=(tx/W,1-(TOP+HEIGHT*(1-ty/102))/H),textcoords=fig.transFigure,
                    ha=align,va='center',fontsize=6.99,weight='bold',zorder=6,
                    bbox=dict(fc=WHITE,ec='none',pad=.48),
                    arrowprops=dict(arrowstyle='-',color=SLATE,lw=.75,shrinkB=3.8,shrinkA=.9))
        pts.append((cost,s,ax))
    best = -1
    for x,y,ax in sorted(pts):
        if y<=best:
            continue
        if best>=0:
            fig.add_artist(ConnectionPatch((prev,best),(x,y),'data','data',axesA=last,axesB=ax,
                           color=NAVY,lw=1.05,ls=(0,(3,2)),shrinkA=4,shrinkB=4))
        best,prev,last=y,x,ax
    handles = [Line2D([],[],marker='o',color=NAVY,lw=0,ms=5.6),
               Line2D([],[],marker='s',color=TEAL,lw=0,ms=5,mfc=WHITE,mew=1.1),
               Line2D([],[],ls='--',color=NAVY)]
    left.legend(handles,['Strict pass','Physics success','Pareto front'],loc='upper left',
                ncol=3,bbox_to_anchor=(.016/W,1-.278/H),bbox_transform=fig.transFigure,
                borderaxespad=0,handlelength=1.42,handletextpad=.43,columnspacing=1.05,fontsize=7.3)


def tokens(fig,V):
    bar = plot_at(fig,4.192,TOP,1.253,HEIGHT)
    cost = plot_at(fig,5.59,TOP,.914,HEIGHT)
    for k,r in enumerate(V):
        start = 0
        for token,label,col in [('uncached','Uncached in',NAVY),('cached','Cached in',TEAL),('output','Output',ORANGE)]:
            n = float(r[f'mean_{token}_tokens'])/1000
            bar.barh(k,n,.53,left=start,color=col,label=label if not k else None)
            start += n
        bar.text(start+3,k,f'{start:.1f}k',fontsize=6.6,va='center',weight='bold')
        one,ten = [float(r[f'usd_per_1k_frames_{m}x']) for m in (1,10)]
        cost.plot([ten,one],[k,k],color=MID,lw=1.1)
        for val,face,col,lab in [(ten,ORANGE,ORANGE,'10×'),(one,WHITE,SLATE,'1×')]:
            cost.plot(val,k,'o',mfc=face,mec=col,ms=4.8,mew=1.08)
            if not k:
                cost.text(val,-.235,lab,color=col,weight='bold',ha='center',fontsize=7)
    bar.set_yticks(range(6),[SHORT[r['variant']] for r in V],fontsize=6.89)
    bar.set_xlim(0,162)
    bar.set_xticks([0,50,100,150])
    bar.set_xlabel('Tokens / episode (k)',fontsize=7.29)
    bar.legend(loc='upper center',bbox_to_anchor=(4.966/W,1-.278/H),bbox_transform=fig.transFigure,
               ncol=3,borderaxespad=0,handlelength=1.16,handletextpad=.47,columnspacing=1.06,fontsize=7.3)
    cost.set_xscale('log')
    cost.set_xlim(.035,15)
    cost.minorticks_off()
    cost.set_xticks([.05,.1,1,10],['0.05','0.1','1','10'],fontsize=6.09)
    cost.get_xticklabels()[0].set_ha('right')
    cost.get_xticklabels()[1].set_ha('left')
    cost.set_yticks([])
    cost.set_xlabel('USD / 1k frames',fontsize=7.29)
    for ax in [bar,cost]:
        ax.set_ylim(5.5,-.6)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)


def lift(fig):
    ax = plot_at(fig,7.735,TOP,1.707,HEIGHT)
    phys = exp1_physics()
    by = load(RES/'exp1_summary.json')['by_task_family']
    labels = []
    data = rows(RES/'exp1_full_135.csv')
    for k,f in enumerate(FAM_ORDER):
        group = [phys[r['episode_id']] for r in data if r['task_family']==f]
        labels.append(f'{FAM[f]} ({len(group)})')
        if k%2==0:
            ax.axhspan(k-.5,k+.5,xmin=-.575,xmax=1.272,color=CARD,clip_on=False,zorder=0)
        pi,pf = [100*sum(v)/len(v) for v in zip(*group)]
        si,sf = [100*by[f][q+'_success_rate'] for q in ['initial','final']]
        for a,b,dy,col in [(pi,pf,-.156,TEAL),(si,sf,.156,NAVY)]:
            ax.plot([a,b],[k+dy]*2,lw=1.32,color=col)
            ax.plot(a,k+dy,'o',ms=4.55,mfc=WHITE,mec=col,mew=1.05)
            ax.plot(b,k+dy,'o',ms=4.24,mfc=col,mec=col,mew=.5)
        ax.text(118,k,f"${by[f]['mean_usd_per_episode']:.2f}",color=SECONDARY,fontsize=7.09,
                weight='bold',va='center',ha='center',clip_on=False)
        if f in ['dexterous','precision']:
            ax.text(81 if f=='dexterous' else 19,k+.15,f'+{sf-si:.1f} pp',
                    fontsize=6.74,weight='bold',color=NAVY,va='center',ha='center')
    ax.set_yticks(range(8),labels,fontsize=6.95)
    ax.set(xlim=(-3,103),ylim=(7.5,-.5))
    ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel('Success rate (%)',fontsize=7.3)
    ax.grid(axis='x')
    ax.spines['left'].set_visible(False)
    ax.text(118,-.725,'USD/ep',ha='center',weight='bold',fontsize=6.9,color=SLATE)
    handles = [Line2D([],[],marker='o',color=SECONDARY,mfc=c,lw=0,ms=4.55) for c in [WHITE,SECONDARY]]
    handles += [Line2D([],[],lw=1.8,color=c) for c in [TEAL,NAVY]]
    ax.legend(handles,['Initial','Final','Physics','Strict'],loc='upper left',
              bbox_to_anchor=(6.73/W,1-.278/H),bbox_transform=fig.transFigure,
              borderaxespad=0,ncol=4,columnspacing=.78,handletextpad=.37,handlelength=1.2,fontsize=7.3)


def build():
    V = rows(RES/'exp4_agent_ablation.csv')
    fig = plt.figure(figsize=(W,H))
    heading(fig,.014,'a','Accuracy–cost Pareto frontier',8.91)
    heading(fig,3.367,'b','Tokens and amortized cost',8.91)
    n = load(RES/'exp1_summary.json')['overall']['episodes']
    heading(fig,6.74,'c',f'Exp. 1 critic lift  ·  {n} episodes',8.91)
    frontier(fig,V)
    tokens(fig,V)
    lift(fig)
    return fig
