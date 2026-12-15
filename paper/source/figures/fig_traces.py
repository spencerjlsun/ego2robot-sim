"""Figure 4: Exp 3 physics traces (41,600 samples) and the multi-mechanism correction summary."""
import collections

import numpy as np

from common import INK, NAVY, TEAL, ORANGE, SLATE, MID, GRID, WHITE, RES, rows, num, truth

VAR = {'direct_1to1': ('Direct 1:1', ORANGE, '-'), 'gaussian_smooth': ('Gaussian smooth', SLATE, (0, (3, 1.6))),
       'astra_corrected': ('Astra corrected', TEAL, '-')}
CAP = {'closed_reset': ('Closed jaw', SLATE, (0, (3, 1.6))),
       'open_reset': ('Open jaw', NAVY, '-'),
       'tripod_twist': ('Allegro', TEAL, '-')}


def traces():
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows(RES/'exp3_traces.csv'):
        d = g[(r['mechanism'], r['variant'])]
        for k, v in r.items():
            if k not in ('mechanism', 'variant', 'episode_id', 'embodiment'):
                d[k].append(num(v))
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in g.items()}


from common import plot_at, heading, CARD, SECONDARY


def build():
    import matplotlib.pyplot as plt
    T = traces()
    C = {(r['mechanism'],r['variant']):r for r in rows(RES/'exp3_correction.csv')}
    fig = plt.figure(figsize=(8.46,3.64))
    def panel(x,y,w,h,label,limit):
        ax = plot_at(fig,x,y,w,h)
        ax.grid()
        ax.set_ylabel(label,fontsize=7.1)
        ax.set_ylim(*limit)
        return ax

    def series(ax,mechanism,field,scale=1,shade=None):
        variants = CAP if mechanism=='cap' else VAR
        for v,(lab,col,ls) in variants.items():
            d = T[mechanism,v]
            x,y = d['time_s'],d[field]*scale
            ax.plot(x,y,color=col,ls=ls,label=lab,lw=1.27 if v!='gaussian_smooth' else 1,zorder=3)
            if v==shade:
                ax.fill_between(x,0,y,color=col,alpha=.085)
        ax.set_xlim(0,{'cap':17.6,'mobile_tray':6,'insertion':4.6}[mechanism])

    def note(ax,x,y,t,col=TEAL,ha='left'):
        ax.text(x,y,t,fontsize=6.8,ha=ha,va='center',color=col,weight='bold',zorder=5)

    for i,(mech,title) in enumerate([('insertion','Dual-pin insertion'),('cap','Threaded cap unscrewing'),
                                     ('mobile_tray','Mobile bimanual tray')]):
        hz = next(float(r['hz']) for (m,v),r in C.items() if m==mech)
        heading(fig,[.018,2.957,5.645][i],'abc'[i],f'{title}  ·  {hz:g} Hz',8.47)

    # Show the approach near the rim at high resolution and explicitly state the initial depth.
    a = panel(.45,.474,2.35,1.285,'Tip depth below rim (mm)',(-64,38))
    series(a,'insertion','insertion_depth_mm')
    a.tick_params(labelbottom=False)
    a.set_yticks([-60,-40,-20,0,20])
    a.legend(loc='lower left',bbox_to_anchor=(-.20,1.038),ncol=3,fontsize=6.68,
             columnspacing=1.05,handlelength=1.35,handletextpad=.42,borderaxespad=0)
    a.axhline(7.5,color=TEAL,lw=.72,ls=':')
    a.annotate('7.5 mm seat min',xy=(.69,7.5),xytext=(.22,26),fontsize=6.7,
               weight='bold',color=TEAL,arrowprops=dict(arrowstyle='-',color=TEAL,lw=.7))
    direct,smooth,astra = [C['insertion',k] for k in VAR]
    note(a,4.47,-32,f"Seated  {float(astra['engaged_depth_mm']):.2f} mm",ha='right')
    start = T['insertion','direct_1to1']['insertion_depth_mm'][0]
    a.text(4.47,-56,f'Rim detail  ·  start at {start:.0f} mm',color=SLATE,fontsize=6.48,ha='right')
    f = panel(.45,1.986,2.35,1.18,'Rim load (N)',(-24,477))
    series(f,'insertion','rim_load_N',shade='direct_1to1')
    f.set_xlabel('Time (s)')
    f.set_yticks([0,100,200,300,400])
    for j,(r,col,name) in enumerate([(direct,ORANGE,'Direct'),(smooth,SLATE,'Gaussian')]):
        note(f,1.48,422-72*j,f"{name} peak  {float(r['peak_rim_load_N']):.1f} N",col)
    d = T['insertion','direct_1to1']
    idx = d['rim_load_N'].argmax()
    f.plot([d['time_s'][idx],1.36],[d['rim_load_N'][idx],422],color=ORANGE,lw=.7)
    note(f,2.47,66,f"Astra  {float(astra['peak_rim_load_N']):.1f} N",ha='center')
    for ax in (a,f):
        ax.set_xticks(range(5))

    b = panel(3.367,.304,2.09,2.862,'Cap rotation (°)',(-15,385))
    series(b,'cap','rotation_deg',shade='tripod_twist')
    b.set_yticks([0,60,120,180,240,300,360])
    b.set_xlabel('Time (s)')
    b.legend(loc='upper left',fontsize=6.59,borderaxespad=.28,handletextpad=.4,
             handlelength=1.29,labelspacing=.65)
    for j,(v,(_,col,_)) in enumerate(CAP.items()):
        r = C['cap',v]
        d = T['cap',v]
        x,y = d['time_s'][-1],d['rotation_deg'][-1]
        b.plot(x,y,'o',color=col,ms=3.4,zorder=4)
        text = f"{float(r['rotation_deg']):.1f}° · {r['wrist_reset_count']} resets"
        if j==2:
            note(b,17.33,318,'Tripod twist',col,'right')
            note(b,17.33,296,text,col,'right')
        elif j==1:
            note(b,17.33,172,text,col,'right')
        else:
            b.text(17.33,73.5,text,fontsize=6.45,ha='right',va='center',color=col,weight='bold',
                   zorder=5,bbox=dict(fc=WHITE,ec='none',pad=.55,alpha=.92))
    b.set_xticks([0,4,8,12,16])
    d,r = C['mobile_tray','direct_1to1'],C['mobile_tray','astra_corrected']
    t = panel(6.14,.484,2.254,.599,'Tilt (°)',(-.26,5.86))
    series(t,'mobile_tray','tray_tilt_deg',shade='direct_1to1')
    t.tick_params(labelbottom=False)
    t.set_yticks([0,2,4])
    t.axhline(5,color=SLATE,ls=':',lw=.6)
    note(t,.5,1.19,f"Peak tilt   {float(d['max_tray_tilt_deg']):.2f}° → {float(r['max_tray_tilt_deg']):.3f}°",ha='center')
    t.texts[-1].set_transform(t.transAxes)
    c = panel(6.14,1.431,2.254,.634,'Gap (mm)',(-74,1040))
    series(c,'mobile_tray','obstacle_clearance_m',1000,shade='astra_corrected')
    c.set_yticks([0,500,1000])
    c.set_xlabel('Time (s)',labelpad=1)
    pairs = []
    for key,scale,unit in [('min_obstacle_clearance_m',1000,' mm'),('bilateral_support_fraction',100,'%')]:
        pairs.append(' → '.join(f'{float(q[key])*scale:.1f}{unit}' for q in (d,r)))
    note(c,.5,1.19,'Min gap   '+pairs[0],ha='center')
    c.texts[-1].set_transform(c.transAxes)
    note(c,.145,175,'Support  '+pairs[1])
    summary(plot_at(fig,6.14,2.63,2.254,.612),C)
    return fig


def summary(ax,C):
    metrics = [('drawer','Drawer','peak_off_axis_load_N'),('oven_door','Oven*','peak_off_axis_load_N'),
               ('board_wipe','Wipe','max_normal_tilt_error_deg'),('bore_polish','Polish','max_normal_tilt_error_deg'),
               ('mobile_tray','Tray','max_tray_tilt_deg')]
    for k,(mech,lab,col) in enumerate(metrics):
        for j,v in enumerate(['gaussian_smooth','astra_corrected']):
            r = C[mech,v]
            ratio = float(r[col])/float(C[mech,'direct_1to1'][col])
            x = k+(j-.5)*.367
            ax.bar(x,ratio,.339,color=VAR[v][1],zorder=3,label=VAR[v][0] if not k else None)
            ok = truth(r['task_success'])
            ax.text(x,ratio*1.2,'✓' if ok else '×',ha='center',va='bottom',family='DejaVu Sans',
                    fontsize=6.1,color=TEAL if ok else ORANGE,weight='bold')
    ax.set_yscale('log')
    ax.set_ylim(1e-4,30)
    ax.set_yticks([1e-4,1e-2,1],['10⁻⁴','10⁻²','1'],family='DejaVu Sans',fontsize=6.05)
    ax.minorticks_off()
    ax.grid(axis='y')
    ax.axhline(1,color=ORANGE,lw=.6,zorder=2)
    ax.set_xticks(range(5),[m[1] for m in metrics],fontsize=6.32)
    ax.set_ylabel('Error / direct',fontsize=6.94)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=2,fontsize=6.66,
              handlelength=1,columnspacing=1,handletextpad=.45,borderaxespad=0)
    ax.text(.5,-.34,'* Oven proxy    ✓ Pass    × Fail',family='DejaVu Sans',ha='center',
            fontsize=5.91,color=SLATE,transform=ax.transAxes,va='top')
