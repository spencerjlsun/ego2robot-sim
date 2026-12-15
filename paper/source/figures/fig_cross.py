"""Five source-specific comparison strips and two independently scaled summaries."""
from common import (INK, NAVY, TEAL, SLATE, WHITE, GRID, MID, CARD, PTEAL, EMB, RES,
                    STILLS, EXAMPLE, rows, truth, video_frame, plot_at)
from layout import Canvas

SHORT = dict(EMB, iiwa='iiwa14', mobile_bimanual='Ridgeback + Dual', mobile_panda='Ridgeback + Panda')
W = 8.0


def label(cv,x,y,letter,title):
    if letter:
        cv.text(x,y,f'({letter})',8.35,'bold',NAVY)
        x += .204
    cv.text(x,y,title,8.35,'bold')


def build():
    cv = Canvas(W,4.98)
    exp = {(r['episode_id'],r['target_embodiment']):r for r in rows(RES/'exp2_cross_embodiment.csv')}
    plates = EXAMPLE['comparison']
    ref = {r['episode_id']:r for r in rows(RES/'exp1_full_135.csv')}
    def strip(x,y,w,h,letter,title,ep,robots):
        label(cv,x,y,letter,title)
        y += .193
        tw = (w-.039*len(robots))/(1+len(robots))
        frame = plates[ep]
        mobile = ep.startswith('humyn_36')
        terminal = ep.startswith('humyn_terminal')
        gamma = .67 if mobile else .86
        cv.tile(video_frame(ep,frame,px=800),'Human source',x,y,tw,h,gamma=gamma,size=5.55)
        for j,robot in enumerate(robots):
            base = STILLS/f'{ep}__{robot}__'
            name = SHORT[robot]
            if (ep,robot) in exp:
                r = exp[ep,robot]
                assert truth(r['task_success'])
                if 'adapter' in r['note']:
                    name = 'Panda + adapter'
            else:
                assert ref[ep]['embodiment']==robot and truth(ref[ep]['final_task_success'])
                name += ' *'
            crop, zoom = None,(.23,.09,.78,.93)
            if terminal:
                crop,zoom = (.30,.0,.96,.76),(.212,.09,.732,.97)
            elif ep.startswith('v6'):
                crop,zoom = (.44,.23,1,.79),(.06,.16,.98,1)
            elif mobile:
                zoom = (.24,.065,.75,.88)
            elif ep.startswith('hoyer_reorient'):
                crop = (.08,.12,.98,1)
            cv.tile(base.with_name(base.name+'ego.webp'),name,x+(j+1)*(tw+.039),y,tw,h,
                    base.with_name(base.name+'wide.webp'),crop,zoom,.398 if terminal else .346,gamma,5.55)
    strip(.01,.026,7.98,.805,'a','Cup reorientation  ·  Group A','hoyer_reorient-00180',
          ['panda','iiwa','ur5e','dexterous_allegro'])
    strip(.01,1.119,4.444,.66,'b','Drawer opening','v6_open_drawer',['panda','iiwa','ur5e'])
    strip(4.641,1.119,3.349,.66,None,'Dual-pin insertion','humyn_terminal-00150',['precision_panda','panda'])
    cv.text(7.986,1.14,'* Exp. 1 reference',6.55,color=SLATE,ha='right')
    strip(.01,2.069,3.897,.711,'c','Tray transfer  ·  Group B','hoyer_tray-00540',['dual_panda','mobile_bimanual'])
    strip(4.093,2.069,3.897,.711,None,'Dining-room collection  ·  Group B','humyn_36258d50-01440',
          ['mobile_panda','mobile_bimanual'])
    summary(cv,3.112,exp)
    return cv


def summary(cv,y,exp):
    label(cv,.01,y,'d','MuJoCo task pass rate by target')
    label(cv,5.415,y,'e','Cap rotation  ·  unscored supplement')
    groups = {}
    for row in exp.values():
        stats = groups.setdefault(row['target_embodiment'], dict(group=row['group'], n=0))
        assert row['group'] == stats['group']
        stats['n'] += 1
    ax = plot_at(cv.fig,.316,y+.401,4.89,1.093)
    for key,lo,hi,col,tint in [('A',-.5,3.5,NAVY,CARD),('B',3.5,6.5,TEAL,PTEAL)]:
        n = next(r['n'] for r in groups.values() if r['group']==key)
        ax.axvspan(lo,hi,color=tint,zorder=0)
        ax.text((lo+hi)/2,124,f'Group {key}  (n = {n})',ha='center',va='center',
                color=col,fontsize=7.15,weight='bold')
    order = ['panda','iiwa','ur5e','dexterous_allegro','dual_panda','mobile_panda','mobile_bimanual']
    for k,robot in enumerate(order):
        g = groups[robot]
        trials = [truth(r['task_success']) for (ep,t),r in exp.items() if t==robot]
        n,ok = len(trials),sum(trials)
        assert n == g['n']
        v = 100*ok/n
        color = NAVY if g['group']=='A' else TEAL
        ax.bar(k,v,.60,color=color,zorder=2)
        ax.text(k,v+3,f'{ok}/{n} · {v:g}%',ha='center',va='bottom',weight='bold',color=color,fontsize=6.22)
    ax.set(xlim=(-.5,6.5),ylim=(0,115))
    ax.set_yticks([0,25,50,75,100],['0','25','50','75','100%'])
    ax.set_xticks(range(7),[SHORT[r].replace(' + ',' +\n') for r in order],fontsize=6.45)
    ax.grid(axis='y')
    ax.spines['left'].set_visible(False)
    cap = rows(RES/'exp2_cap_supplement.csv')
    bx = plot_at(cv.fig,6.23,y+.401,1.737,1.093)
    for k,r in enumerate(cap):
        v = float(r['rotation_deg'])
        ok = truth(r['task_success'])
        bx.barh(k,v,.58,color=TEAL if ok else MID,zorder=2)
        bx.text(v+9,k,f'{v:.1f}°',va='center',fontsize=6.8,weight='bold',color=TEAL if ok else INK)
    bx.set_yticks(range(4),[SHORT[r['target_embodiment']] for r in cap],fontsize=6.75)
    bx.set(xlim=(0,432),ylim=(3.51,-.51))
    bx.set_xticks([0,120,240,360],['0°','120°','240°','360°'])
    bx.grid(axis='x')
    bx.text(.5,1.079,'Final angle  ·  teal indicates pass',color=SLATE,transform=bx.transAxes,
            ha='center',va='center',fontsize=6.95)
