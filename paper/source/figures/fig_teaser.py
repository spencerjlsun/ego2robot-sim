"""Eight strict passes. Source and simulation are representative views of each clip."""
from common import (INK, NAVY, TEAL, ORANGE, SLATE, CARD, WHITE, EDGE, PNAVY, PTEAL,
                    EMB, FAM, RES, EXAMPLE, SHOW, load, rows, video_frame, photo)
from layout import Canvas

# Saved servo frame, optional alternate human interaction frame, and wide-view crop.
PAIRS = [
    ('hoyer_pick-03060', 0, None, (.235,.08,.745,.90)),
    ('v6_open_drawer', 41, None, (.075,.15,.965,1)),
    ('gridai_04-00720', 0, None, (.23,.08,.73,.90)),
    ('hoyer_tray-05640', 84, None, (.20,.09,.78,.88)),
    ('hoyer_reorient-04860', 171, 53, (.26,.08,.78,.90)),
    ('humyn_36258d50-01440', 421, None, (.24,.08,.72,.93)),
    ('gridai_05-01290', 85, None, (.24,.04,.78,.92)),
    ('galafinger_00-00630', 312, None, (.24,.1,.74,.94))]


def flow(cv, mid, top, bottom):
    cv.text(mid, .055, 'Ego2Robot-Agent', 8.3, 'bold', NAVY, 'center')
    w = 1.27
    x = mid-w/2
    ep = 'hoyer_pick-00156'
    ids = EXAMPLE['distilled_frame_indices']
    for k,i in enumerate(ids):
        cv.image(photo(video_frame(ep,i),1.25), x+.255*k,top+.04,.245,.196,radius=.013,lw=.4)
    cv.text(mid, top+.31, '5-frame flow strip · $0', 7, 'bold', INK, 'center')
    tail = top+.49
    h = .66
    for k,(lab, sub, col, tint) in enumerate([
            ('gpt-6.3-astra (max)', 'WorldSpec', NAVY, PNAVY),
            ('Selective 3D core', '+ real plate', TEAL, PTEAL),
            ('MuJoCo verifier', '+ critic', NAVY, PNAVY)]):
        y = bottom-h-(2-k)*.96
        cv.arrow((mid,tail+.018),(mid,y-.018),SLATE,.86,ms=6,conn='arc3,rad=.10')
        cv.box(x,y,w,h,tint,EDGE,r=.065)
        cy = y+.182
        def line(xs,ys):
            cv.line([mid+i*.01 for i in xs],[cy+i*.01 for i in ys],col,1.08)
        if k == 0:
            line([-6,-11,-6],[-6,0,6])
            line([6,11,6],[-6,0,6])
            line([-2,2],[9,-9])
        elif k == 1:
            line([-11,0,11,0,-11,-11,0,11,11],[-5,-11,-5,1,-5,6,12,6,-5])
            line([0,0],[1,12])
        else:
            line([-10,0,10,9,6,0,-6,-9,-10],[-8,-11,-8,3,8,12,8,3,-8])
            line([-5,-1,5],[-1,3,-4])
        for j,s in enumerate((lab,sub)):
            cv.text(mid,y+.328+j*.15,s,7.65 if not j else 7.3,'bold' if not j else 'normal',
                    col if not j else INK,'center',within=(x,y,w,h))
        tail = y+h


def metrics(cv, y):
    data = load(RES/'exp1_summary.json')
    s = data['overall']
    m = rows(RES/'manifest.csv')
    c = dict(total_episodes=len(m), decoded_frames=sum(int(r['frames']) for r in m),
             task_family_counts={r['task_family'] for r in m},
             source_dataset_counts={r['source_dataset'] for r in m})
    v = {r['variant']: float(r['mean_usd_per_episode']) for r in rows(RES/'exp4_agent_ablation.csv')}
    lo, hi = v['Single-Pass High (cached)'], v['Single-Pass Medium (cached)']
    physics = data['physics_predicate_only']['final']/s['episodes']
    families = {'mobile' if k.startswith('mobile_') else k for k in data['by_embodiment']}
    items = [
        (f"{c['total_episodes']} Clips · {c['decoded_frames']:,} Frames",
         f"{len(c['task_family_counts'])} families · {len(c['source_dataset_counts'])} datasets", INK),
        (f'{len(families)} Embodiment Families', 'Panda · iiwa · UR5e · Allegro · Mobile', NAVY),
        (f"{s['mean_background_preservation_ratio']:.1%} Real Pixels Kept", 'selective MuJoCo + real plate', TEAL),
        (f"+{100*s['repair_lift']:.1f} pp Critic Repair",
         f"{s['final_success_rate']:.1%} strict · {physics:.1%} physics", NAVY),
        (f"${s['mean_usd_per_episode']:.2f}/ep (all-max)", f'${lo:.2f}–${hi:.2f}/ep single-pass', ORANGE)]
    h = .44
    cv.rect(0,y,cv.w,h,CARD,'none')
    for yy in (y,y+h):
        cv.line([0,cv.w],[yy,yy],EDGE,.7)
    offsets = [0,1.54,3.23,4.72,6.13,cv.w]
    for k, (a,b,col) in enumerate(items):
        x,r = offsets[k:k+2]
        if k:
            cv.line([x,x],[y+.075,y+h-.075],EDGE)
        for j,t in enumerate((a,b)):
            cv.text((x+r)/2,y+.082+.162*j,t,7.65 if not j else 6.4,
                    'bold' if not j else 'normal',col if not j else SLATE,'center',within=(x,y,r-x,h))


def build():
    exp = {r['episode_id']: r for r in rows(RES/'exp1_full_135.csv')}
    cv = Canvas(7.6, 4.31)
    tw, th, gap, top = 1.456, .823, .046, .265
    side = 2*tw+gap
    for x,lab,col in [(0,'Human video',ORANGE),(cv.w-side,'Verified robot executions',NAVY)]:
        cv.text(x+.006,.045,lab,9.4,'bold',col)
    for k,(ep,i,src,zoom) in enumerate(PAIRS):
        row = exp[ep]
        assert row['final_task_success']=='True'
        r,c = divmod(k,2)
        x,y = .006+c*(tw+gap),top+r*(th+gap)
        src = src if src is not None else EXAMPLE['teaser'][ep]
        gamma = [.86,.81,.9,.88,.88,.63,.86,.62][k]
        cv.tile(video_frame(ep,src,px=840),FAM[row['task_family']],x,y,tw,th,gamma=gamma,size=5.9)
        label = EMB[row['embodiment']].replace('Dual Panda','Dual') if k==6 else EMB[row['embodiment']]
        cv.tile(SHOW/f'{ep}__ego_{i:05d}.webp',label,x+cv.w-2*.006-side,y,tw,th,
                SHOW/f'{ep}__wide_{i:05d}.webp',zoom=zoom,gamma=gamma,size=5.7,
                crop={1:(.47,.25,1,.78),2:(.17,.18,.94,.95),7:(.27,.0,1,.73)}.get(k))
    bottom = y+th
    flow(cv,cv.w/2,top,bottom)
    cv.arrow((2.93,.115),(3.13,.115),NAVY,1.0,ms=7)
    cv.arrow((4.46,.115),(cv.w-side-.03,.115),NAVY,1.0,ms=7)
    metrics(cv,bottom+.076)
    return cv
