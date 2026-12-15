"""Figure 2. Real inputs, one worked reconstruction, synchronized outputs."""
from common import (INK, NAVY, TEAL, ORANGE, SLATE, WHITE, EDGE, PNAVY, PTEAL,
                    RES, CHECKS, SHOW, load, rows, photo, video_frame, np)
from layout import Canvas
from arch_flow import pipeline

EP = 'hoyer_pick-00156'
W, H = 8.68, 5.10
TOP, BOTTOM = .335, 5.06
SIDE, LEFT, RIGHT = 1.49, 1.68, 6.94


def inputs(cv):
    jitter = np.mean([float(r['jitter_px_rms']) for r in rows(CHECKS/'episode_metrics.csv')])
    cases = [('humyn_36258d50-01440',100,'Head-motion jitter',f'{jitter:.2f} px mean RMS',.68,None),
             (EP,65,'Hand / forearm occlusion','Contact hidden by hands',.88,(.2,.14,.91,1)),
             ('smartdeer_01-00000',63,'Human-only kinematics','Wrist twist, finger hook',.52,(.15,.28,.62,.94))]
    for i,(ep,f,title,note,gamma,crop) in enumerate(cases):
        y = TOP+1.62*i
        cv.image(photo(video_frame(ep,f,px=820), SIDE/1.09,crop,gamma),.01,y,SIDE,1.09)
        cv.text(.015,y+1.16,title,7.55,'bold')
        cv.text(.015,y+1.326,note,7,color=SLATE)


def outputs(cv):
    x = W-SIDE-.01
    for k,(mode,label) in enumerate([('ego','Ego MP4'),('wide','Wide MP4')]):
        y = TOP+k*1.01
        cv.tile(SHOW/f'{EP}__{mode}_00108.webp',label,x,y,SIDE,.948,size=6.25)
    y = 2.42
    cv.box(x,y,SIDE,1.28,PNAVY,EDGE)
    cv.text(x+.082,y+.10,'Synchronized streams',7.85,'bold',NAVY)
    for k,t in enumerate(['6D EEF pose','Joint qpos','Grip / 16-DoF fingers','Contact & load']):
        cy = y+.423+k*.22
        cv.text(x+.28,cy,t,7.1,va='center')
        def line(*points):
            cv.line([x+.16+i*.01 for i,j in points],[cy+j*.01 for i,j in points],NAVY,1)
        if k==0:
            line((0,-6),(0,1),(6,4))
            line((0,1),(-5,5))
        elif k==1:
            line((-6,4),(-2,-4),(4,2),(6,-4))
        elif k==2:
            line((-5,-5),(-5,3),(5,3),(5,-5))
            line((0,3),(0,6))
        else:
            line((-7,1),(-3,1),(-1,-6),(2,5),(4,1),(7,1))
    pol = {int(r['training_episodes_count']):float(r['mean_success_rate'])
           for r in rows(RES/'exp5_policy.csv') if r['task_family']=='precision' and 'Astra' in r['regime']}
    y = 3.79
    cv.box(x,y,SIDE,BOTTOM-y,PTEAL,EDGE)
    cv.text(x+.09,y+.096,'Code-World\nDigital Cousins',8.6,'bold',TEAL,linespacing=1.12)
    cv.text(x+.09,y+.47,'10× / 25× verified variants',7.2)
    cv.line([x+.09,x+SIDE-.09],[y+.70]*2,EDGE)
    cv.text(x+.09,y+.79,'Precision BC  ·  1× → 25×',6.9,'bold',SLATE)
    cv.text(x+.09,y+.97,f'{pol[1]:.1%} → {pol[25]:.1%}',10.6,'bold',TEAL)


def build():
    cv = Canvas(W,H)
    for x,t,c in [(.01,'Ego & wild inputs',ORANGE),(LEFT,'Ego2Robot-Agent',NAVY),
                  (W-SIDE-.01,'Robot outputs',NAVY)]:
        cv.text(x,.024,t,10.2,'bold',c)
    cv.text(RIGHT,.053,'Prompt-cached reasoning  /  MuJoCo physics',7.65,'bold',SLATE,'right')
    inputs(cv)
    outputs(cv)
    pipeline(cv,LEFT,RIGHT,TOP,EP,BOTTOM)
    cv.arrow((1.524,.93),(LEFT-.014,.93),ORANGE,1,ms=6)
    cv.arrow((RIGHT+.012,4.83),(W-SIDE-.028,4.83),TEAL,1,ms=7)
    return cv
