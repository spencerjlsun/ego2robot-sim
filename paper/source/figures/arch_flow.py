"""Vector gesture pairs and verifier feedback."""
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path
from common import TEAL, NAVY, ORANGE, SLATE, EDGE, PORANGE, RES, load
from arch_parts import stage, top, reconstruction


def icons(cv,x,y,k):
    """Left gesture in human coordinates and right robot primitive."""
    for robot in (False,True):
        cx = x+(.292 if robot else -.292)
        col = NAVY if robot else ORANGE
        def draw(*points):
            cv.line([cx+i*.01 for i,j in points],[y+j*.01 for i,j in points],col,1.08)
        def dot(i,j,r):
            cv.ax.add_patch(Circle((cx+i*.01,y+j*.01),r*.01,ec=col,fc='white',lw=.96,zorder=5))
        if k==0:
            cv.line([cx-.058,cx-.058,cx+.058,cx+.058],[y,y+.09,y+.09,y],SLATE,.86)
            if robot:
                draw((-10,5),(-10,-6),(10,-6),(10,5))
                draw((0,-6),(0,-10))
            else:
                draw((-12,-7),(-6,-7),(-3,-4),(-3,4))
                draw((-12,-3),(-8,-3),(-8,4))
        elif k==1:
            if robot:
                dot(-4,1,5)
                for a,b in [(0,-8),(-8,4),(8,4)]:
                    draw((-4+a,1+b),(-4+a*1.34,1+b*1.34))
                draw((9,5),(9,-5),(17,-5),(17,5))
            else:
                draw((-4,8),(-4,0),(0,-4),(4,0),(4,8))
                cv.arrow((cx-.106,y+.02),(cx+.11,y+.02),col,1,ms=5,conn='arc3,rad=.98')
        elif k==2:
            if robot:
                draw((-12,6),(12,6),(12,1),(-12,1),(-12,6))
                draw((-5,0),(-1,-9),(9,-4))
                dot(-1,-9,2)
                for a in (-8,8):
                    dot(a,9,1.8)
            else:
                dot(2,-9,2)
                draw((12,-5),(1,-5),(-3,2),(-11,9))
                draw((-3,2),(4,5),(5,10))
        elif robot:
            draw((-13,-6),(-13,7),(13,7),(13,-6))
            cv.arrow((cx-.09,y-.03),(cx+.09,y-.03),col,1,ms=5)
        else:
            draw((-12,-6),(-12,7),(12,7))
            draw((-7,0),(-3,-5),(2,1),(6,-6),(13,-2))
    cv.arrow((x-.089,y),(x+.092,y),SLATE,.85,ms=5)


def adaptation(cv,x,y,w,h):
    stage(cv,x,y,w,h,4,'Embodiment-aware non-1:1 adaptation')
    cv.line([x+w/2]*2,[y+.36,y+h-.1],EDGE)
    cv.line([x+.1,x+w-.1],[y+.992]*2,EDGE)
    for k,(human,robot) in enumerate([
        ('Finger rim hook','Opposing rim grasp'),('Human wrist twist','Allegro tripod gait /\nopen-jaw reset'),
        ('Walk while reaching','Holonomic base–arm\nsplit'),('Free-hand brace + jittery wipe','Fixture brace +\nmin-jerk sweep')]):
        cx,cy=x+w*(.25+.5*(k%2)),y+.48+.651*(k//2)
        icons(cv,cx,cy,k)
        cv.text(cx,cy+.165,human,6.74,color=SLATE,ha='center')
        cv.text(cx,cy+.298,robot,6.97,'bold',NAVY,'center',linespacing=1.05)


def verifier(cv,x,y,w,h):
    stage(cv,x,y,w,h,5,'Depth composite + verifier')
    cv.text(x+.094,y+.35,'MuJoCo checks & reflexive critic',7.35,'bold')
    for k,t in enumerate(['IK ≥ 0.98','0 collisions','Task predicate','Rim load ≤ 5 N','Reproj ≤ 40 px']):
        xx,yy=x+.105+(k%2)*1.024,y+.598+k//2*.178
        cv.line([xx,xx+.026,xx+.08],[yy,yy+.03,yy-.035],TEAL,1.16)
        cv.text(xx+.117,yy,t,7.1,va='center')
    cv.box(x+.082,y+1.096,w-.164,.223,PORANGE,r=.035,z=2)
    cv.text(x+w/2,y+1.207,'Physics Diagnostic Card · ≤2 patches',7.02,'bold',ORANGE,'center','center')
    s = load(RES/'exp1_summary.json')['overall']
    cv.text(x+w/2,y+1.425,f"Strict  {s['initial_success_rate']:.2%} → {s['final_success_rate']:.2%}  (+{100*s['repair_lift']:.2f} pp)",
            7.44,'bold',TEAL,'center')
    return y+1.207


def pipeline(cv,x,end,y,ep,bottom):
    w = end-x
    part,m = top(cv,x,y,w,1.3,ep)
    reconstruction(cv,x,y+1.42,w,1.52,ep,part,m)
    by = y+3.06
    adaptation(cv,x,by,2.89,bottom-by)
    fail = verifier(cv,x+3.01,by,w-3.01,bottom-by)
    for xx,yy in [(end-1.45,y+1.3),(x+1.445,by-.12)]:
        cv.arrow((xx,yy+.008),(xx,yy+.112),TEAL,.95,ms=5)
    cv.arrow((x+2.90,by+.75),(x+3,by+.75),NAVY,1,ms=5)
    cx,ty=end+.117,y+.76
    loop = Path([(end+.005,fail),(cx,fail),(cx,fail-.13),(cx,ty+.13),(cx,ty),(end+.005,ty)],
                [Path.MOVETO,Path.CURVE3,Path.CURVE3,Path.LINETO,Path.CURVE3,Path.CURVE3])
    cv.ax.add_patch(FancyArrowPatch(path=loop,arrowstyle='-|>',mutation_scale=6,
                                    color=ORANGE,ls=(0,(3,2)),lw=1,zorder=5))
