"""Source-anchored bimanual adapters. All indices are local, decoded corpus frames.
The labeled knots are fit to the original hand/object contacts. For a fixed view,
knot pixels are expressed in the selected reference image after removing head motion.
"""
import math
import numpy as np
import cv2

IDS=['hoyer_tray-05640','galafinger_04-02640','humyn_d1571f17-00330','galafinger_06-00000',
     'gridai_05-01290','gridai_01-06506','gridai_01-05756','gridai_03-30000']
def primitive(k,p,s,c,r=None,alpha=1,t=None):
    return [k,list(p),list(s),c,list(r or (0,0,0)),t,alpha]
def box(p,s,c,r=None,a=1):return primitive('box',p,s,c,r,a)
def cyl(p,s,c,r=None,a=1):return primitive('cyl',p,s,c,r,a)
def ring(p,s,c,t=.002,r=None,a=1):return primitive('ring',p,s,c,r,a,t)
def mesh(p,v,f,c,r=None,a=1):
    return primitive('mesh',p,(1,1,1),c,r,a)+[np.array(v).tolist(),np.array(f).tolist()]
def poly(*points):
    return [[x/400,y/225]for x,y in points]
def knots(*rows):
    return [[fr,x/400,y/225,z,yaw,grip]for fr,x,y,z,yaw,grip in rows]
def wire(a,b,r,c):
    d=np.array(b)-a
    return cyl((np.array(a)+b)*.5,[2*r,2*r,float(np.linalg.norm(d))],c,[0,math.degrees(math.atan2(math.hypot(*d[:2]),d[2])),math.degrees(math.atan2(d[1],d[0]))])
def outline(w,h,r,z):
    return [(a*(w/2-r)+r*math.cos(t),b*(h/2-r)+r*math.sin(t),z) for i,(a,b)in enumerate(((1,1),(-1,1),(-1,-1),(1,-1)))for t in np.linspace(i*math.pi/2,(i+1)*math.pi/2,6)]
def joinprofiles(profiles,c,a=1,p=(0,0,0),r=None):
    n=len(profiles[0]);V=np.vstack(profiles);F=[]
    for k in range(len(profiles)-1):
        for j in range(n):
            i=k*n+j;h=k*n+(j+1)%n
            F.extend(((i,h,h+n),(i,h+n,i+n)))
    return mesh(p,V,F,c,r,a)
def tray_parts():
    parts=[joinprofiles([outline(*b)for b in ((.153,.092,.019,-.035),(.171,.108,.022,-.006),(.175,.112,.022,.007),(.170,.107,.021,.007),(.166,.103,.02,-.006),(.149,.089,.017,-.033))],'#cce9e8',.66),
        box((0,0,-.034),(.144,.087,.004),'#b6d9da',a=.58),
        box((-.030,0,-.019),(.059,.084,.024),'#dece44'),box((-.030,0,-.032),(.059,.084,.004),'#298469'),
        cyl((.021,-.003,-.021),(.019,.019,.076),'#e5e8de',(90,0,4)),
        cyl((.021,-.003,-.021),(.020,.020,.044),'#048681',(90,0,4)),
        box((.021,-.002,-.010),(.006,.012,.001),'#d3eeee',(0,0,4))]
    for a in [-1,1]:parts.append(box((a*.085,0,.001),(.010,.035,.012),'#cee6de'))
    return parts
def basket():
    a,b,h=.242,.147,.078
    c='#59949e'
    parts=[box((0,0,.004),(a,b,.006),'#538999')]
    for j in [-1,1]:
        for i in range(6):
            parts+=[box((0,j*b/2,.014+i*.012),(a,.004,.004),c),box((j*a/2,0,.014+i*.012),(.004,b,.004),c)]
        for x in np.linspace(-.5,.5,19):parts.append(box((x*a,j*b/2,h/2),(.004,.004,h),c))
        for y in np.linspace(-.5,.5,12):parts.append(box((j*a/2,y*b,h/2),(.004,.004,h),c))
        parts.extend((box((j*a/2,0,h),(.006,b,.007),'#77b1b9'),box((0,j*b/2,h),(a,.006,.007),'#77b1b9')))
    return parts
def front_lip():
    # Camera-facing basket wall occludes the tray base once lowered.
    a=[box((0,-.060,.094),(.265,.006,.006),'#5d96a0')]
    for j in range(4):a.append(box((0,-.060,.036+j*.014),(.246+j*.003,.003,.003),'#4f8995'))
    for x in np.linspace(-.123,.123,37):
        a.append(box((x,-.06,.066),(.003,.003,.056),'#4d8995'))
    return a
def tray():
    # The sparse event graph misses both the mat release and the return trip.
    # Establish them independently using two grip windows and explicit object hold knots.
    obj=knots((11,224,80,.044,-1,1),(33,224,80,.044,-1,1),(42,226,42,.127,0,1),
              (49,213,89,.140,2,1),(54,205,128,.101,4,1),(60,204,149,.037,5,1),
              (94,204,149,.037,5,1),(104,206,108,.122,1,1),(114,220,56,.144,0,1),
              (120,224,46,.124,-1,1),(130,224,80,.044,-1,1),(152,224,80,.044,-1,1))
    keys=[*knots((11,210,115,.136,0,0),(20,224,55,.117,-1,0),(27,224,80,.044,-1,.05)),*obj[1:6],
          *knots((64,204,149,.037,5,0),(73,200,135,.117,4,0),(84,203,139,.106,5,0),(90,204,149,.037,5,.05)),
          *obj[6:11],*knots((134,224,80,.044,-1,.05),(143,225,52,.117,0,0),(152,210,106,.145,0,0))]
    return dict(title='Unload and return a clear tray',subject='loaded_tray',action='Lift the tray by its side lips, set it on the mat, release, then return the loaded tray to the basket.',
      notes='The sponge and tube travel as a fixed load. The reference is the empty basket at frame 74. Static-view anchors compensate for the operator looking up and down.',
      start=11,end=152,ref=74,span=.86,tilt=61,keys=keys,object_keys=obj,mode='carry',
      size=.010,separation=.170,splay=36,incline=21,links=2,separation_keys=[[11,.358],[26,.17],[65,.17],[77,.33],[89,.17],[135,.17],[152,.36]],parts=tray_parts(),fixtures=[dict(at=[.56,.397,0,-1],parts=basket(),ego=False),dict(at=[.56,.397,0,-1],parts=front_lip())],
      masks=[poly((147,123),(220,110),(253,115),(265,168),(186,193),(153,183))])
def build(eid,spec,meta):
    i=IDS.index(eid)
    p=globals()[['tray','cups','shirts','blister','sheet','orange','green','frame'][i]]()
    p["worldspec_subject"]=spec["plan"]["subject"]
    p.update(dual=True,robot=('mobile_bimanual' if i>=4 else 'dual_panda'))
    return p
def mask_polys(img,polys):
    h,w=img.shape[:2];m=np.zeros((h,w),np.uint8)
    for pol in polys:cv2.fillPoly(m,[np.rint(np.multiply(pol,[w,h])).astype(np.int32)],255)
    return m
def plate(eid,plan,frame_bgr,index):
    i=IDS.index(eid);img=frame_bgr.copy();h,w=img.shape[:2]
    if i==0:
        # Bridge the tabletop with same-row observed pixels, preserving the edge of both mats.
        m=mask_polys(img,plan['masks'])
        lo,hi=round(.372*w),round(.66*w)
        u=np.linspace(0,1,hi-lo)[None,:,None]
        block=img[:,lo:lo+4].mean(1)[:,None,:]*(1-u)+img[:,hi:hi+4].mean(1)[:,None,:]*u
        feather=cv2.GaussianBlur(m,(0,0),max(1,w/150))[:,lo:hi,None]/255
        img[:,lo:hi]=(1-feather)*img[:,lo:hi]+feather*block
        return img,m
    m=mask_polys(img,plan.get('masks',[]))
    if i in (1,3):return belt(img,m,i),m
    if i in (2,4,5,6,7):return interior(img,m,i),m
    return cv2.inpaint(img,m,4,cv2.INPAINT_NS),m

def prof(rad,z):
    return [(rad*math.cos(t),rad*math.sin(t),z)for t in np.arange(32)*math.pi/16]

def disposable(n=1):
    # A stack mates at the external shoulder. The top rim defines the cup frame.
    bottom=-.086-(n-1)*.0058
    a=[joinprofiles([prof(r,h)for r,h in ((.024,bottom),(.026,bottom+.004),(.034,-.008),(.035,0),(.034,0),(.033,-.008),(.025,bottom+.005))],'#dae5f4',.28+.045*n),
       cyl((0,0,bottom),(.047,.047,.002),'#d7dee4',a=.55)]
    for i in range(n):
        a.append(ring((0,0,-i*.0058),(.072,.072,.0028),'#edeff7',.003,a=.90))
    for i in range(4):
        a.append(ring((0,0,bottom+.009+.004*i),(.052+i*.0006,.052+i*.0006,.0015),'#c2cde3',.001,a=.48))
    return a

def cups():
    center=knots((164,205,138,.127,0,1),(179,187,136,.122,0,1),(194,182,134,.122,0,1),
        (207,190,137,.122,0,1),(224,214,128,.114,0,1),(234,214,133,.111,0,1),
        (242,214,132,.109,0,1),(256,212,139,.117,0,1),(269,204,143,.122,0,1))
    cup=knots((164,302,68,.091,0,0),(193,302,68,.091,0,0),(199,302,68,.091,0,1),
        (213,270,56,.208,0,1),(224,214,95,.214,0,1),(232,214,124,.139,0,1),
        (241,214,130,.116,0,1),(256,212,137,.124,0,1),(269,204,141,.129,0,1))
    def lip(rows,sign):
        return [[f,u+sign*.035/.79,v+.012,z-.008,yaw,grip]for f,u,v,z,yaw,grip in rows]
    left=lip(center,-1)
    right=knots((164,248,156,.173,0,0),(182,313,69,.157,0,0))+lip(cup[1:7],1)+knots(
        (246,233,125,.121,0,0),(257,252,106,.184,0,0),(269,272,124,.179,0,0))
    return dict(title='Nest a clear cup in the held stack',subject='stack',
      action='Retain the tapered stack in the left gripper while the right takes a cup by its lip, lifts it clear, aligns and nests it.',
      notes='The right-hand pickup is selected from the upper-right staging group. Rim pinch points replace wrapping the cups with the palm. The final stack is retained in the left hand.',
      start=164,end=269,ref=153,span=.79,tilt=49,keys=right,object_keys=cup,mode='track',size=.005,separation=.145,goals_keys=[left,right],
      grip_keys=[[[164,1]],[[f,g]for f,*_,g in right]],table_color='#176044',
      parts=disposable(),fixtures=[dict(keys=center,parts=disposable(5)),dict(at=[.26,.59,0,11],ego=False,parts=[
          cyl((0,y,.036),(.062,.062,.248),'#daddeb',(0,90,0),.78)for y in [-.038,.032]])],
      masks=[poly((47,225),(69,176),(99,162),(148,153),(186,119),(211,98),(244,98),(273,106),(286,152),(333,173),(365,225))])

def skin_grid(x,y,z,c,alpha=1):
    # Parametric cloth with actual creases, double-sided triangulated surface.
    v=np.stack(np.broadcast_arrays(x,y,z),axis=-1)
    h,w=v.shape[:2]
    ij=np.arange(w*h).reshape(h,w)[:-1,:-1].reshape(-1,1)
    faces=np.concatenate((ij+[0,1,w+1],ij+[0,w+1,w])).tolist()
    return mesh((0,0,0),v.reshape(-1,3),faces,c,a=alpha)

def spread(index,keys):
    return float(np.interp(index,*np.array(keys).T))
def shirt_parts(width):
    # The lower hem keeps a small flare even when the plaid shirt is gathered.
    def surface(x,y,ofs=0):
        u=x*(width/2+.022*y**2)
        v=(.015+.019*(.245-width)/.19)*np.sin(11*x+.42*y)*(.8+.33*y)-.024*y-.014*y**2-ofs
        h=.136-.048*x**2-.412*y+.009*np.sin(x*8)*y
        return u,v,h
    A=np.linspace(-1,1,65)[None,:];B=np.linspace(0,1,31)[:,None]
    a=[skin_grid(*surface(A,B),'#26253e')]
    # Warp and weft follow the same deformed surface.
    for direction in [0,1]:
        for value in np.arange(.07,.99, .15 if direction else .18):
            for width0,tone,shift in [(.036,'#565475',0),(.009,'#a6a4b4',-.013),(.006,'#bdbbc9',.024)]:
                stripe=np.array([0,width0])+value+shift-width0/2
                U,V=(A,stripe[:,None])if direction else (stripe[None,:]*2-1,B)
                a.append(skin_grid(*surface(U,V,.0010+direction*.0007+abs(shift)*.1),tone,.76 if direction else 1))
    a.extend([wire((0,.01,.152),(s*width/2,.01,.080),.006,'#151523')for s in [-1,1]])
    for s in [-1,1]:
        a.append(box((s*.026,-.020,.116),(.038,.020,.066),'#413f5b',(12,s*31,0)))
    for h in np.arange(.077,-.262,-.055):
        a.append(cyl((0,-.017-.034*(.136-h)/.412,h),(.008,.008,.003),'#c7c7bd',(90,0,0)))
    neck=[[0,.01,.145],[0,.01,.176],[.015,.01,.187],[.014,.01,.202],[0,.01,.210],[-.015,.01,.207],[-.019,.01,.195]]
    for p,q in zip(neck,neck[1:]):a.append(wire(p,q,.0045,'#1d1d29'))
    return a
def shirts():
    keys=knots((42,247,154,.165,18,1),(59,244,155,.165,18,1),(68,252,151,.173,15,1),
      (84,260,134,.203,18,1),(96,259,133,.208,17,1),(106,261,134,.204,18,1),
      (121,264,139,.179,22,1),(131,270,140,.18,18,1),(146,273,133,.192,14,1))
    return dict(title='Part the garments and inspect the plaid shirt',subject='shirt_packet',
      action='Separate the dark plaid shirt from its neighbours, draw the fabric open, gather the edges and part them again.',
      notes='The plaid surface and hanger are co-located in the source rail view. Fabric width and fold depth follow opposing pinch points. Cloth is represented by a deforming surface.',
      start=42,end=146,ref=51,span=.93,tilt=43,keys=keys,mode='track',size=.011,separation=.151,table_color='#414048',
      separation_keys=[[42,.088],[61,.091],[69,.121],[84,.262],[98,.254],[106,.243],[122,.103],[132,.112],[146,.188]],
      parts=shirt_parts(.088),masks=[poly((182,225),(214,191),(216,151),(268,139),(307,158),(371,225))])
def cells(n):
    # Clear package with a raised peripheral lip and 4 x 5 thermoformed pockets.
    a=[]
    for j in range(n):
        z=-.007*j
        a.append(joinprofiles([outline(*b)for b in ((.112,.147,.010,z-.015),(.119,.154,.011,z),(.130,.164,.012,z),(.130,.164,.012,z+.001))],'#e6ece6',.75))
    a.append(box((0,0,-.009-(n-1)*.007),(.114,.145,.002),'#d1d8c9',a=.62))
    for x in np.linspace(-.042,.042,4):
        for y in np.linspace(-.056,.056,5):
            a.extend([ring((x,y,.0035),(.026,.026,.009),'#e2e9eb',.0018,a=.74),
                cyl((x,y,.008),(.023,.023,.001),'#f1f6f3',a=.40)])
    for x in [-1,1]:a.append(box((x*.062,0,.0005),(.007,.159,.002),'#f9fcff',a=.84))
    return a
def blister():
    k=knots((393,233,151,.094,-10,1),(411,263,148,.074,-15,1),(428,284,105,.172,-16,1),
        (442,266,129,.055,-16,1),(450,264,129,.054,-16,1),(463,246,96,.166,-12,1),
        (479,231,115,.075,-11,1),(491,225,96,.158,-10,1),(504,219,112,.083,-9,1),
        (518,247,97,.185,-7,1),(530,237,141,.146,-6,1),(539,234,161,.084,-4,1))
    return dict(title='Consolidate the formed packaging',subject='tray',
      action='Carry the clear blister stack across the belt, register the pockets on successive presses and draw the collected stack to the near edge.',
      notes='One aligned stack replaces alternating grasps on flexible sheets. Each mating press adds another nested layer. The conveyor and overhead housing remain photographic.',
      start=393,end=539,ref=539,span=.922,tilt=51,keys=k,mode='track',size=.008,separation=.125,
      tilt_keys=[[393,4,0,0],[410,1,0,0],[426,14,-4,0],[442,0,0,0],[462,11,4,0],[479,0,0,0],
        [492,8,3,0],[504,0,0,0],[519,15,-4,0],[539,0,0,0]],parts=cells(3),table_color='#0b8038',
      fixtures=[dict(at=[.66,.574,.019,-16],until=442,parts=cells(1)),dict(at=[.568,.503,.025,-11],until=479,parts=cells(2))],
      masks=[poly((68,225),(97,204),(158,187),(183,166),(204,119),(216,113),(259,113),(268,154),(289,179),(305,225))])

def moving_parts(eid,plan,index):
    i=IDS.index(eid)
    if i==2:return shirt_parts(spread(index,plan['separation_keys']))
    if i==3:return cells(3+(index>=442)+(index>=479)+(index>=504))
    if i==4:return linens(index,plan)
def fixture_parts(eid,plan,index,entry):
    if 'until'in entry and index>=entry['until']:return []
def belt(img,m,i):
    h,w=img.shape[:2]
    yy,xx=np.mgrid[0:h,0:w];xx=xx*(400/w);yy=yy*(225/h)
    if i==1:
        wall=213-.00153*(xx-121)**2
        s=yy-wall
        BGR=np.stack([36-.20*(yy-100),76-.27*(yy-100),13-.092*(yy-100)],-1)
        BGR+=np.exp(-(((xx-215)/27)**2+((yy-117)/31)**2))[...,None]*[60,39,34]
        rail=np.clip((xx-70)*.65,71,235)+75*np.exp(-((xx-303)/33)**2)
    else:
        s=yy-150-.78*(xx-121)
        BGR=np.stack([38-.13*(yy-115),135-.26*(yy-126)+.05*(230-xx),15-.09*(yy-111)],-1)
        BGR+=np.exp(-(((xx-247)/12)**2+((yy-122)/12)**2))[...,None]*[54,48,47]
        rail=np.full_like(yy,253)
    edgewidth=9 if i==1 else 28
    BGR[s>=0]=np.stack((rail,rail*.993,rail*.973),-1)[s>=0]
    BGR[s>edgewidth]=[20,20,20]if i==1 else [61,94,97]
    BGR+=np.random.default_rng(31).normal(0,1.6,(h,w,1))
    feather=cv2.GaussianBlur(m,(0,0),max(1,w/210))[...,None]/255
    return (img*(1-feather)+feather*BGR.clip(0,255)).astype(np.uint8)

def linens(index,plan):
    # The far fold terminates at the matching knot in the source bedspread.
    # Its apparent position is fixed when the two nearer pick points slide.
    x=spread(index,[[v[0],v[1]*400]for v in plan['keys']])
    y=spread(index,[[v[0],v[2]*225]for v in plan['keys']])
    z=spread(index,[[v[0],v[3]]for v in plan['keys']])
    amt=spread(index,plan['separation_keys'])
    bunch=spread(index,[[225,.04],[261,.18],[289,.25],[318,.82],[334,.44],[365,.57],[389,.85]])
    def surface(u,t,offset=0):
        fall=np.maximum(0,1-t)**1.8
        center=(122-x)*plan['span']/400*t
        side=amt*.63*fall+.028*t+(.058+.033*bunch)*np.sin(t*math.pi)**.85
        a=center+u*side+.008*np.sin(16*t+2*u)*np.sin(t*math.pi)
        b=((y-44)*plan['span']/400/.88+.48*z)*t+.018*np.cos(7*u+7*t)*fall
        # dominant diagonal ridge, short tension wrinkles and a folded selvedge
        c=-z*(1-fall)+.023-.02*fall+.017*(1-u**2)*np.sin(3.14*t)
        c+=.022*np.sin(u*5.2+5*t)*np.sin(3.14*t)**.64+.009*np.cos(u*10-5*t)
        c+=bunch*(.033*np.cos(26*t-3*u)+.009*np.sin(u*29+8*t))*np.exp(-t*5)+offset
        return a,b,c
    U=np.linspace(-1,1,63)[None,:];T=np.linspace(0,1,52)[:,None]
    folds=[skin_grid(*surface(U,T),'#f0ce92')]
    for side in [-1,1]:
        folds.append(skin_grid(*surface(np.array([.908,.992])[None,:]*side,T,.002),'#e5be82'))
        folds.append(skin_grid(*surface(np.array([.925,.939])[None,:]*side,T,.003),'#ffe1a5'))
    # visible gathered fabric continues below the pair of pinches
    W=np.linspace(0,1,24)[:,None]
    x,y,z0=surface(U,0)
    AA=x+W*(.044*U+.018*np.sin(6*U+W*5))
    BB=y-W*(.115+.028*np.sin(U*6+bunch*4))
    CC=(z0+.006)*(1-W)-z*W+(.024*np.sin(6*U+4*W)+.013*np.cos(U*14-4*W))*(W**.6)+W*.02
    folds.append(skin_grid(AA[:,::-1],BB[:,::-1],CC[:,::-1],'#e3ba79'))
    return folds

def sheet():
    keys=knots((225,177,140,.059,0,1),(245,185,133,.073,0,1),(264,211,151,.096,0,1),
      (277,196,155,.091,0,1),(294,198,142,.117,0,1),(309,189,154,.087,0,1),
      (324,172,153,.103,0,1),(341,164,145,.119,0,1),(357,153,156,.091,0,1),
      (374,160,151,.126,0,1),(389,168,140,.135,0,1))
    g=dict(title='Gather a bedspread along its hem',subject='sheet_fold',
      action='Pull the corner taut, pinch the hem from both sides, then gather and reposition the hanging fold along the mattress.',
      notes='The reference bed and underlying folds remain photographic. The manipulated hem is a changing mesh with a fixed far landmark and two moving grasp points. The base makes a short lateral adjustment.',
      start=225,end=389,ref=277,span=1.068,tilt=63,keys=keys,mode='track',size=.012,separation=.104,
      separation_keys=[[225,.183],[245,.131],[264,.078],[282,.088],[298,.164],[315,.098],[330,.167],[347,.102],[373,.091],[389,.144]],
      mobile=[[225,0,0,0],[277,.02,0,0],[306,.007,.033,1.2],[333,.0,.071,2],[389,-.01,.11,5]],
      fixtures=[dict(ego=False,fixed_world=True,at=[.5,.474,-.083,0],parts=[box((0,0,0),(1.13,1.48,.16),'#ddceb9'),box((-.27,.10,.088),(.47,1.17,.018),'#dfc292'),box((0,0,-.147),(1.095,1.452,.187),'#604434')])],
      masks=[poly((113,225),(155,169),(164,143),(184,120),(201,136),(219,140),(241,173),(296,225))])
    g['parts']=linens(225,g)
    return g

def patio_chair(orange=False):
    # Monobloc polypropylene chairs. The three back slots, tapered legs, deep side
    # supports and front seat channels are visible in both source clips.
    main,edge,shade=('#f25b17','#ff721a','#cf430b') if orange else ('#abbe24','#c5d134','#879c15')
    a=[box((0,0,-.160),(.375,.367,.026),main),
       box((0,-.179,-.174),(.394,.021,.047),main),
       box((0,-.192,-.153),(.389,.008,.007),edge)]
    for j in range(6):
        a.append(box((0,-.145+.047*j,-.146),(.35,.002,.002),shade))
    def panel(x,z):
        return x*(.181+z*.018),.148+.087*z+.032*(1-x*x),z*.382-.155
    T=np.linspace(0,1,20)[:,None]
    for u,v in [(-1,-.582),(-.466,-.061),(.061,.466),(.582,1)]:
        U=np.linspace(u,v,8)[None,:]
        a.append(skin_grid(*panel(U,T),main))
        for b in [u,v]:
            p0=panel(b,0);p1=panel(b,1)
            a.append(wire(p0,p1,.006,main))
    for z,hh in [(.04,.088),(.955,.037)]:
        A=np.linspace(-1,1,19)
        for x,y in zip(A,A[1:]):
            l=np.array(panel(x,z));r=np.array(panel(y,z))
            a.append(box((l+r)*.5,[np.linalg.norm(l-r)+.003,.016,hh],main,[-12,0,math.degrees(math.atan2((r-l)[1],(r-l)[0]))]))
    for k in [-1,1]:
        a.extend((box((k*.192,.0,-.16),(.023,.373,.064),main),box((k*.194,.0,-.004),(.039,.373,.033),main),
            box((k*.194,.0,.013),(.042,.352,.005),edge),box((k*.194,-.171,-.083),(.038,.036,.167),main,(4,0,0)),
            box((k*.191,.164,-.085),(.034,.032,.171),main,(-6,0,0))))
        for j in [-1,1]:
            legs=[]
            for z,d,u,v in [(-.181,.024,.175,.158),(-.275,.018,.186,.168),(-.548,.013,.202,.194)]:
                legs.append([(k*u+d*b,j*v+d*c,z)for b,c in [(-1,-1),(1,-1),(1,1),(-1,1)]])
            a.append(joinprofiles(legs,main))
            a.append(box((k*.202,j*.194,-.549),(.026,.026,.008),shade))
    if not orange:return a
    # The orange chair is carried sideways by the two ends of its nearer armrest.
    from scipy.spatial.transform import Rotation
    turn=Rotation.from_euler('z',90,degrees=True)
    for part in a:
        part[1]=turn.apply(np.asarray(part[1])+[.194,0,0]).tolist()
        part[4]=(turn*Rotation.from_euler('xyz',part[4],degrees=True)).as_euler('xyz',degrees=True).tolist()
    return a
def orange():
    k=knots((182,181,168,.092,-17,1),(197,190,183,.106,-9,1),(213,196,193,.111,-2,1),
        (236,197,196,.120,2,1),(255,191,193,.112,3,1),(274,163,190,.112,2,1),
        (296,173,194,.101,-4,1),(313,176,199,.080,-1,1),(331,153,175,.122,5,1),
        (347,150,181,.145,8,1),(361,155,195,.098,5,1))
    return dict(title='Turn an orange chair past the doorway',subject='orange_chair',
      action='Carry the orange chair sideways by its near armrest, shift left to clear the doorway and tip the back past the adjacent chair.',
      notes='The white chair, gate, doorway and stone floor are retained in the doorway reference. Chassis travel is estimated for this short clearance manoeuvre.',
      start=182,end=361,ref=254,span=1.58,tilt=56,keys=k,mode='track',size=.033,separation=.321,grip_yaw=90,
      mobile=[[182,0,0,-6],[204,.035,-.02,0],[235,.053,-.032,0],[257,.059,-.032,0],[290,.079,-.009,5],[315,.091,.007,4],[361,.17,.13,16]],
      tilt_keys=[[182,-5,0,0],[215,-8,0,0],[255,-7,0,0],[281,-12,0,0],[304,-10,0,0],[332,-17,0,0],[361,-5,0,0]],
      fixtures=[dict(at=[.473,.288,-.178,3],fixed_world=True,ego=False,parts=fixed_chair(('#deddd4','#e8e9df','#c0c1bb'),.572))],
      parts=patio_chair(True),masks=[poly((122,225),(136,158),(144,137),(159,139),(182,149),(229,137),(242,151),(259,225))])
def green():
    k=knots((373,174,162,.088,-6,1),(390,176,158,.095,-4,1),(406,179,152,.117,-3,1),
        (422,189,144,.150,-5,1),(440,199,141,.172,-7,1),(459,206,122,.185,-9,1),
        (480,228,110,.172,-12,1),(500,242,97,.145,-14,1),(520,245,105,.099,-15,1),(539,243,105,.086,-15,1))
    return dict(title='Right and stack a lime chair',subject='green_chair',
      action='Pivot the tilted chair about both armrests, advance the base and lower the seat toward the orange chair.',
      notes='This interval follows the visible righting and nesting motion. Chassis translation is approximate. The other chairs and balcony remain in the reference photograph.',
      start=373,end=539,ref=0,span=1.51,tilt=56,keys=k,mode='track',size=.039,separation=.388,
      mobile=[[373,0,0,0],[390,.004,-.007,0],[423,.037,-.017,-2],[452,.093,-.061,-5],[500,.233,-.098,-9],[539,.28,-.106,-11]],
      tilt_keys=[[373,97,0,0],[389,93,0,0],[405,74,0,0],[424,36,0,0],[449,10,0,0],[465,3,0,0],[485,0,0,0],[539,0,0,0]],
      tool_tilt=[[373,46,0,0],[405,35,0,0],[424,23,0,0],[450,5,0,0],[465,0,0,0]],
      fixtures=[dict(at=[.740,.305,0,-26],fixed_world=True,ego=False,parts=fixed_chair(('#e85414','#ff7721','#c7430d'),.75))],
      parts=patio_chair(),masks=[poly((60,169),(103,162),(144,167),(174,177),(229,195),(304,207),(317,225),(55,225))])

def headboard():
    steel='#313035';ridge='#48474a'
    a=[box((-.452,.292,-.005),(1.102,.572,.023),'#d3cec5'),
       box((-.452,0,0),(1.108,.019,.031),steel),box((-.452,.002,.0166),(1.092,.002,.001),ridge),
       box((-.452,.581,0),(1.106,.016,.031),steel),
       box((.103,.291,0),(.018,.601,.031),steel)]
    def post(p,q,r=.006):a.append(wire(p,q,r,steel))
    def arc(p,m,q,r=.006):
        t=np.linspace(0,1,14)[:,None];nodes=(1-t)**2*p+2*t*(1-t)*m+t**2*q
        for j,k in zip(nodes,nodes[1:]):post(j,k,r)
    for side in [0,.583]:
        post([.099,side,-.018],[.177,side,.083],.009)
        post([.178,side,.083],[.178,side,-.185],.008)
        a.append(primitive('sphere',[.178,side,.088],[.027]*3,ridge))
    arc([.178,0,.083],[.294,.073,.117],[.275,.262,.112],.008)
    arc([.275,.262,.112],[.286,.474,.099],[.178,.583,.083],.008)
    for h in [.114,.272,.451]:
        arc([.107,h,.01],[.187,h+.061,.113],[.258 if h!=.272 else .272,h,.105],.0055)
    arc([.107,.166,.012],[.176,.148,.075],[.178,.0,.077],.005)
    return a

def frame():
    k=knots((536,233,120,.103,-2,1),(569,232,119,.118,-2,1),(585,235,120,.123,-7,1),
       (597,230,129,.117,5,1),(613,212,134,.143,16,1),(629,219,139,.153,12,1),
       (650,227,134,.139,5,1),(680,229,132,.144,4,1),(704,226,130,.151,5,1),
       (726,232,137,.134,3,1),(750,235,132,.129,-1,1),(779,229,133,.102,-3,1))
    return dict(title='Carry a white panel by its steel frame',subject='white_frame',
      action='Support the front rail and the curved head end at different heights, rotate the panel past the wall and level its front edge.',
      notes='Two dissimilar rail contacts follow the panel yaw. The visible wall and floor are extended behind the occluding torso from adjacent pixels. The base motion is estimated for this manoeuvre.',
      start=536,end=779,ref=445,span=1.02,tilt=68,keys=k,mode='track',size=.017,separation=.451,sizes=[.019,.016],
      grip_offsets=[[-.191,0,0],[.255,.12,.106]],yaw_keys_per_arm=[[[f,a+90]for f,*_,a,_ in k],[[f,a-10]for f,*_,a,_ in k]],
      mobile=[[536,0,0,0],[565,.04,0,-3],[612,.134,-.016,-12],[661,.17,-.024,-14],[735,.282,-.057,-20],[779,.31,-.067,-23]],
      parts=headboard(),masks=[poly((0,0),(378,0),(372,55),(337,101),(398,225),(125,225),(123,179),(139,128),(0,127))])
def layered(img,m,texture,sigma=.003):
    alpha=cv2.GaussianBlur(m,(0,0),max(1,img.shape[1]*sigma))[...,None]/255
    return np.clip(img*(1-alpha)+texture*alpha,0,255).astype(np.uint8)
def interior(img,m,i):
    h,w=img.shape[:2]
    yy,xx=np.mgrid[0:h,0:w];x=xx*(400/w);y=yy*(225/h)
    def sample(s,t):
        return cv2.remap(img,(s*w/400).astype('f'),(t*h/225).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).astype(float)
    def tile(x,a,b):
        return a+abs((x-a)%(2*(b-a))-(b-a))
    if i==2:
        # Continue the same floor tile and the hem of the garments over the forearms.
        tex=sample(tile(x+12,148,175),tile(y,138,161))
        tex=cv2.GaussianBlur(tex,(0,0),w/170)
        tex-=np.clip((x-175)*.51+(y-144)*.19,0,100)[...,None]
        line=np.abs(y+1.02*x-493)<.65
        tex[line]*=.63
        top=sample(tile(x,252,282),tile(y,85,121))
        edge=np.clip((184-y+.33*(x-254))/8,0,1)*np.clip((x-217-(y-152)*.84)/12,0,1)
        return layered(img,m,top*edge[...,None]+tex*(1-edge[...,None]),.006)
    if i==5:
        # Copy nearby terrazzo with a soft spatial luminance correction.
        texture=sample(tile(x+.1*y,264,305),tile(y,147,224))
        return layered(img,m,texture,.002)
    if i==6:
        # The lower balcony crosses the missing patch diagonally.
        noise=np.random.default_rng(1666).normal(0,.53,(h,w))
        # Irregular terrazzo grains avoid repeating a distinctive floor mark.
        grain=sample(tile(x+.29*y+noise,195,222),tile(y-.11*x+noise,151,183))
        grain+=np.random.default_rng(1667).normal(0,3.5,(h,w,1))
        pad=(y+.827*x)<284
        u=y+.827*x
        # Extend visible rail material along its measured tangent.
        rail=sample(x-55,y+43)
        for j in range(4):
            p=u-(196+21.5*j)
            rail[(p>=-1)&(p<=5)]=[166,172,181]
            rail[(p>=5)&(p<=7)]=[92,96,105]
        grain[pad]=rail[pad]
        return layered(img,m,grain,.0025)
    if i==4:
        mat=sample(tile(x,289,326),y-2)
        cover=sample(tile(x,81,117),y+2)
        q=np.clip((x-174+.16*(y-158))/13,0,1)[...,None]
        return layered(img,m,cover*(1-q)+mat*q,.004)
    if i==7:
        floor=sample(tile(x,51,133),tile(y,125,156))
        grain=cv2.GaussianBlur(floor,(0,0),2)-cv2.GaussianBlur(floor,(0,0),12)
        texture=grain+np.stack([134+.13*y,179+.09*y,208+.06*y],-1)
        onwall=x>258+.19*(y-104)
        wall=sample(tile(x,367,392),tile(y,21,157))
        wall=cv2.GaussianBlur(wall,(0,0),w/70)
        texture[onwall]=wall[onwall]
        seam=x-258-.19*(y-104)
        texture[abs(seam)<2]=[88,83,95]
        texture[(seam<=-2)&(seam>=-11)]=[143,142,168]
        return layered(img,m,texture,.011)

def fixed_chair(colors,height):
    # On the full-scene camera, show the actual neighbouring support hidden by
    # the image plate. Place the four leg ends at floor level.
    a=patio_chair()
    palette=dict(zip(('#abbe24','#c5d134','#879c15'),colors))
    for c in a:
        c[3]=palette[c[3]]
        if c[0]=='mesh':
            for v in c[7]:
                if v[2]<-.4:v[2]=.004-height
        elif c[1][2]<-.4:c[1][2]=.004-height
    return a

def reproject_plate(eid,plan,plate,mask,index):
    # A rigid 2D pan with no local deformation. Only the three carry shots have
    # enough free edges. Cloth remains registered to its far anchor in frame 277.
    i=IDS.index(eid)
    if i not in (5,6,7):return plate,mask
    h,w=plate.shape[:2]
    t=np.clip((index-plan['start'])/(plan['end']-plan['start']),0.,1.)
    t=t*t*(3-2*t)
    if i==5:dx,dy,scale=(.019*t-.008,-.006*t,1.029+.012*t)
    if i==6:dx,dy,scale=(-.015*t,.009*t,1.004+.034*t)
    if i==7:dx,dy,scale=(-.018*t,.008*t,1.008+.036*t)
    mat=cv2.getRotationMatrix2D((w/2,h/2),0,scale)
    mat[:,2]+=[dx*w,dy*h]
    return cv2.warpAffine(plate,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),cv2.warpAffine(mask,mat,(w,h),flags=cv2.INTER_NEAREST)
