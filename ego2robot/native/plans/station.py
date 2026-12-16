"""Human-reviewed grounding layer for eight short precision and articulated interactions.

Waypoints index original frames within each unretimed corpus clip. Photograph coordinates
are normalized at build time. Fixture placements and dimensions are monocular estimates.
See also station/plates.py to rebuild the masks and registered photographic plates.
"""
from pathlib import Path
from math import cos, sin, pi, radians
import cv2
import numpy as np

D=Path(__file__).with_name('station')
def part(shape,pos,dims,color,rot=(0,0,0),wall=.002,opacity=1):
    return [shape,list(pos),list(dims),color,list(rot),wall,opacity]
def box(p,s,c,r=(0,0,0)):return part('box',p,s,c,r)
def cyl(p,d,h,c,r=(0,0,0)):return part('cyl',p,(d,d,h),c,r)
def ring(p,d,h,c,wall=.002,r=(0,0,0)):return part('ring',p,(d,d,h),c,r,wall)
def ell(p,s,c,r=(0,0,0)):return part('ellipsoid',p,s,c,r)
def fix(u,v,z,yaw,parts,ego=False,**kw):return dict(at=[u,v,z,yaw],parts=parts,ego=ego,**kw)
def points(w,h,a):
    return [[f,x/w,y/h,z,yaw,p] for f,x,y,z,yaw,p in a]
def rotseg(length,ang):
    return [0,-length*sin(radians(ang)),length*cos(radians(ang))]
def axial(ang,segments):
    return [cyl(rotseg((a+b)*.5,ang),d,b-a,c,(ang,0,0)) for a,b,d,c in segments]
def bore():
    # Gage the lower-left quadrant with a fluted die grinder and a slim steel shank.
    # The image circle is slightly foreshortened, so model the working arc as an ellipse.
    xx,yy=626,189
    samples=[(0,-128,.023,-12,1),(12,-151,.023,-19,1),(26,-171,.023,-24,1),
             (41,-204,.024,-31,1),(54,-159,.023,-23,1),(67,-136,.023,-17,1),
             (78,-177,.023,-29,1),(92,-207,.024,-33,1),(104,-176,.023,-25,1),
             (114,-151,.023,-19,1),(126,-130,.023,-14,1),(139,-162,.023,-22,1),
             (148,-181,.023,-25,1),(157,-155,.023,-19,1),(165,-132,.024,-13,1)]
    keys=[[f,xx+49*cos(radians(a)),yy-41*sin(radians(a)),z,ang,p] for f,a,z,ang,p in samples]
    keys += [[173,568,232,.046,-10,0],[181,532,266,.087,-3,0]]
    ang=74
    for k in keys:k[4]-=14
    tool=axial(ang,[
        (-.002,.004,.006,'#7e8287'),(.004,.022,.0038,'#c9ced2'),(.022,.028,.008,'#5c6570'),
        (.028,.034,.011,'#bec8d1'),(.034,.041,.014,'#536075'),(.041,.044,.015,'#cbd8dc'),
        (.044,.105,.017,'#1267cb'),(.105,.112,.018,'#153c79'),(.112,.126,.018,'#c4ccd2'),
        (.126,.138,.015,'#1e2533'),(.138,.150,.011,'#212730')])
    for i in range(5):
        tool.append(cyl(rotseg(.114+.0025*i,ang),.0186,.0008,'#637585',(ang,0,0)))
    for i in range(6):
        tool.append(cyl(rotseg(.078+.003*i,ang),.0175,.0013,'#124d9d',(ang,0,0)))
    die=[box((0,0,.003),(.17,.15,.006),'#484b54'),ring((0,0,.014),.122,.028,'#677079',.031),
         ring((0,0,.029),.077,.004,'#bfc6c9',.006),ring((0,0,.032),.066,.003,'#dfe4e5',.002),
         cyl((0,0,.0065),.061,.001,'#17191d')]
    for a in range(4):
        x,y=.067*(1 if a&1 else -1),.058*(1 if a&2 else -1)
        die+=[cyl((x,y,.006),.014,.003,'#25272b'),cyl((x,y,.008),.009,.003,'#87929a')]
    for a in die:a[1][2]-=.023
    return dict(title='Polish the mold bore',subject='blue pneumatic die grinder',action='Follow the left inner lip in short alternating strokes and withdraw along the entry direction.',
           notes='The selected interval covers the first bore. Workpiece skin is the registered machine photograph. The short cutter path estimates the obscured rim contact and omits material removal.',
           start=0,end=181,ref=0,span=.59,tilt=61,side=-1,reach=.505,keys=points(960,540,keys),size=.0175,
           offset=rotseg(.104,ang),robot='panda',mode='tool',parts=tool,fixtures=[fix(xx/960,yy/540,.023,0,die)],masks=[])

def build(eid,spec,meta):
    funcs={'galafinger_00-00630':bore,'v6_open_drawer':drawer,
           'humyn_27c96099-01170':connector,'axon_05-00090':shoe,
           'humyn_0fb53bfd-01050':tape,'humyn_terminal-00150':terminal,
           'humyn_54d4c08f-00000':pipe,'axon_04-00090':pen}
    g=funcs[eid]()
    g['table_color']={
        'v6_open_drawer':'#584130', 'humyn_terminal-00150':'#2e5687',
        'galafinger_00-00630':'#6b6f74', 'humyn_27c96099-01170':'#71747d',
        'axon_05-00090':'#d9cec1','axon_04-00090':'#40382f','humyn_0fb53bfd-01050':'#77787a',
        'humyn_54d4c08f-00000':'#a1a09f'}[eid]
    g['source_subject']=spec.get('plan',{}).get('subject',g['subject'])
    return g

def plate(eid,plan,frame_bgr,index):
    p=D/(eid+'.png')
    if not p.is_file():
        raise FileNotFoundError("Build the registered plate with native/plans/station/plates.py first: "+eid)
    rgba=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    return rgba[:,:,:3].copy(),rgba[:,:,3].copy()

def drawer():
    # The source contains two manipulations. The last pull frame and first stow
    # frame use the same gripper but independent object trajectories.
    p=lambda ks:points(720,720,ks)
    a=15.69
    pull=[[18,524,463,.022,a,1],[30,526,467,.022,a,1],[50,537,486,.022,a,1],[66,542,494,.022,a,1]]
    cube=[[113,428,464,.017,4,1],[123,428,464,.017,4,1],[138,456,407,.102,11,1],
          [149,507,417,.085,a,1],[161,524,461,.0245,a,1],[165,524,461,.0245,a,1]]
    approach=[[0,559,408,.103,a,0],[10,524,463,.022,a,0]]
    transfer=[[74,542,494,.022,a,0],[84,521,423,.099,a,0],[95,454,412,.097,4,0],[106,428,464,.017,4,0]]
    keys=p(approach+pull+transfer+cube+[[171,524,461,.0245,a,0],[180,528,419,.083,a,0]])
    tray=[box((0,.087,-.017),(.091,.143,.005),'#73674d'),
          box((0,.012,0),(.095,.008,.042),'#928465'),box((0,.156,-.001),(.091,.005,.035),'#9c8f71'),
          cyl((0,.005,0),.008,.012,'#b0a892',(90,0,0)),
          ell((0,-.001,0),(.016,.010,.016),'#ede8dc')]
    shell=[box((0,0,.025),(.11,.124,.006),'#a39778'),box((0,.059,.001),(.11,.007,.049),'#7d715a')]
    for s in [-1,1]:
        tray+=[box((s*.0435,.087,-.001),(.005,.142,.036),'#928668'),
               box((s*.0445,.087,.017),(.005,.142,.001),'#b7ab8c')]
        shell+=[box((s*.052,0,0),(.006,.123,.050),'#827558'),
                box((s*.052,0,.028),(.005,.123,.0014),'#b4a88c')]
    block=[box((0,0,0),(.034,.034,.034),'#f2811f'),box((0,0,.017),(.033,.033,.001),'#ffa439')]
    return dict(title='Open the drawer and stow the cube',subject='sliding drawer and orange cube',
         action='Pull the white knob along the drawer rail. Release it, pick up the orange cube, and seat it inside the open tray.',
         notes='The drawer and cube have separate tracks. The tray is already partly open at the first frame. The rail direction and clearance are estimated from the cabinet and knob.',
         start=0,end=180,ref=0,span=1.12,tilt=40,lens=1.2,reach=.59,incline=28,robot='iiwa',mode='track',keys=keys,
         object_keys=p([[0,*pull[0][1:]]]+pull+[[180,*pull[-1][1:]]]),size=.016,
         size_keys=[[0,.016],[74,.016],[96,.034],[180,.034]],parts=tray,masks=[],
         fixtures=[fix(493.77/720,409.08/720,.025,a,shell,True),fix(428/720,464/720,.017,4,block,True,
             keys=p([[0,*cube[0][1:]]]+cube+[[180,*cube[-1][1:]]]))])

def connector():
    ang=65
    key=[[0,594,316,.030,48,1],[21,596,316,.030,54,1],[41,599,315,.030,66,1],
         [57,599,316,.030,57,1],[67,611,305,.047,55,0],[79,641,278,.072,53,0],
         [89,616,302,.046,61,0],[99,598,316,.030,67,1],[115,596,317,.030,79,1],
         [127,597,316,.030,84,1],[137,598,316,.030,71,1],[146,622,303,.049,65,0],
         [159,678,282,.086,57,0]]
    driver=axial(ang,[(0,.005,.0026,'#5b5654'),(.005,.054,.0038,'#c8b9a3'),(.054,.063,.010,'#ab984f'),
        (.063,.069,.020,'#ffe399'),(.069,.073,.023,'#3f7b6a'),(.073,.131,.022,'#2d9f89'),
        (.131,.143,.024,'#197460'),(.143,.147,.019,'#f3db9e')])
    for i in range(8):
        p=np.array(rotseg(.099,ang))
        phase=i*pi/4
        p+=.011*np.array([cos(phase),sin(phase)*cos(radians(ang)),sin(phase)*sin(radians(ang))])
        driver+=[cyl(p,.0024,.042,'#377263',(ang,0,0))]
    seat=[box((0,0,-.015),(.025,.040,.024),'#bcafa0'),box((0,0,-.003),(.017,.021,.003),'#393833'),
           box((0,0,-.001),(.009,.016,.002),'#c3bcb1'),box((0,.003,.0004),(.008,.002,.0009),'#3b3935')]
    for s in [-1,1]:
        seat+=[box((s*.0105,0,-.002),(.004,.031,.007),'#daced2'),
               cyl((s*.004,-.029,-.015),.0035,.024,'#564c41' if s==-1 else '#685d52',(90,0,0))]
    surround=[box((0,0,.002),(.22,.2,.005),'#d9d7d3'),ring((0,.051,.006),.019,.019,'#bdb4a3',.003),
              box((.044,-.045,.01),(.03,.09,.017),'#9c2722',(0,0,-24))]
    return dict(title='Release the tail-lamp connector',subject='green-handled driver and lamp connector',
        action='Set the driver tip under the connector catch, ease back, reseat the tip and withdraw.',
        notes='The connector remains fixed in a support in place of the bracing hand. Tip position at the recessed catch is inferred during occlusion. The clip stops before the camera turns into the trunk.',
        start=0,end=159,ref=100,span=.66,tilt=64,robot='iiwa',mode='tool',
        keys=points(960,540,key),size=.023,offset=rotseg(.113,ang),parts=driver,masks=[],
        fixtures=[fix(598/960,316/540,.03,-17,seat,True),fix(598/960,316/540,0,-17,surround)])

def shoe():
    ang=65
    keys=[[152,276,303,.084,55,0],[174,236,323,.053,58,0],[191,204,334,.036,57,1],
          [209,201,312,.036,60,1],[229,208,354,.035,55,1],[247,202,325,.036,61,1],
          [267,202,365,.034,55,1],[289,195,327,.036,61,1],[309,199,359,.035,55,1],
          [328,194,331,.036,61,1],[351,205,363,.035,57,1],[368,196,320,.036,60,1],
          [389,199,349,.035,54,1],[405,196,317,.036,61,1],[424,207,356,.034,56,1],
          [444,196,321,.036,61,1],[457,220,323,.050,59,0],[470,246,310,.076,54,0]]
    body=axial(ang,[(.002,.013,.038,'#f0e9df'),(.013,.020,.041,'#ccc7bb'),
        (.020,.029,.032,'#eeeeeb'),(.029,.039,.046,'#dcd9d4'),(.039,.048,.057,'#efeeec'),
        (.048,.169,.059,'#edeef3'),(.169,.193,.059,'#f9f9f9'),(.193,.198,.06,'#cfcfcf')])
    for d,w,c in [(.061,.006,'#8c98b9'),(.075,.002,'#abb3ce'),(.138,.008,'#788bac'),(.151,.003,'#8b9ebc'),(.158,.004,'#dedfe6')]:
        body+=[cyl(rotseg(d,ang),.0595,w,c,(ang,0,0))]
    for i in range(9):
        p=np.array(rotseg(.007,ang));t=2*pi*i/9
        p+=.016*np.array([cos(t),sin(t)*cos(radians(ang)),sin(t)*sin(radians(ang))])
        body+=[cyl(p,.008,.015,'#f9f8f5',(ang,0,0))]
    leather=[ell((0,0,.022),(.16,.27,.047),'#282924'),
             ell((0,0,.04),(.144,.253,.037),'#8d795d'),
             ell((0,0,.055),(.137,.234,.041),'#415251'),
             ell((-.011,.024,.078),(.093,.125,.027),'#272f34'),
             ell((-.011,.024,.087),(.076,.115,.014),'#161c22')]
    return dict(title='Brush the sneaker sidewall',subject='white shoe-care dispenser with brush head',
        action='Bring the applicator to the outer sidewall, make short overlapping strokes, then lift away.',
        notes='The shoe is held fixed at the reference pose. Contact strokes follow its photographed outer edge. A contact-dependent visual foam layer marks the processed strip.',
        start=152,end=470,ref=169,span=.404,tilt=68,robot='iiwa',mode='tool',
        keys=points(406,720,keys),size=.059,offset=rotseg(.108,ang),parts=body,masks=[],
        fixtures=[fix(.256,.562,.001,-29,leather),fix(200/406,334/720,.036,8,[],True,deposit='foam')])

def tape():
    keys=[[90,530,139,.072,-12,0],[107,599,186,.067,-10,0],[125,576,169,.045,-6,0],
        [142,554,170,.006,7,1],[161,545,161,.006,10,1],[179,537,165,.006,8,1],
        [194,539,171,.006,5,1],[216,545,163,.006,1,1],[234,546,168,.006,1,1],
        [248,534,123,.006,0,1],[259,532,76,.006,0,1],[269,533,49,.024,0,0]]
    r=(0,90,0)
    roller=[ring((0,0,.0435),.087,.054,'#a16b3e',.011,r),
            ring((0,0,.0435),.065,.055,'#e6dacf',.003,r),
            cyl((0,0,.0435),.016,.068,'#d9d8d6',r),
            cyl((.034,0,.0435),.019,.004,'#6d7678',r),
            cyl((-.034,0,.0435),.016,.004,'#848685',r),
            box((.033,-.009,.072),(.006,.017,.065),'#57616a',(15,0,0)),
            box((.012,-.017,.103),(.048,.017,.007),'#879095'),
            box((0,-.017,.114),(.022,.016,.024),'#455364')]
    for side in [-1,1]:
        for i in range(3):
            roller+=[ring((side*.027,0,.0435),.072+i*.005,.0005,'#b98454',.0007,r)]
    carton=[box((0,0,-.05),(.34,.36,.098),'#eeeae4'),box((0,0,.001),(.003,.36,.002),'#605652')]
    for side in [-1,1]:
        carton+=[box((side*.074,0,.001),(.044,.36,.002),'#b07b4a')]
        for j in range(6):carton+=[box((side*.024,-.155+j*.059,.001),(.021,.047,.002),'#4a468e')]
    return dict(title='Press tape onto the carton seam',subject='brown packing-tape roll',
        action='Lower the tape on the center seam, press at the initial contact, then roll toward the far edge.',
        notes='The selected interval starts after the carton is folded. A spindle bracket replaces the human through-core grasp. The contact stroke lays down a visible strip with a fixed supply-roll radius.',
        start=90,end=269,ref=179,span=.82,tilt=79,focus_z=.10,reach=.355,back=.24,out=.23,robot='iiwa',mode='tool',keys=points(960,540,[[f,x,y,z+.094,r,b] for f,x,y,z,r,b in keys]),
        size=.022,offset=[0,-.017,.114],parts=roller,masks=[],fixtures=[fix(532/960,162/540,.099,-2,carton),fix(544/960,176/540,.101,5,[],True,deposit='tape')])

def terminal():
    p=lambda keys:points(960,540,keys)
    def insert(c):
        pieces=[box((0,0,0),(.0115,.0115,.0115),c),box((0,.002,.0057),(.0115,.002,.001),'#67cc9c')]
        for x in [-.00275,.00275]:
            pieces+=[box((x,-.002,.00585),(.003,.0038,.0006),'#164638'),
                     cyl((x,.0045,.00588),.0025,.0006,'#c2bbb0')]
        return pieces
    block=insert('#37ab74')
    rail=[box((.006,0,-.001),(.004,.098,.012),'#e3eceb'),
          box((0,0,-.005),(.016,.099,.004),'#c2d0d4')]
    for i in range(8):
        rail+=[box((-.001,-.049+i*.014,.001),(.017,.002,.013),'#e2ebee')]
    for i in range(4):
        for a in insert('#37a672'):
            a[1][1]+=-.042+.014*i
            a[1][2]+=.0035
            rail.append(a)
    # Use a clamped strip, then register each destination to the same slot pitch.
    a=[[5,439,103,.011,4,1],[10,439,103,.011,4,1],[17,462,112,.049,10,1],
       [24,499,149,.043,20,1],[32,501,159,.014,20,1],[37,501,159,.014,20,1]]
    b=[[56,455,110,.011,7,1],[61,455,110,.011,7,1],[69,469,118,.048,15,1],
       [78,491,129,.041,20,1],[88,492,135,.014,20,1],[95,492,135,.014,20,1]]
    key=[[0,433,101,.030,4,0]]+a+[[41,501,159,.014,20,0],[46,480,137,.051,13,0],
         [51,455,110,.018,7,0]]+b+[[99,492,135,.014,20,0],[105,480,132,.052,16,0]]
    return dict(title='Load the terminal strip',subject='two green terminal blocks',
        action='Pick individual green inserts from the stock and seat them in adjacent empty pockets on the white strip.',
        notes='The strip is fixed in a nest instead of moving in the operator’s hand. The two picked inserts have independent object poses. The occluded seating depth is estimated from the neighboring inserts.',
        start=0,end=105,ref=0,span=.51,tilt=72,side=-1,reach=.45,robot='panda',mode='track',
        keys=p(key),finger_height=.025,object_keys=p([[0,*a[0][1:]]]+a+[[105,*a[-1][1:]]]),size=.0115,parts=block,masks=[],
        fixtures=[fix(520/960,206/540,.01,20,rail,True),fix(455/960,110/540,.011,7,insert('#36b47b'),True,
                keys=p([[0,*b[0][1:]]]+b+[[105,*b[-1][1:]]]))])

def pipe():
    key=[[61,683,123,.082,19,0],[79,631,115,.066,18,0],[94,591,113,.040,16,1],
         [116,589,114,.040,16,1],[145,587,110,.040,16,1],[181,588,114,.040,16,1],
         [210,591,111,.040,16,1],[225,629,103,.085,20,0],[238,606,104,.063,18,0],
         [250,589,114,.040,16,1],[271,586,111,.040,16,1],[283,588,112,.040,16,1],
         [297,621,125,.072,18,0],[314,675,144,.108,23,0]]
    r=(0,90,0)
    rotary=[cyl((0,0,.047),.094,.004,'#33373a',r),cyl((-.003,0,.047),.024,.002,'#858686',r),
            cyl((-.005,0,.047),.012,.004,'#25292d',r),
            cyl((.021,0,.047),.02,.042,'#979a96',r),cyl((.016,0,.047),.042,.015,'#56595e',r),
            ell((.047,.004,.050),(.062,.068,.062),'#a6a8a7'),
            box((.047,-.010,.049),(.054,.036,.049),'#878b8d')]
    for a,b,d,c in [(-.018,.026,.052,'#676f7a'),(.026,.043,.058,'#2e3042'),(.043,.133,.056,'#434361'),
                    (.133,.151,.055,'#30304b'),(.151,.169,.042,'#2e2e39'),(.169,.19,.021,'#27282d')]:
        l=(a+b)/2
        rotary+=[cyl((.047,-l*cos(radians(18)),.05+l*sin(radians(18))),d,b-a,c,(72,0,0))]
    for j in range(6):
        l=.126+j*.0035
        rotary+=[cyl((.047,-l*cos(radians(18)),.05+l*sin(radians(18))),.0565,.0014,'#2b2c3d',(72,0,0))]
    tube=[ring((0,0,0),.034,.166,'#bcbfc2',.002,r),ring((.081,0,0),.036,.005,'#d7dadc',.003,r),
          ring((-.08,0,0),.036,.006,'#deddd7',.003,r),
          box((-.022,0,-.016),(.052,.060,.011),'#595854'),
          ring((-.022,0,0),.042,.025,'#48484a',.004,r)]
    for s in [-1,1]:
        tube+=[box((-.022,s*.021,-.006),(.027,.007,.022),'#545458'),cyl((-.022,s*.022,.006),.006,.003,'#b8babc')]
    return dict(title='Finish the tube edge',subject='rotary wheel and chrome plumbing tube',
        action='Register the wheel to the exposed end, pause, lift off, and return for the second pass.',
        notes='A low saddle holds the tube where the operator braces it. The demonstrated contact schedule is retained. Material removal and spindle dynamics are omitted.',
        start=61,end=314,ref=223,span=.86,tilt=68,reach=.404,back=.29,out=.286,robot='panda',mode='tool',
        keys=points(960,540,key),size=.056,offset=[.047,-.091,.0795],parts=rotary,masks=[],
        fixtures=[fix(506/960,141/540,.023,16,tube,True),
                  fix(454/960,134/540,.002,38,[box((0,0,0),(.195,.16,.004),'#927855'),
                         box((-.047,0,.002),(.084,.119,.001),'#d4d9db')])])

def pen():
    ang=62
    key=[]
    for i,(x,y) in enumerate([(106,665),(102,666),(102,671),(108,670),(108,665),(104,665),
          (103,669),(106,670),(108,667),(105,664),(101,667),(104,669),(107,667),(105,665)]):
        key+=[[218+i*19,x,y,.004,83+2*sin(i*pi/4),1]]
    key+=[[476,104,667,.004,83,1],[485,116,642,.033,81,0],[497,159,522,.074,79,0],[513,209,399,.044,81,0],[532,215,366,.018,85,0]]
    pen=axial(ang,[(0,.003,.0015,'#942325'),(.003,.009,.0035,'#a92e28'),(.009,.015,.0064,'#882d26'),
        (.015,.019,.009,'#bcbdb6'),(.019,.062,.0096,'#cdcac4'),(.062,.084,.014,'#3c4349'),
        (.084,.105,.0096,'#d7d3cc'),(.105,.108,.012,'#912e25'),(.108,.148,.013,'#c53523'),
        (.148,.154,.012,'#a5251d')])
    for j in range(4):
        pen+=[cyl(rotseg(.066+j*.004,ang),.0144,.0016,'#64676c',(ang,0,0))]
    paper=[box((0,0,-.001),(.42,.55,.002),'#d8d6d3')]
    for j in range(3):
        for i in range(8):paper+=[ring((-.16+i*.039,-.191+j*.034,.0003),.016,.0005,'#b5b8bd',.0007)]
    marks=[fix(x/406,y/720,.002,0,[cyl((0,0,0),.005,.0004,'#9b322d')]) for x,y in [(80,683),(89,686),(86,676)]]
    return dict(title='Mark the printed worksheet',subject='silver pen with red cap',
        action='Fill the small circle on the bottom row, then lift and move to the next region on the worksheet.',
        notes='The photo preserves the printed guide dots. The stroke is confined to the selected lower-row mark. Tip samples inside the hand silhouette are estimated.',
        start=218,end=532,ref=412,span=.414,back=.10,out=.50,tilt=77,focus_z=.004,robot='panda',mode='tool',
        keys=points(406,720,key),finger_height=.028,size=.014,offset=rotseg(.072,ang),parts=pen,masks=[],
        fixtures=[fix(.5,.632,.002,4,paper),fix(104/406,667/720,.0035,0,[],True,deposit='ink')]+marks)

def fixture_parts(eid,g,frame,entry):
    """Persistent visible deposits, in the local frame of their support surface.

    Only the contact footprint is modeled. Each trace is clipped at lift-off and
    is independent of camera projection, so it stays attached in both views.
    """
    effect=entry.get('deposit')
    if effect=='ink':
        if frame<218:return []
        # Accumulate the circular pen strokes at the center of the lower guide.
        key=np.asarray(g['keys'],float)
        key=key[key[:,5]>.5]
        marks=[]
        for t in range(218,min(int(frame),476)+1,6):
            x=(float(np.interp(t,key[:,0],key[:,1]))*406-104)*.00093
            y=(667-float(np.interp(t,key[:,0],key[:,2]))*720)*.00091
            marks.append(cyl((x,y,.00008+(t-218)*.0000005),.0021,.0002,'#952729'))
        if frame>299:
            d=min(1.,(frame-299)/106)*.0061+.0004
            marks+=[cyl((0,0,.00028),d,.0001,'#8f2526')]
        return marks
    if effect=='foam':
        if frame<195:return []
        bubbles=[]
        # Patches remain on the photographed shoe as the bottle passes back over them.
        for t,x,y,d in [(195,0,0,15),(204,-6,8,12),(210,3,16,13),(221,1,-4,16),
                        (230,4,-16,13),(252,-6,-8,14),(276,1,-25,12),(291,-7,21,12),
                        (307,-6,10,9),(336,-3,-14,14),(360,-7,-20,11),(405,-6,15,14)]:
            a=min(1,(frame-t)/15)
            if a<=0:continue
            col='#e5e3e0' if y<0 else '#eeeae7'
            bubbles+=[ell((x*.001,y*.001,a*.003),(.001*d*a,.0014*d*a,.009*a),col)]
            for j in range(3):
                u=(x+d*.3*cos(j*2.1+t))*.001
                v=(y+d*.45*sin(j*2.1+t))*.001
                bubbles.append(ell((u,v,.006*a),(.005*a,.006*a,.006*a),'#eeedeb'))
        return bubbles
    if effect=='tape':
        if frame<142:return []
        key=np.asarray(g['keys'],float);key=key[key[:,5]>.5]
        # Use the farthest reached seam position up to the current frame.
        fvals=np.arange(142,frame+1)
        reach=176-540*float(np.min(np.interp(fvals,key[:,0],key[:,2])))
        length=max(.002,.000844*reach)
        return [part('box',[0,length*.5,0],[.054,length,.00065],'#b48248',opacity=.89),
                part('box',[.023,length*.5,.0004],[.002,length,.0002],'#ead1a0',opacity=.39)]
    return None
