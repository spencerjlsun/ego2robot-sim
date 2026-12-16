"""Image-space observations and tool geometry for internet/mobile interactions.
Each label below indexes the unretimed corpus clip. The camera fits and tool
dimensions use monocular priors. Object-relative anchors feed the shared 3D solver.
"""
from pathlib import Path
import numpy as np
import cv2
from math import sin,cos,pi,atan2,hypot,degrees
from functools import lru_cache

# Local X follows the grasp opening, local −Y follows the handle.
def body(kind, xyz, size, rgb, r=(0,0,0), wall=None, alpha=1):
    p=[kind,list(xyz),list(size),rgb,list(r)]
    if wall or alpha!=1: p+=[float(wall or .0018),float(alpha)]
    return p

def cylinder(x,y,z,r,h,rgb):
    return body('cyl',[x,y,z],[2*r,2*r,h],rgb)

def tube(a,b,diameter,color,kind='cyl'):
    u=np.subtract(b,a)
    return body(kind,(np.add(a,b)*.5).tolist(),[diameter,diameter,float(np.linalg.norm(u))],color,
                (0,degrees(atan2(hypot(*u[:2]),u[2])),degrees(atan2(u[1],u[0]))))
def fixture(u,v,z,yaw,parts,ego=False):
    return dict(at=[u,v,z,yaw],parts=parts,ego=ego)
def xyz(a):return np.asarray(a,dtype=np.float64)
def vel(d): return float(np.linalg.norm(d))
def keys(w,h,raw):
    return [[int(f),x/w,y/h,z,a,g]for f,x,y,z,a,g in raw]
def bowl(radius,height,inside=False):
    p=[]; outer='#b9b9b3'; dark='#8a8780'
    for i in range(6):
        g=(i+.5)/6
        D=2*radius*(.55+.45*np.sqrt(g))
        p.append(body('ring',(0,0,height*g),(D,D,height/5.8),outer if i%3 else dark,wall=.004))
    p+=[cylinder(0,0,0,radius*.65,.005,dark),
        body('ring',(0,0,height),[radius*2.03,radius*2.03,.006],'#d5d7d4',wall=.003)]
    if inside:
        p+=[cylinder(0,0,.034,radius*.8,.05,'#d4ba72')]
    return p

def pan():
    # Original utensil is long, flat and metallic, with a shallow oval tip.
    # Gripper closes across the shaft, normal to its longitudinal axis.
    p=[body('ellipsoid',[0,0,.004],[.057,.081,.010],'#b8b6a6',(17,0,0)),
       body('ellipsoid',[0,0,.007],[.044,.062,.006],'#8e8c83',(17,0,0)),
       tube([0,-.012,.005],[0,-.155,.117],.010,'#bab9b1'),
       tube([0,-.012,.010],[0,-.155,.122],.004,'#e5e7df'),
       tube([0,-.137,.104],[0,-.225,.174],.020,'#78796f'),
       tube([0,-.153,.116],[0,-.165,.126],.021,'#d9d5bc'),
       tube([0,-.225,.174],[0,-.233,.181],.022,'#c4baa6')]
    wok=bowl(.136,.099)
    for s in [-1,1]:
        for y in (-.032,.032):wok.append(tube((s*.133,y,.075),(s*.161,y,.085),.006,'#c9c9c6'))
        wok.append(tube((s*.161,-.032,.085),(s*.161,.032,.085),.007,'#a8aba6'))
    # Vary color, shape and orientation of the chopped ingredients deterministically.
    rng=np.random.default_rng(31)
    wok.append(cylinder(0,0,.027,.098,.037,'#99723f'))
    for k in range(55):
        t=(.618*k%1)*2*pi;r=.087*np.sqrt((k+1)/55.)
        wok.append(body('ellipsoid',(r*cos(t),r*sin(t),.045+rng.uniform(-.003,.006)),
                        (.021,.014,.013),str(rng.choice(['#829334','#e0bb7d','#925b33','#7c8a2e','#9fbe50','#d6bc9b'])),
                        (0,0,rng.uniform(-75,75))))
    path=[(413,525,350,.142,59,0),(431,530,342,.143,58,0),
          (440,535,331,.153,68,0),(446,530,371,.071,77,.8),
          (450,519,397,.051,84,1),(456,507,403,.051,95,1),
          (462,474,395,.052,94,1),(468,449,370,.060,82,1),
          (473,456,349,.078,78,1),(478,478,351,.080,79,1),
          (483,503,396,.053,98,1),(487,521,394,.051,100,1),
          (492,498,375,.055,95,1),(497,462,353,.066,86,1),
          (501,459,378,.056,84,1),(506,475,399,.054,85,1),
          (509,493,391,.054,89,1)]
    return dict(title='Stir vegetables in a wok',subject='Steel turner and wok',robot='ur5e',
                action='Raise the steel turner from the rim. Sweep along the inner wall, fold the vegetables inward and repeat.',
                notes='Isolates the final stir after a long pause. The wok is fixed at its burner. Chopped ingredients use an image transport model. No thermal or fluid dynamics.',
                start=413,end=509,ref=430,span=1.17,tilt=46,
                keys=keys(848,480,path),size=.020,offset=[0,-.182,.139],mode='tool',parts=p,fixtures=[fixture(487/848,378/480,.0,0,wok)],
                masks=[],dynamic=True,steady=True)

def _read(eid,k):
    src=Path(__file__).resolve().parents[2]/'corpus'/'clips'/(eid+'.mp4')
    c=cv2.VideoCapture(str(src))
    try:
        c.set(cv2.CAP_PROP_POS_FRAMES,k)
        ok,im=c.read()
        if not ok: raise ValueError((src,k))
        return im
    finally:c.release()

def poly(im,pts,d=0):
    m=np.zeros(im.shape[:2],np.uint8)
    cv2.fillPoly(m,[np.rint(pts).astype(np.int32)],255)
    if d:m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*d+1,2*d+1)))
    return m

def mix(base,fill,mask,blur=3):
    a=mask if not blur else cv2.GaussianBlur(mask,(0,0),blur)
    a=a[:,:,None].astype(np.float32)/255
    return np.clip(base*(1-a)+fill*a,0,255).astype(np.uint8)
def register(ref,src,frm,to):
    H=cv2.getPerspectiveTransform(np.float32(frm),np.float32(to)) if len(frm)==4 else cv2.getAffineTransform(np.float32(frm),np.float32(to))
    return (cv2.warpPerspective if len(frm)==4 else cv2.warpAffine)(src,H,ref.shape[1::-1],flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
@lru_cache(maxsize=8)
def clean_wok(eid):
    img=_read(eid,430)
    donor=register(img,_read(eid,407),[(306,263),(394,256),(389,390),(220,430)],[(311,330),(394,330),(388,475),(223,508)])
    left=poly(img,[(253,480),(308,365),(320,335),(390,330),(386,382),(346,423),(318,480)],6)
    img=mix(img,donor,left,3)
    donor=register(img,_read(eid,456),[(664,431),(739,396),(532,322)],[(659,423),(730,385),(528,316)])
    right=poly(img,[(511,295),(564,298),(605,377),(731,420),(784,480),(605,480),(575,408),(562,364)],4)
    # Use reference metal to continue the rim, leave the food at its recorded location.
    img=mix(img,donor,right,2)
    m=poly(img,[(536,330),(559,354),(621,409),(619,417),(552,366)],3)
    img=cv2.inpaint(img,m,4,cv2.INPAINT_TELEA)
    return img,left|right|m
def flow(im,k,u,v,rad,theta,tip,dx,dy):
    # A compact, boundary-tapered texture displacement conveying surface motion only.
    r=int(rad*1.3)
    x=max(int(u)-r,0);y=max(int(v)-r,0)
    patch=im[y:int(v)+r,x:int(u)+r]
    yy,xx=np.indices(patch.shape[:2],np.float32);a=xx+x-u;b=yy+y-v
    weight=np.maximum(1-((a/rad)**2+(b/rad)**2),0)**2
    local=np.exp(-((xx+x-tip[0])**2+(yy+y-tip[1])**2)/(.24*rad*rad))*weight
    t=weight*theta
    X=a*np.cos(t)-b*np.sin(t)+u-x-local*dx
    Y=a*np.sin(t)+b*np.cos(t)+v-y-local*dy
    out=im.copy()
    out[y:y+len(patch),x:x+patch.shape[1]]=cv2.remap(patch,X.astype(np.float32),Y.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    changed=np.zeros(im.shape[:2],np.uint8);changed[y:y+len(patch),x:x+patch.shape[1]]=(weight>.001)*255
    return out,changed
def tip_pos(plan,index,w,h):
    a=np.asarray(plan['keys'])
    return [np.interp(index,a[:,0],a[:,i])*s for i,s in [(1,w),(2,h)]]

def plate(eid,plan,frame_bgr,index):
    if eid=='gridai_02-06750':return mat_plate(eid,frame_bgr)
    if eid=='humyn_36258d50-01440':return spoon_plate(eid,frame_bgr)
    if eid=='gridai_06-02220':return marble_plate(frame_bgr)
    if eid=='humyn_af7435b8-00240':return bar_plate(frame_bgr)
    if eid=='galafinger_03-00000':return rail_plate(eid,frame_bgr)
    if eid=='axon_06-00029':return paper_plate(frame_bgr)
    if eid=='v6_whisk_batter':return egg_plate(eid,plan,index)
    if eid=='gridai_04-00720':
        clean,m=clean_wok(eid)
        if index<446:return clean.copy(),m.copy()
        tip=tip_pos(plan,index,848,480)
        last=tip_pos(plan,index-4,848,480)
        out,q=flow(clean,index,482,382,52,(index-446)*.036,tip,*np.subtract(tip,last))
        return out,m|q
    return frame_bgr.copy(),np.zeros(frame_bgr.shape[:2],np.uint8)

def build(eid,spec,meta):
    return {'gridai_04-00720':pan,'axon_06-00029':paper,'v6_whisk_batter':whisk,
        'gridai_02-06750':scrub,'humyn_36258d50-01440':spoon,'gridai_06-02220':broom,
        'humyn_af7435b8-00240':ice,'galafinger_03-00000':press}[eid]()

def paper():
    # A crease is a hinge proxy. Place its supporting leaf independently so
    # that the paper cannot slide across the desk as the wrist rises.
    span=.416;tilt=80; lens=2.10; ar=720/406; h=.012;dy=.108
    T=np.deg2rad(tilt); st=np.sin(T);ct=np.cos(T)
    zoff=(.618-.5)*ar/lens
    depth=lens*span*st/(st+zoff*ct)
    local=depth*(.49-.5)/lens
    pf=[];tr=[];ok=[]
    for f in range(0,111,2):
        angle=np.interp(f,[0,9,16,21,26,32,40,48,58,110],[0,1,15,37,71,108,152,170,178.5,178.5])
        a=np.deg2rad(angle);dz=dy*sin(a)
        dep=depth-dz*st
        u=.5+lens*(local+dy*cos(a))/dep
        v=.5+lens*(depth*zoff-dz*ct)/dep/ar
        pf.append([f,u,v,h+dz,0,1]);ok.append([f,.49,.618,h,0,1])
        tr.append([f,0,-angle,0])
    # A compliant tab provides thickness for parallel pads at the edge.
    ll=.300
    sheet=[body('box',[dy/2,0,0],[dy,ll,.001],'#b7b2bc'),
           body('box',[dy*.13,0,.00055],[dy*.25,ll,.0002],'#b1adb6'),
           body('box',[dy*.022,0,.00070],[.004,ll,.0002],'#a9a3ab'),
           body('box',[dy,0,.001],[.017,.030,.003],'#c5c4bd')]
    support=[body('box',[-dy/2,0,0],[dy,ll,.0012],'#a29ca5'),
             body('box',[-.001,0,-.0001],[.0015,ll,.0009],'#aea8b1')]
    for s in [-1,1]:
        support+= [body('box',[-dy,s*.119,-.003],[.023,.019,.007],'#4b535b'),
                   body('box',[-dy-.011,s*.119,.001],[.005,.019,.009],'#747374')]
    return dict(title='Fold a sheet lengthwise',subject='Creased white paper',robot='ur5e',
        action='Retain the left panel, raise the free right edge, turn it over the crease and lay it against the retained panel.',
        notes='First visible lengthwise fold. A fixed backing and two edge stops replace the supporting hand. Two thin leaves approximate the crease, with a small tab for the gripper.',
        start=0,end=110,ref=0,span=span,tilt=tilt,lens=lens,focus_z=h,incline=43,keys=pf,object_keys=ok,
        tilt_keys=tr,size=.016,mode='track',offset=[0,0,.006],fixtures=[fixture(.49,.618,h,0,support,True)],parts=sheet,masks=[])
def paper_plate(im):
    h,w=im.shape[:2];y,x=np.indices((h,w),np.float32)
    # Preserve the original seam and continue its straight grain behind paper.
    # Narrower donor cross-sections prevent a mirrored seam.
    X=190+(x-190)/(1+np.maximum(0,y-265)*.00195)
    Y=np.where(y<=265,y,np.where(y<506,530-y,y-482))
    skin=cv2.remap(im,X,Y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    gain=(1-.32*np.clip((y-310)/395,0,1))[:,:,None]
    skin=(skin.astype(np.float32)*gain).astype(np.uint8)
    m=poly(im,[(75,272),(309,272),(303,395),(406,513),(406,720),(0,720),(0,491),(60,428)],9)
    # Do not extrapolate the clutter beyond the field of the source desk.
    m[417:]=255
    return mix(im,skin,m,7),m

def whisk():
    # Curved stainless whisk wires. Each is an independent, closed bow.
    l=np.array([0.,-.093,.071]);unit=l/vel(l)
    perp=np.cross(unit,[1.,0,0]);tip=np.array([0.,.014,.005])
    p=[]
    for j in range(4):
        a=pi*j/4;direction=cos(a)*np.array([1.,0,0])+sin(a)*perp
        for s in (-1,1):
            old=tip
            for t in np.linspace(.1,1,10):
                q=(1-t)*tip+t*l+s*direction*.030*sin(pi*t**.68)**.69
                p.append(tube(old,q,.0021,'#d9dacc' if j%2 else '#8e8e82'))
                old=q
    p+=[tube(l-unit*.005,l+unit*.010,.025,'#b8b6aa'),tube(l+unit*.010,l+unit*.126,.021,'#565653'),
        tube(l+unit*.119,l+unit*.127,.022,'#dbd9d3')]
    # Anchor observed path segments either side of the camera edit, easing
    # the rapid human whisk cycles to a robot-feasible sweep radius.
    path=[(0,682,229,.128,73,0),(9,602,240,.109,72,0),(19,528,285,.048,74,1)]
    for f in range(23,157,4):
        k=(f-23)/33*2*pi
        path.append((f,501+74*sin(k),254+49*cos(k),.045+.003*sin(k+.8),76+4*sin(k),1))
    path += [(164,490,231,.064,74,1),(171,475,174,.111,70,.4),(180,502,161,.139,68,0),(196,571,171,.143,68,0)]
    glass=bowl(.137,.088,True)
    for v in glass:
        if v[0]=='ring':v[3]='#c7d0c6';v[6]=.45
    return dict(title='Whisk flour and egg into batter',subject='Wire whisk and glass bowl',robot='ur5e',
        action='Lower the wire whisk into the egg mixture, stir on overlapping circuits, then raise the whisk from the batter.',
        notes='Four wire bows and a fixed glass bowl. Source images from both sides of the edit provide the ingredient textures. Surface motion and colour blending proxy the mix.',
        start=0,end=196,ref=0,span=.415,tilt=67,focus_z=.044,keys=keys(854,480,[(f,x,y,z,a-24,g)for f,x,y,z,a,g in path]),
        mode='tool',offset=(l+unit*.037).tolist(),size=.021,parts=p,fixtures=[fixture(514/854,248/480,0,0,glass)],
        dynamic=True,steady=True,masks=[])
@lru_cache(maxsize=3)
def clean_egg(eid):
    im=_read(eid,0)
    m=poly(im,[(575,0),(760,0),(765,45),(715,56),(673,27),(660,25),(628,58),(583,54)],3)
    donor=im[:,::-1].copy()
    donor=np.roll(donor,170,axis=1)
    border=poly(im,[(587,0),(767,0),(778,55),(676,49),(646,17),(592,64)],6)
    clean=mix(im,donor,border,3)
    egg=_read(eid,173)
    yy,xx=np.indices(im.shape[:2],np.float32);x=xx-509;y=yy-256
    # Get the unoccluded sector of the actual smooth batter.
    r=np.sqrt(x*x+1.35*y*y);a=np.arctan2(y*1.16,x)
    u=492-np.maximum(r,12)*(.70+.22*np.cos(3*a))
    v=230+.68*r*np.sin(a)+.12*x
    smooth=cv2.remap(egg,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    alpha=np.clip((226-r)*.067,0,1)
    return clean,smooth,m|border,alpha
def egg_plate(eid,plan,i):
    clean,smooth,m,alpha=clean_egg(eid)
    t=min(1,max(0,(i-22)/104))
    layer=mix(clean,smooth,np.uint8(255*alpha*t*t*(3-2*t)),0)
    if i<19:return layer,m
    tip=tip_pos(plan,i,854,480);previous=tip_pos(plan,i-4,854,480)
    d=np.subtract(tip,previous)*.69
    weight=np.clip((174-i)/15,0,1)
    out,q=flow(layer,i,506,253,195,min(99,i-19)*.017+.34*sin((i-19)*.19),tip,*(weight*d))
    return out,m|q

def scrub():
    # The source brush has a pointed red cap, a small grip arch and
    # conventional bristle rows. Keep the bristle tips on the coir plane.
    p=[body('box',(0,-.012,.029),(.048,.092,.013),'#d72216'),
       body('ellipsoid',(0,.032,.029),(.048,.065,.015),'#eb2519'),
       body('box',(0,-.012,.036),(.043,.091,.003),'#ff4a23'),
       body('ellipsoid',(0,.031,.036),(.043,.059,.004),'#fc4220')]
    for x in np.linspace(-.019,.019,5):
        for y in np.linspace(-.052,.054,12):
            if y>.044 and abs(x)>.013:continue
            p.append(tube([x,y,.023],[x*1.14,y*1.06,0],.0079,'#a9211d' if y>.02 else '#e43e25'))
    p.extend([tube([0,-.042,.036],[0,-.032,.064],.016,'#cd2215'),
              tube([0,.040,.036],[0,.030,.064],.016,'#cd2215'),
              tube([0,-.032,.064],[0,.030,.064],.020,'#e92f16','capsule'),
              tube([0,-.033,.073],[0,.030,.073],.002,'#f85b3d')])
    observed=[(287,507,272,-6),(298,461,392,-2),(308,482,277,-2),(319,452,407,-3),(332,501,276,-2),
              (342,473,383,3),(349,497,303,8),(360,468,402,7),(373,534,259,-1),(387,451,410,6),
              (400,511,268,4),(412,433,393,8),(425,510,269,8),(438,450,394,5),(449,540,249,-5)]
    path=[(f,x,y,.015,r,1) for f,x,y,r in observed]
    mat=[body('box',(0,0,.007),(.395,.722,.014),'#7b5234'),
         body('box',(-.055,0,.014),(.11,.722,.0015),'#983d31')]
    for x in np.linspace(-.195,.195,32):
        mat.append(body('box',(x,0,.0145),(.002,.72,.0008),'#603821'))
    pot=[body('ring',(0,0,.071),(.26,.26,.14),'#a93817',wall=.006)]
    return dict(title='Scrub a coir mat',subject='Red hand brush and damp coir mat',robot='ur5e',
        action='Drive the brush along the wet stripe, reverse at each end and shift toward the far edge of the mat.',
        notes='Stroke reversals follow the visible red cap. Motion normal to the surface is suppressed. Coir and the white powder use the reference texture.',
        start=287,end=449,ref=389,span=.925,tilt=79,keys=keys(960,540,path),size=.020,offset=[0,0,.064],mode='tool',
        parts=p,fixtures=[fixture(386/960,198/540,0,-32,mat),fixture(.126,.095,0,0,pot),
            fixture(.738,.481,0,0,[cylinder(0,0,.005,.044,.010,'#6b103a')])],masks=[])
def mat_plate(eid,im):
    # A frame after the last stroke reveals the occluded bottom of the mat.
    donor=register(im,_read(eid,553),[(5,308),(425,492),(667,234),(544,248)],[(88,321),(453,518),(709,260),(595,272)])
    m=poly(im,[(210,540),(232,463),(318,420),(395,405),(426,349),(483,344),(515,407),(547,478),(609,538)],6)
    donor2=register(im,_read(eid,553),[(5,308),(425,492),(654,80)],[(88,322),(457,532),(685,80)])
    out=mix(im,donor2,m,4)
    # Patterned tile continues below the lower corner.
    corner=poly(im,[(200,540),(208,510),(290,446),(391,487),(428,540)],1)
    patch=register(im,im,[(166,445),(230,515),(209,480)],[(269,471),(318,540),(311,506)])
    out=mix(out,patch,corner,5)
    right=poly(im,[(463,536),(510,436),(604,536),(598,540)],4)
    out=mix(out,np.roll(im,(-1,-108),axis=(0,1)),right,4)
    edge=poly(im,[(308,540),(334,513),(380,497),(482,540)],3)
    out=mix(out,np.roll(out,103,axis=1),edge,3)
    return out,m|corner|right|edge

def station(width,depth,top):
    # Legs support the countertop at the mobile mount height of 0.75 m.
    p=[body('box',(0,0,0),(width,depth,.044),top),
       body('box',(0,0,-.035),(width-.04,depth-.04,.026),'#4e5457')]
    for i in (-1,1):
        for j in (-1,1):
            p.append(body('box',(i*(width/2-.04),j*(depth/2-.04),-.388),(.044,.044,.680),'#50565a'))
    return p

def spoon():
    p=[body('ellipsoid',[0,.064,0],[.044,.063,.011],'#d3d2ca',(2,0,0)),
       body('ellipsoid',[0,.064,.002],[.039,.056,.008],'#858582',(2,0,0)),
       body('ellipsoid',[-.008,.073,.005],[.011,.024,.002],'#f9faf8',(3,0,9)),
       body('ellipsoid',[.014,.068,.004],[.004,.026,.0018],'#e8edea',(3,0,-7)),
       tube([0,.043,.001],[0,.021,.006],.006,'#d1cfcc'),
       body('box',[0,.002,.005],[.009,.045,.003],'#a7a6a4'),
       body('ellipsoid',[0,-.027,.005],[.014,.076,.0043],'#dad8d7'),
       body('ellipsoid',[0,-.033,.006],[.011,.06,.0028],'#999895'),
       tube([-.003,.036,.005],[-.004,-.051,.007],.0016,'#f3f2ea')]
    # Tray with low rim and the three glasses already collected.
    tray=[cylinder(0,0,.004,.202,.008,'#291f20'),body('ring',(0,0,.015),(.409,.409,.027),'#332a2c',wall=.006)]
    for x,y,r in [(-.05,-.023,True),(.074,-.045,False),(.012,-.111,False)]:
        tray.extend([body('ring',(x,y,.063),(.085,.085,.108),'#b5bcb8',wall=.0028,alpha=.45),
                     body('ring',(x,y,.118),(.086,.086,.003),'#dfdfdb',wall=.0024,alpha=.7),
                     cylinder(x,y,.016,.036,.011,'#878885')])
        if r:tray.append(cylinder(x,y,.029,.038,.021,'#922320'))
    napkin=[body('box',(0,0,.003),(.116,.061,.006),'#932015'),
            body('box',(0,.009,.010),(.116,.058,.009),'#b23820',(0,0,-4))]
    # Base comes to rest before pad closure so the transfer is world-fixed.
    path=[(284,616,340,.132,58,0),(295,695,235,.121,59,0),(304,733,155,.084,58,0),
          (312,749,150,.033,59,0),(316,749,150,.021,59,.13),(323,749,150,.021,59,1),
          (332,749,150,.021,59,1),(340,722,129,.094,55,1),(346,639,152,.145,54,1),
          (352,540,231,.124,51,1),(358,491,265,.058,51,1),(362,488,267,.014,52,1),
          (365,488,267,.014,52,1),(370,488,267,.018,52,0),(376,526,219,.093,56,0),(383,636,179,.139,61,0)]
    return dict(title='Collect a spoon on a service tray',subject='Teaspoon, rolled napkin and service tray',robot='mobile_panda',
        action='Dock beside the setting, pinch the exposed spoon handle, clear the tray lip, and release above the empty sector.',
        notes='Final transfer after glass collection. The napkin provides clearance for pinch access. The occupied sector of the service tray is kept clear.',
        start=284,end=383,ref=359,span=.715,tilt=74,focus_z=.022,incline=44,reach=.44,
        mobile=[[284,-.032,.012,1.5],[306,0,0,0],[383,0,0,0]],
        keys=keys(960,540,path),mode='carry',size=.009,offset=[0,0,.005],parts=p,
        fixtures=[fixture(367/960,356/540,0,0,tray),fixture(754/960,156/540,0,-32,napkin),
                  dict(fixture(.5,.5,-.022,0,station(.660,.679,'#797069')),fixed_world=True)],masks=[])
def spoon_plate(eid,im):
    earlier=_read(eid,347)
    tray=register(im,earlier,[(47,359),(338,77),(499,374),(301,503)],[(98,372),(374,94),(549,407),(339,519)])
    m=poly(im,[(369,176),(445,152),(536,154),(630,200),(649,267),(636,341),(534,340),(468,291),(375,230)],6)
    out=mix(im,tray,m,3)
    # A second donor exposes the linen and chair outside the circular tray.
    chair=register(im,earlier,[(579,425),(808,303),(704,156)],[(634,431),(843,321),(751,151)])
    k=poly(im,[(595,232),(675,230),(769,271),(876,325),(959,426),(959,540),(844,540),(805,415),(677,333),(627,316)],7)
    out=mix(out,chair,k,4)
    edge=poly(im,[(777,263),(958,180),(958,540),(866,540),(796,389),(722,338)],5)
    floor=np.roll(earlier,(-10,164),axis=(0,1))
    # Continue the pale upholstery across the sleeve.
    floor=register(im,earlier,[(647,427),(779,354),(851,466)],[(731,349),(935,234),(979,536)])
    out=mix(out,floor,edge,4)
    v=poly(im,[(681,379),(719,333),(769,363),(763,400),(707,408)],3)
    out=mix(out,np.roll(out,-91,axis=1),v,5)
    return out,m|k|edge|v

def broom():
    # Offset describes the full floor-to-grip height on the mobile Panda.
    p=[body('box',(0,0,.042),(.162,.026,.017),'#d51c49'),
       body('ellipsoid',(0,0,.050),(.163,.029,.020),'#f72456'),
       tube((0,0,.038),(0,-.016,.098),.029,'#c61e49'),
       tube((0,-.016,.098),(0,-.164,.926),.016,'#ed2d59'),
       tube((0,-.144,.815),(0,-.162,.921),.022,'#b51b41'),
       tube((0,-.162,.921),(0,-.164,.928),.023,'#ff4267')]
    for j,x in enumerate(np.linspace(-.079,.079,32)):
        for s in [-1,1]:
            p.append(tube([x,.006*s,.037],[x*1.13,.018*s,.001],.0058,
                          ['#e72256','#ff4167','#dd1546'][j%3]))
    # Observed head centre and azimuth from the pink head, excluding shaft.
    # Compress large reversals to limit the tangential speed of the handle.
    raw=[(0,478,246,47),(9,436,289,53),(18,320,307,76),(25,249,333,93),(36,363,325,76),
         (45,425,303,51),(55,420,314,55),(62,378,296,65),(73,296,295,87),(83,391,332,64),
         (90,424,318,46),(100,335,273,68),(109,272,303,86),(115,315,325,82),(126,455,298,53),
         (132,392,275,59),(144,220,312,88),(152,301,325,77)]
    path=[(f,x,y,-.749,r,1) for f,x,y,r in raw]
    return dict(title='Sweep a marble floor',subject='Pink push broom on marble',robot='mobile_panda',
        action='Move the mobile base slowly forward. Sweep from side to side, rotating the head at each reversal to maintain floor contact.',
        notes='Lateral reversals are fitted to the pink brush head. The handle length matches a mobile mount above floor level. The floor is a stabilized photographic patch.',
        start=0,end=152,ref=29,span=1.32,tilt=84,lens=1.82,focus_z=-.749,reach=.48,
        mobile=[[0,0,0,0],[65,.058,.009,1],[152,.132,.024,2.6]],
        keys=keys(854,480,path),size=.022,offset=[0,-.153,.865],mode='tool',parts=p,masks=[])
def marble_plate(im):
    y,x=np.indices(im.shape[:2],np.float32)
    # Match the dominant marble veins along the seam in front of the worker.
    X=x+np.maximum(y-236,0)*.34
    Y=np.where(y<243,y,243-(y-243)*.58)
    Y=np.maximum(Y,90+np.clip((x-560)*.59,0,108))
    donor=cv2.remap(im,X,Y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    m=poly(im,[(221,264),(266,264),(302,306),(478,313),(546,397),(693,350),(727,367),(640,407),(574,467),(591,480),(195,480),(288,366),(222,364)],7)
    m|=poly(im,[(626,389),(653,390),(783,480),(732,480)],4)
    return mix(im,donor,m,7),m

def scoop_shell():
    # Tapered open stainless steel scoop with a half-elliptic cross section.
    p=[];v=[];faces=[]
    rows=[(.024,.011,.009,.005),(.035,.035,.027,.006),(.051,.045,.035,.008),
          (.105,.048,.039,.008),(.156,.044,.035,.004),(.188,.035,.027,-.004)]
    n=17
    for j,(y,w,h,z) in enumerate(rows):
        for k,t in enumerate(np.linspace(-pi/2,pi/2,n)):
            v.append([w*sin(t),y,z-h*cos(t)])
            i=len(v)-1
            if j and k:
                faces.extend([[i-n-1,i-n,i],[i-n-1,i,i-1]])
    # Duplicate with reverse winding for the dark underside on a thin shell.
    p.append(['mesh',[0.,0.,0.],[1,1,1],'#b9b9b3',[0,0,0],0.,1.,v,faces])
    p.append(['mesh',[0.,0.,-.001],[1,1,1],'#7d817f',[0,0,0],0.,1.,v,[a[::-1]for a in faces]])
    for row in [0,len(rows)-1]:
        for k in range(n-1):
            idx=row*n+k;p.append(tube(v[idx],v[idx+1],.0032,'#efeee5'))
    for k in [0,1,6,11,15,16]:
        for j in range(len(rows)-1):
            idx=j*n+k;p.append(tube(v[idx],v[idx+n],.0024,'#dbdad1' if k in [0,6,16] else '#8f918e'))
    p.extend([tube((0,-.068,0),(0,.031,0),.024,'#949894'),
              tube((0,-.054,.011),(0,.023,.011),.004,'#d9dbd1'),
              tube((0,.011,0),(0,.019,0),.026,'#dfded7'),
              tube((0,-.067,0),(0,-.059,0),.026,'#b7b6ae')])
    return p

def ice():
    # Use a single coordinate system tied to the rim of the receiving tin.
    # The scoop rotates about the grasp. Cube keyframes then follow the scoop
    # before a short transfer to a packing pattern at the bottom of the tin.
    from scipy.spatial.transform import Rotation
    W,H=960,540;span=.837;tilt=60;lens=1.92
    st=sin(pi*tilt/180);ct=cos(pi*tilt/180)
    u,v,z=462/W,308/H,.126
    a=(v-.5)*H/W/lens;d=lens*span*st/(st+a*ct)
    q=(u-.5)*d/lens
    def point(delta):
        X,Y,Z=delta;depth=d+ct*Y-st*Z
        return [.5+lens*(q+X)/depth,.5+lens*(a*d-st*Y-ct*Z)/depth*W/H,z+Z]
    cup=[cylinder(0,0,.006,.036,.010,'#777770'),cylinder(0,0,.010,.034,.004,'#595a56')]
    for k in range(8):
        r=.073+k*.0019
        cup.append(body('ring',(0,0,.011+.015*k),(r,r,.016),'#868783' if k%3 else '#a5a5a0',wall=.0028))
    cup+=[body('ring',(0,0,.123),(.089,.089,.005),'#e1e1d8',wall=.003),
          body('ring',(0,0,.116),(.087,.087,.003),'#7b7872',wall=.0019)]
    fixtures=[fixture(*point((0,0,-z)),0,cup,True),
              dict(fixture(.5,.5,-.022,0,station(.690,.764,'#85847f')),fixed_world=True),
              fixture(.52,.63,-.001,-39,[body('box',(0,0,0),(.212,.304,.003),'#148792')])]
    K=[
        # film frame, x / y / z of the free end of the scoop w.r.t. the rim, pitch
        (44,.146,-.051,.102,0),(54,.112,-.036,.083,0),(61,.063,-.013,.061,-1),
        (69,.027,.001,.042,-4),(75,.008,.004,.036,-9),(81,.004,.003,.030,-22),
        (89,.003,.000,.031,-42),(94,.004,.000,.033,-45),(98,.023,.003,.046,-33),
        (104,.065,.009,.071,-8),(111,.135,-.023,.109,0)]
    labels=np.array(K)
    path=[];roll=[]
    cubes=[(-.021,.161,-.007),(.011,.164,-.009),(.001,.139,.002),(-.017,.118,-.007),
           (.016,.116,-.002),(.004,.098,.004),(-.018,.077,-.003),(.017,.068,-.004),(.002,.049,.000)]
    land=[(-.014,.012,-.089),(.014,.012,-.089),(.003,-.014,-.087),(-.015,.012,-.062),
          (.014,.015,-.062),(.001,-.012,-.059),(-.014,.010,-.035),(.014,.012,-.035),(.002,-.013,-.031)]
    tracks=[[] for _ in cubes]
    for f in range(44,112):
        x,y,h,angle=[np.interp(f,labels[:,0],m) for m in labels.T[1:]]
        R=Rotation.from_euler('xyz',[angle,0.,90],degrees=True).as_matrix()
        tip=np.array([x,y,h]);grip=tip-R@np.array([0,.188,-.031])
        path.append([f,*point(grip),90,1]);roll.append([f,angle,0.,0.])
        for j,start in enumerate(cubes):
            t=np.clip((f-75-1.65*j)/4,0,1)
            exit=np.array([start[0]*.58,.194,-.024])
            pos=grip+R@(np.array(start)*(1-t**1.6)+exit*t**1.6)
            a1=np.clip((f-79-1.65*j)/4.4,0,1)
            pos=pos*(1-a1*a1)+np.array(land[j])*a1*a1
            tracks[j].append([f,*point(pos),float(j*36+t*12),1])
    for j,track in enumerate(tracks):
        col=['#ecf0ec','#e3ebec','#cbd8db'][j%3]
        part=[body('box',(0,0,0),(.021,.023,.021),col,(3*j,8,j)),
              body('ellipsoid',(0,0,0),(.026,.025,.025),'#e4eeed',(0,0,0),alpha=.56)]
        fixtures.append(dict(keys=track,parts=part,ego=True))
    return dict(title='Tip ice into a shaker',subject='Steel ice scoop and mixing tin',robot='mobile_panda',
        action='Bring a loaded scoop to the clamped tin. Lower the lip over the rim, tip the scoop, then level it and withdraw.',
        notes='The mobile mount docks before pouring. The supporting hand is replaced by a fixed tin. The scoop has an open shell with a pivot at the grasp. Ice follows scripted paths into the cup.',
        start=44,end=111,ref=66,span=span,tilt=tilt,lens=lens,focus_z=z,reach=.43,incline=43,
        mobile=[[44,-.018,.011,1.4],[61,0,0,0],[111,0,0,0]],
        keys=path,tilt_keys=roll,tool_tilt=roll,size=.024,mode='track',parts=scoop_shell(),fixtures=fixtures,masks=[])

def bar_plate(im):
    # Continue the rubber mat behind the occlusion using samples from its
    # exposed left side. The bottles and the inverted glasses are untouched.
    y,x=np.indices(im.shape[:2],np.float32)
    t=np.clip((x+y*.2-475)/245,0,1)[:,:,None]
    mat=np.clip(np.array([177,160,10])*(1-t)+np.array([112,94,12])*t,0,255)
    texture=cv2.GaussianBlur(np.random.default_rng(92).normal(0,6.5,y.shape).astype('float32'),(0,0),1.9)
    mat=np.uint8(np.clip(mat+texture[:,:,None],0,255))
    m=poly(im,[(382,349),(404,325),(416,265),(543,226),(655,238),(708,262),(447,480),(385,401)],4)
    out=mix(im,mat,m,7)
    # Tile and adjacent pale floor remain real. Rebuild only the narrow strips
    # hidden by wrists and the two short segments of counter trim.
    right=poly(im,[(694,229),(768,270),(960,372),(960,540),(858,518),(752,438),(695,389),(633,355),(637,307)],7)
    tile=cv2.remap(im,np.clip(798+(x-680)*.16,801,842),np.clip(435+(y-339)*.13,420,451),cv2.INTER_LINEAR)
    out=mix(out,tile,right,6)
    stripe=poly(im,[(604,365),(720,258),(812,302),(946,354),(959,391),(959,515),(890,501),(765,413),(690,367)],6)
    out=mix(out,tile,stripe,5)
    left=poly(im,[(411,418),(480,483),(466,540),(390,540),(395,466)],3)
    donor=np.roll(im,72,axis=1)
    out=mix(out,donor,left,4)
    # Preserve three different materials at the bevel of the counter.
    for color,off,w in [((111,109,107),14,30),((64,61,56),8,21),((185,185,180),6,4),((36,35,38),0,7)]:
        cv2.line(out,(402+off,523),(721+off,236),color,w,cv2.LINE_AA)
    cv2.line(out,(388,409),(449,477),(166,166,166),13,cv2.LINE_AA)
    cv2.line(out,(388,409),(449,477),(219,216,210),5,cv2.LINE_AA)
    out=mix(out,cv2.GaussianBlur(out,(0,0),2),cv2.dilate(m|left|right|stripe,np.ones((41,41),np.uint8)),4)
    return out,m|left|right|stripe

def press():
    # Source f371 shows a small flat tab at the end of a bright rod.
    # Use a single tab engagement as the observable goal, without assuming a
    # state change of the full machine behind the plate.
    slider=[body('box',[0,0,0],[.034,.029,.009],'#a19d92'),
            body('box',[.006,0,.0048],[.020,.029,.001],'#bcbdb6'),
            cylinder(-.006,0,.0049,.0036,.001,'#373735'),
            cylinder(-.006,0,.0055,.0017,.001,'#8c8981')]
    machine=[body('box',(0,0,-.403),(.520,.245,.674),'#30506b'),
             body('box',(0,0,-.735),(.569,.268,.030),'#2e3740'),
             body('box',(0,0,-.037),(.587,.279,.066),'#204569'),
             body('box',(0,0,-.002),(.572,.261,.012),'#787876'),
             body('box',(0,.034,.038),(.341,.106,.064),'#777574'),
             body('box',(0,.022,.079),(.349,.108,.019),'#989991'),
             body('box',(0,.054,.098),(.346,.037,.017),'#696b69'),
             tube((-.25,-.015,.090),(.161,-.015,.090),.012,'#b7bab5')]
    for s in (-1,1):
        machine+=[cylinder(s*.250,.055,.147,.024,.291,'#838888'),
                  cylinder(s*.250,.055,.012,.035,.011,'#555652')]
    machine.append(body('box',(0,.083,.277),(.516,.084,.064),'#2b4352'))
    # Camera stabilization removes the apparent large human head motion.
    # Align the single gripper to the end tab and constrain the short slide.
    path=[(314,378,415,.192,22,0),(330,424,354,.153,25,0),(341,456,320,.122,30,0),
          (350,457,275,.111,32,0),(358,432,223,.099,32,.08),
          (364,427,216,.097,32,1),(375,427,216,.097,32,1),
          (396,451,204,.097,32,1),(414,457,201,.097,32,1),
          (439,457,201,.097,32,1),(454,457,201,.097,32,.90),(462,461,213,.102,32,0),
          (470,483,291,.133,30,0),(483,512,347,.162,26,0)]
    return dict(title='Align a carriage tab',subject='Metal tab on a linear guide',robot='mobile_panda',
        action='Approach the guide, capture the small end tab, align it along the rail, pause and release.',
        notes='The visible end tab is tracked in a stabilized view. A constrained short slide is estimated from the approach and hold. The rest of the machine stays fixed.',
        start=314,end=483,ref=347,span=.958,tilt=47,focus_z=.090,side=-1,
        mobile=[[314,-.086,-.019,-3.4],[332,-.034,-.011,-1.1],[351,0,0,0],[483,0,0,0]],
        keys=keys(960,540,path),size=.034,offset=[0,0,.004],mode='carry',parts=slider,
        fixtures=[dict(fixture(539/960,217/540,0,32,machine),fixed_world=True)],masks=[])
def rail_plate(eid,im):
    donor=register(im,_read(eid,334),[(381,396),(593,197),(529,345)],
                  [(443,354),(708,170),(615,330)])
    m=poly(im,[(383,422),(431,353),(450,302),(516,286),(543,350),(494,421),(427,465)],3)
    out=mix(im,donor,m,5)
    # Reuse the unoccluded lower stretcher and floor for the bottom strip.
    low=poly(im,[(214,540),(307,456),(366,389),(420,363),(477,393),(505,414),(589,447),(634,540)],8)
    x,y=np.meshgrid(np.arange(960,dtype=np.float32),np.arange(540,dtype=np.float32))

    ledge=cv2.remap(im,np.minimum(850,np.maximum(563,x+133)),np.maximum(160,y-105),cv2.INTER_CUBIC)
    base=cv2.remap(im,np.clip(287+(x-204)*.33,243,370),np.clip(200+.54*(y-100),288,400),cv2.INTER_LINEAR)
    low2=poly(im,[(212,540),(324,414),(424,361),(483,371),(368,540)],3)
    ledge=mix(ledge,base,low2,9)
    out=mix(out,ledge,low,7)
    # Extend the safety lane by sampling the same floor immediately to its left.
    y,x=np.indices(im.shape[:2],np.float32)
    bad=poly(im,[(476,540),(553,460),(598,418),(616,463),(641,540)],3)
    floor=cv2.remap(im,703+(x-607)*.37,382+(y-471)*.2,cv2.INTER_LINEAR)
    out=mix(out,floor,bad,4)
    return out,m|low|bad
