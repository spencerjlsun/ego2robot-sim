"""Appearance-only replay of the frozen SmartDeer bottle experiments.
Jianli Sun · Institute of Automation, Chinese Academy of Science
Shared visual meshes for simulated PET bottle and Panda grip pads.
No network, external model, control commands, or simulation steps.
"""
import argparse,hashlib,time,json,sys,math,xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
import numpy as np,cv2 as cv,mujoco as mj,imageio_ffmpeg as ff
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'outputs'
TEN=OUT/'research/10_bimanual';FOURTEEN=OUT/'research/14_transfer'

X=.395;W=960
cv.setNumThreads(2)
def fmt(x):return x if isinstance(x,str) else ' '.join('%g'%v for v in np.ravel(x))
def el(a,tag,**kw):return ET.SubElement(a,tag,{k:fmt(v) for k,v in kw.items()})
def load(path):return json.loads(path.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def paint(v):return fmt(np.r_[np.array(v)/255,1.])
def png(a):return cv.imencode('.png',np.uint8(np.clip(a,0,255))[:,:,::-1])[1].tobytes()

def bottle_uv(white):
    # Wraparound artwork, clear PET highlights and injection-molded rings. No logos.
    H=1024;y,u=np.indices((H,1024));v=y/1023.
    t=(u-512)/1024*2*np.pi
    z=194*v
    r=np.random.default_rng(11)
    glare=19*(.5+.5*np.cos(t*3))+16*np.exp(-((v-.71)/.16)**2)
    for a,w,inten in ((-.75,.07,98),(-.62,.013,83),(-.44,.04,32),(.42,.10,40),(.91,.14,87),(1.33,.035,144),(-1.41,.06,149),(0,.018,14)):
        glare+=inten*np.exp(-((t-a-.025*np.sin(28*v)*np.clip((z-145)/12,0,1))/w)**2)
    for h in (5,9,13,19,23,27,136,139,144,149,156,181,185,190):
        glare+=25*np.exp(-((z-h)/.7)**2)-26*np.exp(-((z-h-1.15)/.72)**2)
    glare+=r.normal(0,1.3,glare.shape)
    im=np.array([65,79,91] if white else [59,74,96])+glare[...,None]
    if white:
        # Warm, light-catching lightning motif over a smoke-clear sleeve.
        mask=(z>39)&(z<137)
        im[mask]*=[.77,.71,.67]
        for k in [41,43,132,134]:
            im[abs(z-k)<.41]=[247,204,44]
        bolt=np.array([[376,714],[623,714],[526,550],[619,554],[444,242],[485,479],[389,468],[485,664],[407,663]],np.int32)
        cv.fillPoly(im,[bolt],(255.,217.,3.));cv.polylines(im,[bolt],True,(255.,239.,125.),3)
        for j in range(8):
            cv.line(im,(331,288+j*16),(369-j*2,288+j*16),(180,167,112),2)
    else:
        im[(z>33)&(z<122)]=[249,247,236]
        im[(z>38)&(z<82+3*np.sin(t*3))]=[198,18,30]
        im[(z>38)&(z<45)]=[151,8,19]
        for h in [36,38,119,121]:im[abs(z-h)<.32]=[185,145,84]
        ridge=np.array([[391,485],[440,498],[462,523],[484,512],[516,576],[578,508],[625,491],[585,478],[420,478]])
        cv.fillPoly(im,[ridge],(0.,87.,70.))
        cv.fillPoly(im,[np.int32([[482,515],[518,557],[551,510],[520,530],[507,512]])],(233.,239.,229.))
        cv.circle(im,(568,574),13,(226.,69.,36.),-1)
        for j in range(4):
            x0=np.arange(394,623)
            ys=np.int32(272+j*15+10*np.sin(.048*x0+j*.29))
            cv.polylines(im,[np.column_stack([x0,ys])],False,(250,223,184),3)
        for a in (-1.2,1.25):
            for j in range(8):im[(np.abs(t-a)<.19)&(np.abs(z-53-j*5)<.64)]=[240,208,186]
    im+=np.maximum(glare-65,0)[...,None]*.24
    return png(im)
def lathe(asset,b,white):
    profile=[(.3,15),(.4,25),(2,28),(4,29.9)]
    for h in [7,12,17,22,27]:profile.extend([(h,30),(h+1,29.3),(h+1.8,30)])
    profile.extend([(33,30),(40,30),(97,30),(127,30),(133,30),(134,29.65),(135,30),(137,30),(139,29.5),(140,30),(145,30),(148,29.2),(151,27.8),(155,25.2),(159,22),(163,18),(166,15),(169,13.6),(172,13),(191,13),(194,13),(194,10.8)])
    n=80;verts=[];uv=[];faces=[]
    for i,(h,r) in enumerate(profile):
        for j in range(n+1):
            a=j*2*np.pi/n
            verts.extend([r*np.cos(a)*.001,r*np.sin(a)*.001,(h-75)*.001]);uv.extend([j/n,h/194])
            if j<n and i<len(profile)-1:
                k=i*(n+1)+j;faces.extend([k,k+1,k+n+2,k,k+n+2,k+n+1])
    el(asset,'mesh',name='pet',vertex=verts,texcoord=uv,face=faces,smoothnormal='true',inertia='shell')
    el(asset,'texture',type='2d',name='pet',file='pet.png')
    el(asset,'material',name='pet',texture='pet',specular=.62,shininess=.55)
    el(b,'geom',type='mesh',mesh='pet',material='pet',group=2,mass=0,contype=0,conaffinity=0)
def wood():
    r=np.random.default_rng(17);y,x=np.indices((512,1024))
    s=gaussian_filter(r.normal(size=x.shape),(24,43),mode='wrap')*680
    s+=gaussian_filter(r.normal(size=x.shape),(1,23),mode='wrap')*65
    s+=2.6*np.sin(.37*y+np.sin(x/150)+s/8)+r.normal(0,1,s.shape)
    return png(np.array([99,68,56])+s[...,None])
def scene(white):
    tree=ET.parse(TEN/'scene.xml').getroot();w=tree.find('worldbody')
    asset=tree.find('asset')
    tree.find('compiler').set('meshdir',str(OUT/'expansion/panda/model/assets'))
    b=w.find("body[@name='obj_bottle']");c=w.find("body[@name='obj_cap']")
    def detail(obj,shape,pos,size,col,**kw):
        return el(obj,'geom',type=shape,pos=pos,size=size,rgba=paint(col),group=2,mass=0,contype=0,conaffinity=0,**kw)
    for g in b.findall('geom'):
        name=g.get('name')
        if name in ('shell','neck','shoulder','shoulder2','scarlet','mark','wrap') or name.startswith('flute'):g.set('group','4')
        if name=='neck_ring':g.set('rgba',paint([211,218,226] if white else [190,16,25]))
    lathe(asset,b,white)
    for g in c.findall('geom'):
        name=g.get('name')
        if name.startswith('rib'):
            g.set('rgba',paint([247,249,252] if white else [244,47,31]))
            g.set('size','.00024 .00051 .0072')
        elif name in ('turn_mark','index'):g.set('rgba',paint([243,159,5] if white else [252,242,185]))
        else:g.set('rgba',paint([225,234,239] if white else [198,9,17]))
    for z in (-.008,.008):
        detail(c,'cylinder',[0,0,z],[.01718,.00053],[248,248,245] if white else [231,23,27])
    for k in range(14):
        a=k*2*np.pi/14
        detail(c,'box',[.012*np.cos(a),.012*np.sin(a),.01038],[.0011,.00037,.00011],[177,191,204] if white else [170,15,16],euler=[0,0,a])
    # A small rubber edge with nine traction grooves; it follows the existing pad.
    for finger in w.findall(".//body"):
        if not finger.get('name','').endswith('_finger'):continue
        for side in [-1,1]:
            detail(finger,'box',[.00858*side,.0037,.0442],[.00011,.0024,.0074],[29,39,51])
            for k in range(8):
                detail(finger,'box',[.00875*side,.0038,.038+k*.00178],[.000095,.0020,.00022],[87,95,107])
    # Raised perimeter lip and four fasteners on each panel. All visual elements
    # have zero mass, no contact bits and no articulation.
    for palm in w.findall(".//body"):
        if not palm.get("name","").endswith("_hand"):continue
        for sign in (-1,1):
            detail(palm,'box',[sign*.0196,0,.0405],[.001,.068,.015],[46,52,58])
            detail(palm,'box',[sign*.021,0,.0405],[.00054,.0673,.0143],[189,195,205])
            for side in (-1,1):
                for end in (-1,1):
                    point=np.array([sign*.0218,.060*side,.0405+end*.0086])
                    detail(palm,'cylinder',point,[.00275,.0004],[63,70,80],euler=[0,np.pi/2,0])
                    detail(palm,'cylinder',point+[sign*.00056,0,0],[.00175,.00024],[128,131,136],euler=[0,np.pi/2,0])
                    detail(palm,'box',point+[sign*.00096,0,0],[.00021,.0015,.00042],[35,36,41])
    for ma in asset.findall('material'):
        if ma.get('name') in ('white','off_white'):ma.attrib.update(rgba='.91 .93 .96 1',specular='.33',shininess='.6')
        if ma.get('name')=='black':ma.attrib.update(rgba='.139 .172 .218 1',specular='.5',shininess='.53')
    el(asset,'texture',name='desk',type='2d',file='desk.png')
    el(asset,'material',name='desk',texture='desk',texrepeat=[1.5,1.5],specular=.13,shininess=.2)
    table=w.find("geom[@name='table']");table.attrib.pop('rgba');table.set('material','desk')
    # Photographic plate is composited where the render mask is zero.
    for l in list(asset.findall('texture')):
        if l.get('type')=='skybox':asset.remove(l)
    tree.find('visual/headlight').attrib.update(ambient='.41 .42 .46',diffuse='.25 .26 .28',specular='.15 .16 .17')
    w.findall('light')[0].attrib.update(pos='-.21 -.42 1.72',dir='.61 .42 -1.72',diffuse='.36 .33 .29',specular='.38 .34 .31')
    w.findall('light')[1].attrib.update(pos='.96 .29 1.53',dir='-.57 -.29 -1.53',diffuse='.25 .28 .34')
    m=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'),assets={'pet.png':bottle_uv(white),'desk.png':wood()})
    m.vis.global_.offwidth=W;m.vis.global_.offheight=720;m.vis.quality.offsamples=4
    return m
