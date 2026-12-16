"""Metric scene reconstruction. All dimensions are estimates in SI, not a calibrated capture."""
import math, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parent
NAMES = ['01_sort_fruit','02_open_drawer','03_erase_board']
OBJECT = ['fruit','cube','eraser']
HZ, SUBSTEPS, W = 30, 32, 960
TCP = .1029
# Pose anchors in robot_base. The wipe contact surface is at z=.012.
FRUIT = (.395,.072,.027)
BOWL = (.537,-.066)
LIP = (.437,-.185,.055)
CUBE = (.382,.019,.022)
DROP = (.42,-.164,.034)
BOARD = (.483,.03)
TOOL = (.300,-.219,.018)
PARK = (.320,-.090)
WIPE = (.431,.534,-.060)
DT = 1/(HZ*SUBSTEPS)
def num(a):
    return ' '.join(f'{x:.12g}' for x in a)
def el(parent, tag, **args):
    return ET.SubElement(parent,tag,{k:num(v) if isinstance(v,(tuple,list,np.ndarray)) else str(v) for k,v in args.items()})
def unit(v):
    return v/np.linalg.norm(v)
def camera(w,name,pos,at,fov):
    forward=unit(np.subtract(at,pos))
    right=unit(np.cross(forward,[0,0,1]))
    up=np.cross(right,forward)
    el(w,'camera',name=name,pos=pos,xyaxes=np.r_[right,up],fovy=fov)
def cream(r,g,b): return (r/255,g/255,b/255,1)
def solid(node, name, p, size, color, shape='box', visual=False, **kwargs):
    if visual: kwargs.update(contype=0,conaffinity=0,group=2,mass=0)
    return el(node,'geom',name=name,type=shape,pos=p,size=size,rgba=color,**kwargs)
def surface_maps(k,assets,d):
    """Generate deterministic procedural materials for the digital worktop and prop."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(220+k)
    def noise(shape,scale):
        a=gaussian_filter(rng.normal(size=shape),scale,mode='wrap')
        return a/np.std(a)
    n=1024
    sz=(n,n)
    if k==3:
        u,v=np.indices(sz)
        grain=v+5*noise(sz,(125,45))+2*noise(sz,(42,31))
        g=1+.012*np.sin(grain*.72)+.005*np.sin(2.09*grain)+.016*noise(sz,(49,.8))+.009*noise(sz,(56,7))+.009*noise(sz,(1,.5))
    else:
        g=1+(.014 if k==1 else .035)*noise(sz,(.4,.4))+.008*noise(sz,(38,38))
    for name,base,values in [('surface',[(163,172,184),(51,55,61),(214,169,108)][k-1],g)]:
        tex=np.clip(values[:,:,None]*np.array(base),0,255).astype('uint8')
        Image.fromarray(tex).save(d/(name+'.png'))
        el(assets,'texture',name=name,type='2d',file=name+'.png')
        el(assets,'material',name=name,texture=name,specular=.11,shininess=.35)
    if k==1:
        g=1+.048*noise((256,256),(.6,.6))+.044*noise((256,256),(9,9))
        tex=np.clip(g[:,:,None]*np.array([119,156,30]),0,255).astype('uint8')
        Image.fromarray(tex).save(d/'peel.png')
        el(assets,'texture',name='peel',type='2d',file='peel.png')
        el(assets,'material',name='peel',texture='peel',specular=.19,shininess=.43)

def model_tree(k):
    root=ET.parse(ROOT/'model/panda.xml').getroot()
    root.find('compiler').set('meshdir','../model/assets')
    root.remove(root.find('keyframe'))
    op=root.find('option')
    op.attrib.update(timestep=str(DT),cone='elliptic',impratio='30',iterations='70',tolerance='1e-10',integrator='implicitfast')
    # The arm follows sampled positions by prescription. Finger slides are torque controlled in replay.py.
    root.remove(root.find('actuator'))
    vis=el(root,'visual')
    el(vis,'global',offwidth=W,offheight=W)
    el(vis,'quality',shadowsize=4096,offsamples=4,numslices=64,numstacks=32)
    el(vis,'map',znear=.012,zfar=15,shadowscale=1.03)
    el(vis,'headlight',ambient=(.39,.39,.42),diffuse=(.256,.256,.256),specular=(.12,.12,.12))
    el(root,'statistic',center=(.32,-.04,.2),extent=1.42)
    w=root.find('worldbody')
    assets=root.find('asset')
    for mat in assets.findall('material'):
        if mat.get('name')=='black': mat.set('rgba','.135 .17 .205 1')
        if mat.get('name')=='white': mat.set('rgba','.93 .95 .98 1')
    el(w,'light',pos=(.9,-.65,1.8),dir=(-.35,.35,-1),diffuse=(.50,.48,.46),specular=(.32,.32,.32),cutoff=46,attenuation=(1,.0,.0))
    el(w,'light',pos=(-.1,1.1,1.4),dir=(.24,-.42,-1),diffuse=(.245,.255,.265),specular=(.12,.12,.12),castshadow='false',cutoff=62,attenuation=(1,0,0))
    hand=w.find(".//body[@name='hand']")
    el(hand,'site',name='tcp',pos=(0,0,TCP),size=.001,rgba=(0,0,0,0))
    for side in ['left','right']:
        f=hand.find("body[@name='%s_finger']"%side)
        # A compliant, continuous flat rubber pad spanning the stock patch, without changing the 80 mm travel.
        for g in f.findall('geom'):
            if g.get('class','').startswith('fingertip_pad'): f.remove(g)
        solid(f,side+'_pad',(0,.003,.0445),(.0085,.003,.0085),cream(27,36,45),
              group=3,condim=4,priority=3,friction=(1.25,.005,.0001),solref=(.004,1),solimp=(.85,.95,.001))
    # The base mounting flange shares z=0 with the worktop. Only this welded support is exempt.
    camera(w,'overview',(-.330,-1.35,1.180),(.270,-.035,.216),37.8)
    centers=[(.465,.002),(.403,-.093),(.418,-.118)]
    cx,cy=centers[k-1]
    camera(w,'detail',(cx+[-.16,.27,.27][k-1],cy-.84,.505),(cx,cy,.072),[20,22.5,22.5][k-1])
    table=[cream(163,172,184),cream(51,55,61),cream(214,169,108)][k-1]
    solid(w,'floor',(.3,0,-.756),(14,14,.015),cream(67,80,90),visual=True)
    solid(w,'table',(.385,0,-.021),(.55,.685,.021),table,solref=(.003,1))
    solid(w,'edge',(.385,0,-.047),(.543,.678,.005),cream(35,46,58),visual=True)
    for i,x in enumerate([-.025,.855]):
        for j,y in enumerate([-.59,.59]):
            solid(w,'leg%d%d'%(i,j),(x,y,-.39),(.029,.029,.35),cream(43,55,67),visual=True)
    if k in [1,3]:
        # Side prop visible at the left side of both tables.
        x,y=(.195,.391) if k==1 else (.307,.326)
        solid(w,'phone',(x,y,.0045),(.074,.036,.0045),cream(34,42,54))
        solid(w,'phone_glass',(x,y,.0092),(.068,.032,.0003),cream(115,142,161),visual=True)
        solid(w,'phone_display',(x-.003,y,.0096),(.060,.029,.0002),cream(198,212,220),visual=True)
        for n in range(6):
            solid(w,'text%d'%n,(x+.043-n*.012,y+.005,.010),(.001,.016-.004*(n%3),.00015),cream(125,144,157),visual=True)
    if k==1:
        # Open bowl: solid bottom and a flared, hollow frustum, with separate rim segments.
        x,y=BOWL
        white=cream(248,244,226)
        solid(w,'bowl_base',(x,y,.005),(.062,.005),white,'cylinder',solref=(.004,1))
        for n in range(56):
            a=n*math.pi/28
            ca,sa=math.cos(a),math.sin(a)
            solid(w,'wall%02d'%n,(x+.074*ca,y+.074*sa,.033),(.003,.0053,.0314),white,
                  )
            b=.476/2
            w[-1].set('quat',num([math.cos(a/2)*math.cos(b),-math.sin(a/2)*math.sin(b),math.cos(a/2)*math.sin(b),math.sin(a/2)*math.cos(b)]))
            solid(w,'rim%02d'%n,(x+.0883*ca,y+.0883*sa,.061),(.0032,.0052,.002),cream(253,242,213),euler=(0,0,a),visual=True)
        fruit=el(w,'body',name='fruit',pos=FRUIT)
        el(fruit,'freejoint',name='fruit_free')
        solid(fruit,'fruit_skin',(0,0,0),(.027,),cream(125,166,34),'sphere',mass=.078,
              friction=(.75,.001,.0006),condim=6,solref=(.004,1))
        solid(fruit,'stem',(0,0,.0265),(.0035,.001),cream(82,98,14),'cylinder',visual=True)
    if k==2:
        grey=cream(145,158,145)
        body=cream(117,135,126)
        y=LIP[1]
        for s in [-1,1]:
            solid(w,'cabinet_side%d'%s,(.664,y+s*.101,.05),(.109,.005,.05),body)
        solid(w,'cabinet_roof',(.664,y,.096),(.109,.101,.005),grey)
        solid(w,'cabinet_back',(.767,y,.046),(.005,.096,.046),body)
        dr=el(w,'body',name='drawer',pos=(LIP[0],y,0))
        el(dr,'joint',name='rail',type='slide',axis=(-1,0,0),range=(-.065,.124),damping=2.8,frictionloss=.65)
        solid(dr,'front',(0,0,.038),(.009,.091,.033),grey,mass=.088)
        # The small white button is below the grasp, as in the recording.
        solid(dr,'button',(-.013,0,.030),(.007,.004),cream(244,236,214),'cylinder',euler=(0,math.pi/2,0),mass=.004)
        solid(dr,'tray',(.155,0,.008),(.146,.091,.004),cream(172,183,168),mass=.098,solref=(.003,1))
        for s in [-1,1]:
            solid(dr,'rail%d'%s,(.155,s*.088,.034),(.146,.003,.022),body,mass=.03)
        solid(dr,'back',(.298,0,.034),(.003,.085,.022),grey,mass=.026)
        cube=el(w,'body',name='cube',pos=CUBE)
        el(cube,'freejoint',name='cube_free')
        solid(cube,'orange',(0,0,0),(.022,)*3,cream(255,125,17),mass=.060,solref=(.003,1))
        # Fiducial-like corner marker, decorative only.
        solid(w,'marker',(.146,-.068,.0002),(.027,.027,.0002),cream(227,227,215),visual=True)
        for i,row in enumerate(['1111111','1000101','1101001','1010111','1101001','1011101','1111111']):
            for j,v in enumerate(row):
                if v=='1':solid(w,'m%d%d'%(i,j),(.146+.006*(i-3),-.068+.006*(j-3),.0005),(.003,.003,.0001),cream(36,39,44),visual=True)
    if k==3:
        x,y=BOARD
        solid(w,'board',(x,y,.006),(.105,.15,.006),cream(37,41,46),solref=(.004,1),friction=(.33,.001,.0001))
        solid(w,'green',(x,y,.01215),(.022,.023,.00015),cream(125,182,55),visual=True)
        for i,(a,b) in enumerate([(-.092,.136),(-.092,-.136),(.092,.136),(.092,-.136),(-.036,-.064)]):
            solid(w,'dot%d'%i,(x+a,y+b,.0122),(.005,.0002),cream(172,172,161),'cylinder',visual=True)
        pad=el(w,'body',name='eraser',pos=TOOL)
        el(pad,'freejoint',name='eraser_free')
        solid(pad,'case',(0,0,.0035),(.021,.05,.0145),cream(114,112,105),mass=.070)
        felt=el(pad,'body',name='compliant_felt',pos=(0,0,-.0145))
        el(felt,'joint',name='compression',type='slide',axis=(0,0,1),range=(-.0003,.004),stiffness=1400,damping=6.0)
        solid(felt,'felt',(0,0,0),(.021,.05,.0035),cream(47,51,55),mass=.012,
              solref=(.007,1),solimp=(.40,.40,.001),friction=(.33,.001,.0001),priority=1)
        solid(pad,'grip_top',(0,0,.0185),(.017,.045,.0005),cream(162,159,147),visual=True)
    surface_maps(k,assets,ROOT/NAMES[k-1])
    for geom,mat in [('table','surface'),('fruit_skin','peel')][:2 if k==1 else 1]:
        g=w.find(".//geom[@name='%s']"%geom)
        g.attrib.pop('rgba')
        g.set('material',mat)
    return root

def build(k):
    d=ROOT/NAMES[k-1]; d.mkdir(exist_ok=True)
    root=model_tree(k)
    ET.indent(root)
    ET.ElementTree(root).write(d/'scene.xml',encoding='unicode')
    return mj.MjModel.from_xml_path(str(d/'scene.xml'))
def camera_info(m,d):
    cam=d.camera('overview')
    r=np.diag([1,-1,-1]) @ cam.xmat.reshape(3,3).T
    t=-r@cam.xpos
    f=(W*.5)/np.tan(np.deg2rad(m.cam_fovy[0])*.5)
    return {'name':'overview','convention':'OpenCV right / down / forward, simulated fixed camera, p_cam = R @ p_base + t',
            'R':r.tolist(),'t':t.tolist(),'resolution':[W,W],'K':[[f,0,(W-1)/2],[0,f,(W-1)/2],[0,0,1]],'distortion':[0]*5}
