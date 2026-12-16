"""Retarget two observed partial arc passes to a horizontal industrial fixture.
Distances are in metres. Tool axis is normal to the fixture. A keyed holder
attaches the instrument to the hand. A 2-DoF carriage is physically simulated.
"""
from pathlib import Path
import sys, time, json, math
import numpy as np, mujoco as mj
import xml.etree.ElementTree as ET
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'panda'))
from scene import el,solid,cream,unit,num,TCP,camera
from planning import ik
from export import write,export_csv
F=15;SUB=64;DT=1/(F*SUB)
W,H=960,540
C=np.array([.485,0.0,.132])
R=.064; TIP=.008; L=.132; DR=.002
# Stable reference was cropped to [75:715,0:360] at 960x540. No non-linear warp.
def ego_axes():
    a=np.deg2rad(61.)
    f=446.
    depth=f*R/52
    mat=np.array([[0.,1.,0.],[np.sin(a),0.,np.cos(a)],[np.cos(a),0.,-np.sin(a)]])
    shift=np.array([(322-319.5)/f,(233-179.5)/f,1])*depth
    return C-mat.T@shift,np.r_[mat[0],-mat[1]],np.rad2deg(2*np.arctan(180/f))
def model():
    root=ET.parse(ROOT.parent/'panda/03_erase_board/scene.xml').getroot()
    root.find('compiler').set('meshdir','../panda/model/assets')
    world=root.find('worldbody')
    asset=root.find('asset')
    for item in list(asset):
        if item.get('name')=='surface':asset.remove(item)
    for x in list(world):
        if x.tag=='light' or x.get('name')=='link0':continue
        world.remove(x)
    root.find('option').set('timestep',str(DT))
    eye,axes,fov=ego_axes()
    el(world,'camera',name='ego',pos=eye,xyaxes=axes,fovy=str(fov))
    camera(world,'wide',(-.26,-1.6,1.18),(.29,.015,.274),32.6)
    root.find('visual/quality').set('shadowsize','2048')
    s=world.findall('light')
    s[0].set('pos','.2 -.25 2.2');s[0].set('dir','.12 .05 -1')
    grey=cream(60,74,84);alu=cream(151,162,174);graphite=cream(33,41,48)
    gold=cream(225,143,55); cobalt=cream(10,112,196)
    def box(n,p,b,col,**kw):solid(world,n,p,b,col,**kw)
    box('bench',(.31,0,-.021),(.52,.615,.021),grey)
    box('stand',(.31,0,-.37),(.50,.595,.325),graphite,visual=True)
    for i in range(-6,7):
        box('groove%d'%i,(.31,i*.09,-.0001),(.52,.00165,.00015),graphite,visual=True)
    for i in [-1,1]:
        box('trim%d'%i,(.31,i*.59,-.0003),(.52,.008,.0005),alu,visual=True)
    box('block',(C[0],0,.027),(.18,.36,.027),cream(77,88,98))
    for i in [-1,1]:
        box('neighbor%d'%i,(C[0],i*.238,.093),(.110,.103,.039),alu)
        solid(world,'pocket%d'%i,(C[0],i*.238,.132),(.064,.00025),graphite,'cylinder',visual=True)
        for s in [-1,1]:
            for j in [-1,1]:
                solid(world,'pin%d_%d_%d'%(i,s,j),(C[0]+s*.084,i*.238+j*.080,.132),(.008,.001),grey,'cylinder',visual=True)
    for i in [-1,1]:
        box('edgeA%d'%i,(C[0]+i*.096,0,.093),(.022,.123,.039),alu)
        box('edgeB%d'%i,(C[0],i*.098,.093),(.074,.024,.039),alu)
        for j in [-1,1]:
            solid(world,'pin%d_%d'%(i,j),(C[0]+i*.088,j*.091,.132),(.008,.0005),graphite,'cylinder',visual=True)
    # Tangent planes approximate the bore. Discretization error R*(sec(pi/96)-1)<0.035 mm.
    N=96
    for i in range(N):
        a=2*np.pi*i/N; v=np.array([np.cos(a),np.sin(a)])
        p=lambda rad,z: [*(C[:2]+v*rad),z]
        box('bore_%03d'%i,p(R+.017,.093),(.017,.0028,.039),cream(127,141,154),
             euler=(0,0,a),solref=(.006,1.35),solimp=(.30,.55,.0015),friction=(.20,.0002,.00001))
        box('collar_%03d'%i,p(R+.002,.132),(.002,.00235,.00045),cream(195,205,215),euler=(0,0,a),visual=True)
    # Fixed instrument, lateral deflection permitted only at the compliant head.
    hand=world.find(".//body[@name='hand']")
    def barrel(parent,n,z,r,h,c,visual=True,**kw):
        solid(parent,n,(0,0,z),(r,h/2),c,'cylinder',visual=visual,**kw)
    barrel(hand,'tool_shank',TCP+.008,.019,.071,cobalt,False,mass=.07)
    for j in range(4):
        barrel(hand,'tool_grip%d'%j,TCP+.019+j*.005,.0195,.002,graphite)
    barrel(hand,'tool_sleeve',TCP+.053,.014,.021,alu,False,mass=.015)
    barrel(hand,'tool_band',TCP+.048,.015,.006,gold)
    barrel(hand,'tool_cuff',TCP+.064,.009,.008,graphite)
    holder=el(hand,'body',name='flex',pos=(0,0,TCP+.066))
    for i in [0,1]:
        el(holder,'joint',name='flex%d'%i,type='slide',axis=np.eye(3)[i],stiffness='1650',damping='10',range=(-.005,.005),limited='true')
    barrel(holder,'tool_stem',.031,.0036,.062,alu,False,mass=.018)
    solid(holder,'ball',(0,0,L-.066),(TIP,),cream(238,163,76),'sphere',
          mass=.007,friction=(.19,.0002,.00001),solref=(.006,1.35),solimp=(.30,.55,.0015))
    el(holder,'site',name='tip',pos=(0,0,L-.066),size=.001,rgba=(0,0,0,0))
    ET.indent(root)
    ET.ElementTree(root).write(ROOT/'scene.xml',encoding='unicode')
    return mj.MjModel.from_xml_path(str(ROOT/'scene.xml'))
def get_cam(m,d,view):
    c=d.camera(view)
    M=np.diag([1,-1,-1])@c.xmat.reshape(3,3).T
    f=(H*.5)/np.tan(np.deg2rad(m.cam_fovy[m.camera(view).id]*.5))
    return dict(name=view,K=np.array([[f,0,(W-1)/2],[0,f,(H-1)/2],[0,0,1]]),R=M,t=-M@c.xpos,
        resolution=[W,H],convention='OpenCV right, down, forward. p_cam = R @ p_base + t. Virtual model camera only. No source metric extrinsics.')
def project(cam,p):
    a=cam['R']@p+cam['t']
    return (cam['K']@a)[:2]/a[2]
