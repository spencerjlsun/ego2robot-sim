"""Paired cap fixture compiled from a stock Panda model at each launch."""
from stock_fixture import stock_arm, MESH, DT
from cap_task import MOUNTS,H,X,CREDIT
from dual_control import SIDES
from copy import deepcopy
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
def fmt(x):
    if isinstance(x,str):return x
    if np.ndim(x)==0:return str(x)
    return ' '.join(f'{i:.12g}' for i in x)
def add(parent,tag,**kwargs):return ET.SubElement(parent,tag,{k:fmt(v) for k,v in kwargs.items()})
def quat(yaw):return np.roll(Rot.from_euler('z',yaw,degrees=True).as_quat(),1)
def camera(el,eye,target,fovy):
    z=np.subtract(eye,target);z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    el.attrib.update(pos=fmt(eye),xyaxes=fmt(np.r_[x,np.cross(z,x)]),fovy=fmt(fovy))
def rgb(x):return [c/255 for c in x]+[1.]
def geometry(body,name,pos,half,c,kind='box',cosmetic=False,**opts):
    if cosmetic:opts.update(contype=0,conaffinity=0,mass=0,group=2)
    return add(body,'geom',name=name,type=kind,size=half,pos=pos,rgba=rgb(c),**opts)
def new_object(w,name,at,yaw=0,free=True):
    body=add(w,'body',name='obj_'+name,pos=at,quat=quat(yaw))
    if free:add(body,'freejoint',name=name+'_free')
    return body

def two_arms(mounts):
    root=stock_arm()
    root.set('model','dual_panda')
    root.find('compiler').set('meshdir',MESH)
    root.find('option').set('timestep',str(DT))
    assets=root.find('asset')
    for e in list(assets):
        if e.get('name') in ('surface','peel'):assets.remove(e)
    w=root.find('worldbody'); original=w.find("body[@name='link0']")
    for e in list(w):
        if e.tag!='light' and e.get('name')!='overview':w.remove(e)
    camera(w.find('camera'),[-1.52,-.35,1.27],[.35,0,.305],53.)
    # Duplicate the coupled finger tendons and self-collision exclusions.
    extras={n:list(root.find(n)) for n in ['tendon','equality','contact']}
    for tag in extras:root.find(tag).clear()
    def renamed(node,side):
        out=deepcopy(node)
        for e in out.iter():
            for attr in ('name','joint','joint1','joint2','body1','body2'):
                if e.get(attr):e.set(attr,side+'_'+e.get(attr))
        return out
    for side in SIDES:
        body=renamed(original,side)
        body.attrib.update(pos=fmt(mounts[side]['translation_xyz']),quat=fmt(quat(mounts[side]['yaw_deg'])))
        w.append(body)
        for tag,items in extras.items():
            for item in items:root.find(tag).append(renamed(item,side))
    geometry(w,'table',(.36,0,-.023),(.6,.82,.023),(157,144,120),solref=(.003,1))
    return root


def scene():
    root=two_arms(MOUNTS)
    root.find('compiler').set('meshdir',MESH)
    world=root.find('worldbody')
    camera(world.find('camera'),[-1.52,-.22,1.10],[.395,0,.27],28.)
    add(root.find('asset'),'texture',type='skybox',builtin='gradient',rgb1=[.047,.095,.14],rgb2=[.21,.30,.38],width=512,height=512)
    world.find("geom[@name='table']").set('rgba','.32 .39 .46 1')
    root.insert(0,ET.Comment(' '+CREDIT+' '))
    b=new_object(world,'bottle',[X,0,.075])
    def cyl(g,n,z,r,h,rgb,mass=0.,**kw):
        return geometry(g,n,[0,0,z],[r,h/2],rgb,'cylinder',cosmetic=not mass,mass=mass,**kw)
    cyl(b,'shell',0,.03,.15,[189,211,221],.205,friction=[.7,.004,.0001],solref=[.003,1])
    cyl(b,'neck',.097,.013,.044,[197,219,230],.018)
    cyl(b,'shoulder',.080,.025,.010,[190,213,222]);cyl(b,'shoulder2',.088,.019,.006,[193,215,224])
    cyl(b,'wrap',-.002,.03015,.075,[248,248,242])
    cyl(b,'scarlet',-.018,.03035,.035,[175,16,22])
    cyl(b,'neck_ring',.107,.016,.005,[178,27,30])
    cyl(b,'mouth',.1191,.010,.0003,[14,29,44])
    for j in [0,1,2,3]:
        cyl(b,'flute%d'%j,-.064+j*.005,.03035,.002,[166,194,210])
    for j in [0,1,2]:
        cyl(b,'groove%d'%j,.111+j*.003,.0145,.0012,[151,177,193])
    geometry(b,'mark',[-.0302,-.001,.018],[.0004,.006,.006],[0,90,81],cosmetic=True,quat=[.92388,.38268,0,0])
    c=new_object(world,'cap',[X,0,H])
    cyl(c,'cap_shell',0,.017,.020,[197,18,21],.012)
    cyl(c,'cap_face',.0101,.0155,.0004,[224,32,33])
    for j in range(32):
        a=2*np.pi*j/32
        geometry(c,'rib%d'%j,[.017*np.cos(a),.017*np.sin(a),0],[.00025,.00065,.0075],[222,38,30],'box',True,quat=quat(j*360/32))
    # A single visual index makes rotation legible. It changes neither mass nor contacts.
    geometry(c,'turn_mark',[-.01735,0,0],[.0002,.0019,.008],[254,230,173],cosmetic=True)
    geometry(c,'index',[-.0075,0,.0104],[.007,.0018,.00018],[254,230,173],cosmetic=True)
    return root
