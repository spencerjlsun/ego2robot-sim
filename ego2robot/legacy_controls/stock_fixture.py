"""Build a fixed 960 Hz control fixture on the installed Panda MJCF."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parent
ROBOT=ROOT.parent/'assets/robots/panda'
MESH='../../assets/robots/panda/assets'
DT=1/960
TCP=.1029
W=960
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
def stock_arm():
    root=ET.parse(ROBOT/'panda.xml').getroot()
    root.find('compiler').set('meshdir',MESH)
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
    return root
