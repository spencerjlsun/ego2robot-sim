"""Adapted from the local mobile pick platform. Planar joints and ideal Mecanum wheel rates. See assets/LICENSE."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
HERE=Path(__file__).resolve().parent
RADIUS=.0759
HALF_AXLE=.319
HALF_TRACK=.2755
MAX_SPEED=1.1
# Planning budget equal to rated straight-line speed divided by radius.
# This is not a manufacturer motor rating.
MAX_WHEEL_RAD_S=MAX_SPEED/RADIUS
WHEEL_ORDER=('front_left','front_right','rear_left','rear_right')
K=HALF_AXLE+HALF_TRACK
J=np.array([[1,-1,-K],[1,1,K],[1,1,-K],[1,-1,K]])/RADIUS

def wheels(vx,vy,w):
    """Body velocity (forward m/s, left m/s, CCW rad/s) -> FL FR RL RR rad/s."""
    return np.einsum("...i,ji->...j",np.stack(np.broadcast_arrays(vx,vy,w),axis=-1),J)

def _n(x):
    if isinstance(x,str):return x
    if np.ndim(x)==0:return str(x)
    return ' '.join(f'{a:.12g}' for a in x)

def _add(p,tag,**kw):
    return ET.SubElement(p,tag,{k:_n(v) for k,v in kw.items()})

def tree(height=.75):
    """Return an MJCF root. Save alongside this file to resolve relative meshes.
    qpos[0:3] = world x, y, yaw; [3:10] arm; [10:12] fingers; [12:16] wheels.
    """
    if not np.isfinite(height) or height<.40:raise ValueError('Adapter top must be at least 0.40 m high')
    root=ET.fromstring('<mujoco model="ridgeback"><compiler angle="radian" meshdir="assets"/><asset/><worldbody/></mujoco>')
    assets=root.find('asset')
    world=root.find('worldbody')
    deck=.311; zscale=(deck-RADIUS)/.280
    for name in ['body','wheel','axle','rocker','top','lights','end-cover','side-cover']:
        scale=(1,1,zscale)
        if name=='wheel':scale=(RADIUS/.0762,RADIUS/.0762,1)
        if name in ['rocker','axle']:scale=(1,1,1)
        _add(assets,'mesh',name='rb_'+name,file=''+name+'.stl',scale=scale)
    dark=(.085,.102,.121,1);grey=(.186,.213,.24,1);yellow=(1.,.71,.052,1)
    alloy=(.58,.635,.675,1);rubber=(.035,.044,.053,1)
    chassis=_add(world,'body',name='chassis')
    for name,axis in [('mobile_x',(1,0,0)),('mobile_y',(0,1,0)),('mobile_yaw',(0,0,1))]:
        _add(chassis,'joint',name=name,axis=axis,type='hinge' if name=='mobile_yaw' else 'slide',limited='false')
    # 135 kg total base estimate minus four 2.3 kg wheels, plus ~10 kg pedestal.
    _add(chassis,'inertial',mass=135.8,pos=(0,0,.184),diaginertia=(10.,14.,18.))
    def cosmetic(b,typ,p,c,**kw):
        return _add(b,'geom',type=typ,pos=p,rgba=c,group=2,mass=0,contype=0,conaffinity=0,**kw)
    def mesh(b,name,pos,c,euler=(0,0,0)):
        return cosmetic(b,'mesh',pos,c,mesh='rb_'+name,euler=euler)
    def cyl(p,r,h,c):
        cosmetic(chassis,'cylinder',p,c,size=(r,h/2))
    # Approximate drive shell for collision tests. No tire-ground contacts
    # because the nonholonomic wheel constraints are commanded analytically.
    _add(chassis,'geom',type='box',name='chassis_shell',pos=(0,0,.1645),size=(.480,.3965,.1465),group=3)
    _add(chassis,'geom',type='cylinder',name='pedestal_envelope',pos=(0,0,(deck+height)/2),size=(.126,(height-deck)/2),group=3)
    for n,c in [('body',grey),('top',dark)]:mesh(chassis,n,(0,0,RADIUS),c)
    mesh(chassis,'axle',(0,0,RADIUS+.050),dark,(0,math.pi/2,0))
    for s in [1,-1]:
        yaw=0 if s==1 else math.pi
        for n,c in [('end-cover',dark),('side-cover',yellow),('lights',(.74,.92,1,1) if s==1 else (.94,.088,.06,1))]:
            mesh(chassis,n,(0,0,RADIUS),c,(0,0,yaw))
        mesh(chassis,'rocker',(s*HALF_AXLE,0,RADIUS),dark,(math.pi/2,0,math.pi/2))
    cosmetic(chassis,'box',(0,0,deck-.025),grey,size=(.237,.237,.021),euler=(0,0,math.pi/4))
    cyl((0,0,deck+.010),.153,.020,alloy)
    cyl((0,0,(height+deck)/2),.112,height-deck-.02,grey)
    cyl((0,0,deck+.032),.124,.024,dark)
    cyl((0,0,deck+.052),.114,.012,yellow)
    cyl((0,0,height-.025),.118,.024,dark)
    cyl((0,0,height-.008),.144,.016,alloy)
    for i in range(10):
        a=i*math.pi/5;c,s=math.cos(a),math.sin(a)
        cyl((.137*c,.137*s,deck+.022),.006,.005,dark)
        cyl((.133*c,.133*s,height+.001),.005,.002,grey)

    for name,(a,b) in zip(WHEEL_ORDER,[(1,1),(1,-1),(-1,1),(-1,-1)]):
        tire=_add(chassis,'body',name=name+'_wheel',pos=(a*HALF_AXLE,b*HALF_TRACK,RADIUS))
        _add(tire,'joint',name=name+'_wheel',type='hinge',axis=(0,1,0),limited='false')
        _add(tire,'inertial',mass=2.3,pos=(0,0,0),diaginertia=(.0033212,.0066424,.0033212))
        mesh(tire,'wheel',(0,0,0),rubber,(math.pi/2,0,0))
        cosmetic(tire,'cylinder',(0,b*.039,0),grey,size=(.036,.004),euler=(math.pi/2,0,0))
        cosmetic(tire,'cylinder',(0,b*.044,0),alloy,size=(.014,.0025),euler=(math.pi/2,0,0))
        cosmetic(tire,'box',(.023,b*.0445,0),yellow,size=(.008,.002,.004))
    return root

