"""Scene coordinates are metres, radians and wxyz. See README.md for the world schema."""
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ASSETS = Path(__file__).resolve().parents[1]/'assets/robots'
sys.path.insert(0, str(ASSETS))
from mjcf import attach, load
from ridgeback.platform_model import WHEEL_ORDER, wheels
sys.path.pop(0)


@dataclass(frozen=True)
class EmbodimentSpec:
    xml: str = 'panda/panda.xml'
    arms: int = 1
    arm_dof: int = 7
    jaw_width: float | None = .080
    mobile: bool = False
    precision: bool = False
    home: tuple = (0,-.35,0,-2.25,0,1.9,np.pi/4)

    @property
    def active_dof(self):
        return self.arms*self.arm_dof + 3*self.mobile + 16*(self.jaw_width is None)


REGISTRY = {
    'panda': EmbodimentSpec(),
    'iiwa': EmbodimentSpec('iiwa_panda.xml',home=(0,.3,0,-1.88,0,.96,0)),
    'ur5e': EmbodimentSpec('ur5e_2f85.xml',arm_dof=6,jaw_width=.085,
                           home=(np.pi,-1.4,1.56,-1.731,-np.pi/2,0)),
    'dual_panda': EmbodimentSpec(arms=2),
    'dexterous_allegro': EmbodimentSpec('panda_allegro.xml',jaw_width=None),
    'mobile_panda': EmbodimentSpec(mobile=True),
    'mobile_bimanual': EmbodimentSpec(arms=2,mobile=True),
    'precision_panda': EmbodimentSpec(precision=True),
}
BASE = ('mobile_x','mobile_y','mobile_yaw')
WHEELS = tuple(w+'_wheel' for w in WHEEL_ORDER)


@dataclass
class Scene:
    embodiment_id: str
    spec: EmbodimentSpec
    world: dict
    xml: str
    model: mj.MjModel
    home: np.ndarray
    sites: tuple
    arms: list
    fingers: list
    seed: int

    def data(self, q=None):
        d = mj.MjData(self.model)
        d.qpos[:] = self.home if q is None else q
        mj.mj_forward(self.model,d)
        d.ctrl[:] = d.actuator_length
        for i in range(self.model.nu):
            if self.model.actuator_trntype[i] == mj.mjtTrn.mjTRN_TENDON:
                d.ctrl[i] *= 255/(.8 if self.embodiment_id=='ur5e' else .04)
        return d

    def indices(self, names):
        return np.array([self.model.joint(k).qposadr[0] for k in names],int)


def val(x):
    return str(x) if np.ndim(x)==0 else ' '.join(f'{v:.12g}' for v in x)


def add(parent,tag,**kwargs):
    return ET.SubElement(parent,tag,{k:val(v) for k,v in kwargs.items() if v is not None})


STEEL = (.34,.44,.54,1)
BRASS = (.92,.54,.17,1)
TEAL = (.07,.56,.56,1)


def geom(parent,kind,pos,size,color=STEEL,**kw):
    return add(parent,'geom',type=kind,pos=pos,size=np.atleast_1d(size),rgba=color,**kw)


def ring(b,r,h,color):
    for a in np.arange(24)*np.pi/12:
        geom(b,'box',((r+.004)*np.cos(a),(r+.004)*np.sin(a),h),
             (.004,(r+.004)*.132,h),color,euler=(0,0,a))


def add_object(root, o, category):
    name, kind = o['name'], o.get('type','box')
    b = add(root.find('worldbody'),'body',name=name,pos=o['pos'],quat=o.get('quat'),euler=o.get('euler'))
    color = o.get('rgba', TEAL if category=='objects' else STEEL)
    moving = o.get('free',category=='objects' and kind not in
                   ('drawer','door','oven_door','socket','collar','board','wiping_board','threaded_cap'))
    if moving:
        add(b,'freejoint',name=name+'_free')
    if kind in ('drawer','door','oven_door'):
        slide = kind=='drawer'
        add(b,'joint',type='slide' if slide else 'hinge',name=name+'_joint',
            axis=o.get('axis',(-1,0,0) if slide else (0,-1,0)),damping=2,
            range=(0,o.get('travel',.22 if slide else 1.6)))
        if o.get('flap'):
            # Resist gravity until the hand supplies the closing moment.
            b.find('joint').set('frictionloss',val(1.1*9.81*o['mass']*o['size'][1]))
            geom(b,'box',(0,o['axis'][0]*o['size'][1],0),o['size'],color,mass=o['mass'])
        elif o.get('side_hinge'):
            geom(b,'box',(0,.17,.14),(.012,.17,.14),color,mass=o.get('mass',1.5))
            geom(b,'capsule',(-.082,.25,.24),(.009,.077),BRASS,euler=(np.pi/2,0,0),name=name+'_handle')
            for y in (.186,.314):
                geom(b,'box',(-.047,y,.24),(.035,.007,.007))
        else:
            dx,dy,dz = o.get('size',(.11,o.get('drawer_half_width',.17),.055))
            if slide and o.get('hollow'):
                t = max(.004, min(.006, dz*.28))
                m_tot = o.get('mass',1.5)
                geom(b,'box',(0,0,-dz+t),(dx,dy,t),color,mass=m_tot*.4)
                geom(b,'box',(0,-(dy-t),0),(dx,t,dz),color,mass=m_tot*.15)
                geom(b,'box',(0,dy-t,0),(dx,t,dz),color,mass=m_tot*.15)
                geom(b,'box',(-(dx-t),0,0),(t,dy,dz),color,mass=m_tot*.15)
                geom(b,'box',(dx-t,0,0),(t,dy,dz),color,mass=m_tot*.15)
            else:
                geom(b,'box',(0,0,0) if slide else (0,0,.14),
                 (dx,dy,dz) if slide else (.012,.17,.14),color,mass=o.get('mass',1.5))
            hcol = o.get('handle_rgba',(.84,.82,.77,1) if slide else BRASS)
            hx,hy,hz = o.get('handle_offset',(-.18,0.,.035) if slide else (-.082,0.,.24))
            if slide and o.get('knob'):
                hl = min(.038, max(.032, .45*dy))
                geom(b,'capsule',(hx,hy,hz),(.007,hl),hcol,euler=(np.pi/2,0,0),name=name+'_handle')
                t_wall = max(.004,min(.006,dz*.28)) if o.get('hollow') else 0.
                arm_span = abs(hx)-(dx-t_wall)
                sx_s = max(.005, arm_span/2)
                for sy_h in (-hl*.90, hl*.90):
                    geom(b,'box',(hx+sx_s,sy_h,hz),(sx_s,.004,.004),hcol)
            else:
                hl = min(.065,.45*dy) if slide else .077
                geom(b,'capsule',(hx,hy,hz),(.008 if slide else .009,hl),hcol,euler=(np.pi/2,0,0),name=name+'_handle')
                arm_span = abs(hx)-(dx-max(.004,min(.006,dz*.28))) if (slide and o.get('hollow')) else .035
                sx_s = max(.006, arm_span/2)
                for sy_h in (-hl*.82 if slide else -.064, hl*.82 if slide else .064):
                    geom(b,'box',(hx+sx_s,sy_h,hz),(sx_s,.006,.006),hcol)
    elif kind in ('bottle','threaded_cap'):
        geom(b,'cylinder',(0,0,.07),(.039,.07),color,mass=o.get('mass',.34))
        geom(b,'cylinder',(0,0,.147),(.021,.007),color)
        cap = add(b,'body',name=name+'_cap',pos=(0,0,.17))
        add(cap,'joint',name=name+'_turn',axis=(0,0,1),stiffness=o.get('stiffness',.002),
            damping=o.get('damping',.001),armature=.00008)
        add(cap,'joint',name=name+'_rise',type='slide',axis=(0,0,1))
        add(root.find('equality'),'joint',joint1=name+'_rise',joint2=name+'_turn',
            polycoef=(0,o.get('pitch',.003)/(2*np.pi),0,0,0),solref=(.004,1))
        geom(cap,'cylinder',(0,0,0),(.027,.016),BRASS,mass=.04,friction=(1.3,.003,.0001))
        geom(cap,'box',(.012,0,.016),(.011,.002,.0005),STEEL)
    elif kind in ('tray','bin'):
        x,y,h = o.get('size',(.14,.23,.025 if kind=='tray' else .085))
        hcol = o.get('handle_rgba', tuple(np.clip(np.array(color[:3])*.88, .18, .88))+(1.,))
        geom(b,'box',(0,0,0),(x,y,.005),color)
        for s in [-1,1]:
            geom(b,'box',(s*(x-.005),0,h),(.005,y,h),color)
            geom(b,'box',(0,s*(y-.005),h),(x-.01,.005,h),color)
            if not o.get('no_handles'):
                geom(b,'box',(0,s*(y+.018),2*h),(.055,.018,.007),hcol)
    elif kind in ('collar','cup'):
        r,h = o.get('size',(.038,.051))
        if kind=='cup':
            geom(b,'cylinder',(0,0,.003),(r,.003),color)
        ring(b,r,h,color)
        if kind=='collar':
            for j,g in enumerate(b.findall('geom')):
                g.set('name',f'{name}_rim{j}')
    elif kind in ('wiping_board','board'):
        geom(b,'box',(0,0,0),o.get('size',(.16,.22,.012)),color,name=name+'_surface')
    elif kind=='socket':
        # 8 mm pins in 10 mm square openings on 36 mm centres.
        for i,x in enumerate((-.036,0,.036)):
            geom(b,'box',(x,0,.015),(.013,.005,.015),color,name=f'{name}_rim{i}')
        for i,y in enumerate((-.0215,.0215),3):
            geom(b,'box',(0,y,.015),(o.get("rim_half_width",.049),.0165,.015),BRASS,name=f'{name}_rim{i}')
        for i,x in enumerate((-.018,.018)):
            site = f'{name}_touch{i}'
            add(b,'site',name=site,type='box',size=(.017,.038,.016),pos=(x,0,.015),group=4)
            add(root.find('sensor'),'touch',name=site,site=site)
    else:
        sizes = {'sphere':(.035,), 'box':(.036,)*3, 'capsule':(.02,.05),'cylinder':(.035,.045)}
        geom(b,kind,(0,0,0),o.get('size',sizes[kind]),color,mass=o.get('mass',.15),name=name)
    for g in b.iter('geom'):
        if 'friction' in o:
            g.set('friction',val(o['friction']))
        if category=='objects' or o.get('active'):
            g.set('group','1')
    if moving and kind in ('tray','bin','cup'):
        parts = b.findall('geom')
        for g in parts:
            g.set('mass',val(o.get('mass',.24)/len(parts)))


def camera(w,name,eye,target,fovy):
    z = np.subtract(eye,target)
    z = z/np.linalg.norm(z)
    x = np.cross([0,0,1],z)
    x = x/np.linalg.norm(x) if np.linalg.norm(x)>1e-8 else np.array([1,0,0])
    add(w,'camera',name=name,pos=eye,xyaxes=np.r_[x,np.cross(z,x)],fovy=fovy)


def compose_scene(embodiment_id, world_spec=None, seed=0):
    spec = REGISTRY[embodiment_id]
    world = deepcopy(world_spec or {})
    z = world.setdefault('table_z',.75 if spec.mobile else 0.)
    hz = world.get('hz',500)
    if not 500 <= hz <= 960:
        raise ValueError('hz must be between 500 and 960')
    root = ET.fromstring('<mujoco><compiler angle="radian" autolimits="true"/><default/><asset/>'
                         '<worldbody/><actuator/><equality/><sensor/></mujoco>')
    add(root,'option',timestep=1/hz,integrator='implicitfast',cone='elliptic',impratio=10)
    add(add(root,'visual'),'global',offwidth=1920,offheight=1440)
    w = root.find('worldbody')
    add(w,'light',pos=(.4,-.6,z+2),dir=(0,.25,-1))
    parent = w
    if spec.mobile:
        parent = attach(root,w,load(ASSETS/'ridgeback/ridgeback.xml'))
        for j in BASE:
            add(root.find('actuator'),'position',joint=j,name='drive_'+j,kp=16000,kv=2800)
        for j in WHEELS:
            add(root.find('actuator'),'velocity',joint=j,name='spin_'+j,kv=.12)
        if spec.arms==2:
            geom(parent,'box',(0,0,.719),(.13,.43,.03),group=2)
    floor = 0 if spec.mobile else z-.75
    geom(w,'box',(0,0,floor-.04),(40,40,.04),(.58,.65,.72,1),name='floor')
    if world.get('table',not spec.mobile):
        geom(w,'box',world.get('table_pos',(.28,0,z-.03)),
             world.get('table_size',(.56,.82,.03)),(.73,.67,.56,1),name='table')
    mounts = world.get('base_mounts',[])
    sites,arms,fingers = [],[],[]
    for i in range(spec.arms):
        p = f'arm{i}_'
        robot = load(ASSETS/spec.xml,p)
        body = attach(root,parent,robot)
        mount = mounts[i] if i<len(mounts) else {}
        if not isinstance(mount,dict):
            mount = {'pos':mount}
        body.set('pos',val(mount.get('pos',(0,(.31-i*.62) if spec.arms==2 else 0,.75 if spec.mobile else z))))
        if 'quat' in mount:
            body.set('quat',val(mount['quat']))
        joints = [j.get('name') for j in body.iter('joint')]
        arms.append(joints[:spec.arm_dof])
        fingers.append(joints[spec.arm_dof:])
        sites.append(p+'eef')
        hand = body.find(f".//body[@name='{p}hand']")
        if hand is not None:
            add(hand,'site',name=sites[-1],pos=(0,0,.103),group=4)
        if world.get('adapter_pins'):
            # Rigid detachable dual-pin gauge referenced to the native TCP.
            wrist = next(node for node in body.iter('body') if node.find(
                f"./site[@name='{sites[-1]}']") is not None)
            tcp = wrist.find(f"./site[@name='{sites[-1]}']")
            origin = np.fromstring(tcp.get('pos'),sep=' ')
            if spec.jaw_width is None:
                origin[2] += .065
                tcp.set('pos',val(origin))
            hand = add(wrist,'body',name='pin_adapter',pos=origin,gravcomp=1)
            geom(hand,'box',(0,0,.015),(.028,.01,.005),BRASS,group=2)
            for j,x in enumerate((-.018,.018)):
                geom(hand,'cylinder',(x,0,.035),(.004,.015),STEEL,name=f'pin{j}',group=2)
                add(hand,'site',name=f'tip{j}',pos=(x,0,.05),group=4)
        if spec.precision and world.get('precision_tool')!='jaw':
            geom(hand,'box',(0,0,.118),(.028,.01,.005),BRASS,**{'class':'main'})
            for j,x in enumerate((-.018,.018)):
                geom(hand,'cylinder',(x,0,.138),(.004,.015),STEEL,name=f'pin{j}',**{'class':'main'})
                add(hand,'site',name=f'tip{j}',pos=(x,0,.153),group=4)
        for link in body.iter('body'):
            link.set('gravcomp','1')
        for g in body.iter('geom'):
            if 'collision' not in g.get('class','') and 'pad_box' not in g.get('class',''):
                g.set('group','2')
    if spec.precision and 'precision_tool' not in world:
        fixtures = world.setdefault('fixtures',[])
        for kind,pos in [('socket',(.47,0,z)),('threaded_cap',(.43,.23,z)),('collar',(.43,-.23,z))]:
            if not any(f.get('type')==kind for f in fixtures):
                fixtures.append(dict(type=kind,name=kind,pos=pos))
    for category in ('objects','fixtures','obstacles'):
        for i,o in enumerate(world.setdefault(category,[])):
            o.setdefault('name',f'{category}_{i}')
            add_object(root,o,category)
    cam = world.get('camera_pose',{})
    target = (.26,0,z+.34)
    camera(w,'ego',cam.get('pos',(.97,-1.22,z+1.03)),cam.get('target',target),cam.get('fovy',44))
    camera(w,'wide', (1.97,-2.36,1.99) if spec.mobile else (1.35,-1.53,z+1.19),
           (.13,0,.74) if spec.mobile else target, 36 if spec.mobile else 34)
    xml = ET.tostring(root,encoding='unicode')
    m = mj.MjModel.from_xml_string(xml)
    scene = Scene(embodiment_id,spec,world,xml,m,m.qpos0.copy(),tuple(sites),arms,fingers,seed)
    for a,f in zip(arms,fingers):
        scene.home[scene.indices(a)] = spec.home
        if spec.jaw_width is None:
            scene.home[scene.indices(f)] = [0,.19,.25,.2]*3 + [.85,.28,.33,.34]
        elif len(f)==2:
            scene.home[scene.indices(f)] = .035
    if spec.mobile:
        scene.home[scene.indices(BASE)] = world.get('base_pose',(0,0,0))
    return scene
