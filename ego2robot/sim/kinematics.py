"""Cartesian commands use rows in scene.sites order, rotations are matrices."""
from dataclasses import dataclass
import heapq
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation, Slerp
if __package__:
    from .embodiments import BASE
else:
    from embodiments import BASE


def min_jerk(p0,p1,u):
    t = np.clip(np.asarray(u),0,1)
    a,b = np.asarray(p0), np.asarray(p1)
    if t.ndim and a.ndim:
        t = t.reshape(t.shape+(1,)*a.ndim)
    return a+(b-a)*t**3*(10+t*(-15+6*t))


def slerp(r0,r1,u):
    """Interpolate rotation matrices or xyzw quaternions (SciPy convention)."""
    mat = np.shape(r0)==(3,3)
    r = (Rotation.from_matrix if mat else Rotation.from_quat)(np.stack([r0,r1]))
    out = Slerp([0,1],r)(np.clip(u,0,1))
    return out.as_matrix() if mat else out.as_quat()


def clamp_clearance(pos,table_z,clearance=.01):
    pos = np.array(pos,float,copy=True)
    pos[...,2] = np.maximum(pos[...,2],table_z+clearance)
    return pos


def synergy(name,closure=1.,phase=0.):
    """Four groups of abduction, proximal, medial and distal angles. Phase in cycles."""
    neutral = np.array([0,.1,.1,.1]*3+[.65,.14,.1,.1])
    goal = np.array({
        'pinch':[.15,.76,.58,.48,0,.18,.15,.1,-.09,.21,.16,.11,1.25,.42,.79,.65],
        'power_wrap':[0,1.09,1.24,.89]*3+[1.26,.67,1.08,.76],
        'tripod_twist':[0.]*16
    }[name],float)
    if name=='tripod_twist':
        # Opposite side fingers alternate tangential drive and recovery.
        # The middle finger rolls across the top during the handover.
        b,c = np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)
        def side(sign):
            return [-sign*(.272-.046*b+.12*sign*c),.235+.193*b,.64-.191*b,.08]
        middle = [.16*b,.50+.13*c,.72+.12*c,.28]
        goal = np.r_[side(1),middle,side(-1),1.,.46,.63,.5]
    return neutral+np.clip(closure,0,1)*(goal-neutral)


@dataclass
class IKResult:
    qpos: np.ndarray
    success: bool
    err_m: float
    err_rad: float
    iterations: int


def solve_ik(scene, positions, rotations=None, previous=None, base=None, fingers=None,
             clearance=None, tol=.00025, angle_tol=.002, max_iter=100, damping=.012):
    m = scene.model
    d = scene.data(previous)
    count = len(scene.sites)
    targets = np.asarray(positions,float).reshape(count,3)
    if clearance is not None:
        targets = clamp_clearance(targets,scene.world['table_z'],clearance)
    if rotations is not None:
        rotations = np.broadcast_to(rotations,(count,3,3))
    active = sum(scene.arms,[])
    if scene.spec.mobile:
        if base is None:
            active = list(BASE)+active
        else:
            d.qpos[scene.indices(BASE)] = base
    if fingers is not None:
        keys = sum(scene.fingers,[])
        vals = synergy(**fingers) if isinstance(fingers,dict) else fingers
        d.qpos[scene.indices(keys)] = np.clip(vals,*np.array([m.joint(k).range for k in keys]).T)
    ids = np.array([m.joint(k).id for k in active])
    qi,vi = m.jnt_qposadr[ids],m.jnt_dofadr[ids]
    lo,hi = m.jnt_range[ids].T.copy()
    lo[~m.jnt_limited[ids].astype(bool)] = -np.inf
    hi[~m.jnt_limited[ids].astype(bool)] = np.inf
    d.qpos[qi] = np.clip(d.qpos[qi],lo,hi)
    jp,jr = np.zeros((2,3,m.nv))
    for it in range(max_iter+1):
        mj.mj_fwdPosition(m,d)
        J,errors = [],[]
        pe = re = 0.
        for i,name in enumerate(scene.sites):
            site = d.site(name)
            mj.mj_jacSite(m,d,jp,jr,site.id)
            delta = targets[i]-site.xpos
            pe = max(pe,np.linalg.norm(delta))
            J.append(jp[:,vi])
            errors.append(delta)
            if rotations is not None:
                rot = Rotation.from_matrix(rotations[i]@site.xmat.reshape(3,3).T).as_rotvec()
                re = max(re,np.linalg.norm(rot))
                J.append(.22*jr[:,vi])
                errors.append(.22*rot)
        ok = pe<=tol and re<=angle_tol
        if ok or it==max_iter:
            return IKResult(d.qpos.copy(),bool(ok),float(pe),float(re),it)
        J = np.vstack(J)
        gram = np.einsum("ij,kj->ik",J,J)
        dq = J.T@np.linalg.solve(gram+damping**2*np.eye(len(J)),np.concatenate(errors))
        d.qpos[qi] = np.clip(d.qpos[qi]+dq/max(1,np.max(np.abs(dq))/.18),lo,hi)


DOWN = np.diag([1.,-1.,-1.])


def adapt_parallel_jaw_drawer(handle, axis, travel=.16,n=40,width=.018):
    axis = np.asarray(axis,float)/np.linalg.norm(axis)
    x = np.cross(axis,DOWN[:,2])
    if np.linalg.norm(x)<1e-8:
        raise ValueError('handle pull needs a horizontal component')
    x /= np.linalg.norm(x)
    R = np.column_stack((x,axis,np.cross(x,axis)))
    return [dict(positions=handle+axis*t,rotations=R,jaw=width)
            for t in min_jerk(0,travel,np.linspace(0,1,n))]


def adapt_cap_unscrew_dual_jaw(brace,cap,angle=np.deg2rad(210),n=24):
    out = []
    strokes = int(np.ceil(abs(angle)/1.3))
    for _ in range(strokes):
        for a,b,width in [(0,angle/strokes,.049),(angle/strokes,0,.08)]:
            for t in np.r_[np.full(max(1,n//3),a),min_jerk(a,b,np.linspace(0,1,n))]:
                R = Rotation.from_rotvec([0,0,t]).as_matrix()@DOWN
                out.append(dict(positions=[brace,cap],rotations=[DOWN,R],jaw=[.073,width]))
    return out


def adapt_cap_unscrew_dexterous(cap,cycles=6,n=None):
    """Cap centre for the 54 mm fixture, fixed arm, 32 samples per finger cycle."""
    wrist = np.asarray(cap)+[-.007,0,.037]
    return [dict(positions=wrist,rotations=DOWN,fingers=synergy('tripod_twist',phase=t))
            for t in np.linspace(.5,.5+cycles,n or cycles*32+1)]


def adapt_wiping_sweep(points,n=30,normal=(0,0,1)):
    normal = np.asarray(normal,dtype=float)/np.linalg.norm(normal)
    x = np.eye(3)[np.argmin(np.abs(normal))]
    y = np.cross(-normal,x)
    y /= np.linalg.norm(y)
    R = np.column_stack((np.cross(y,-normal),y,-normal))
    if np.max(np.abs(np.diff(points,axis=0)@normal))>1e-7:
        raise ValueError('non-planar stroke')
    return [dict(positions=p,rotations=R) for a,b in zip(points,points[1:])
            for p in min_jerk(a,b,np.linspace(0,1,n))]


def adapt_precision_insert(start,socket_top,depth=.01,n=36):
    top = np.asarray(socket_top,float)
    pre = top+[0,0,.09]
    return [dict(positions=p,rotations=DOWN) for a,b in [(start,pre),(pre,top+[0,0,.05-depth])]
            for p in min_jerk(a,b,np.linspace(0,1,n))]


def _route(start,end,obstacles,radius):
    """Visibility graph around conservative, footprint-inflated rectangles."""
    nodes = [np.asarray(start,float),np.asarray(end,float)]
    boxes = []
    for o in obstacles:
        center = np.array(o['pos'][:2])
        size = np.broadcast_to(np.atleast_1d(o['size'])[:2],(2,))
        if 'quat' in o or 'euler' in o:
            size = np.full(2,np.linalg.norm(o['size']))
        half = size+radius
        boxes.append((center-half,center+half))
        nodes.extend(center+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*(half+.002))

    def clear(a,b):
        for lo,hi in boxes:
            direction = np.where(np.abs(b-a)<1e-12,1e-12,b-a)
            u,v = (lo-a)/direction,(hi-a)/direction
            if max(0,np.minimum(u,v).max())<=min(1,np.maximum(u,v).min()):
                return False
        return True

    queue,seen = [(0.,0,[0])],set()
    while queue:
        cost,i,path = heapq.heappop(queue)
        if i==1:
            return np.array(nodes)[path]
        if i in seen:
            continue
        seen.add(i)
        for j,b in enumerate(nodes):
            if j not in seen and clear(nodes[i],b):
                heapq.heappush(queue,(cost+np.linalg.norm(nodes[i]-b),j,path+[j]))
    raise ValueError('no collision-free base path')


def adapt_mobile_bimanual(start,end,handles,obstacles=(),n=40,radius=.66):
    path = _route(start[:2],end[:2],obstacles,radius)
    out = []
    for i,(a,b) in enumerate(zip(path,path[1:])):
        for u in min_jerk(0,1,np.linspace(0,1,n)):
            yaw = start[2]+(end[2]-start[2])*(i+u)/(len(path)-1)
            R = Rotation.from_euler('z',yaw-start[2]).as_matrix()
            xy = a+u*(b-a)
            pts = (np.asarray(handles)-np.r_[start[:2],0])@R.T+np.r_[xy,0]
            out.append(dict(positions=pts,rotations=R@DOWN,base=np.r_[xy,yaw]))
    return out
