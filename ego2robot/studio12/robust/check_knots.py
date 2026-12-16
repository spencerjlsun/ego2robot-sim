"""Independent source-waypoint check of the two pre-interpolation knot tables."""
from stress import *
TCP=.1029
SIDES=['left','right']

class Timeline:
    """One 30 Hz clock shared by both hands. A pose is x,y,z,yaw_deg,jaw_setpoint_m."""
    def __init__(self,l,r,start=0):
        self.key=[(0,'ready',start,np.array([l,r],float))]
    def go(self,name,n,source_frame,l=None,r=None):
        i,_,src,old=self.key[-1]
        assert source_frame>=src and n>=1
        self.key.append((i+n,name,source_frame,np.array([old[0] if l is None else l,old[1] if r is None else r],float)))
    def samples(self):
        phase=[];src=[];pose=[]
        for (a,_,t0,prev),(b,name,t1,nxt) in zip(self.key,self.key[1:]):
            for j in range(a+(a>0),b+1):
                u=(j-a)/(b-a)
                phase.append(name);src.append(t0+u*(t1-t0))
                pose.append(prev+(nxt-prev)*u**3*(10-15*u+6*u*u))
        return phase,np.asarray(src),np.asarray(pose)
def goal_quat(yaw):
    return (Rot.from_euler('z',yaw,degrees=True)*Rot.from_euler('x',np.pi)).as_quat()

def solve(m,side,poses,orientation,seed=None):
    """Damped least squares with continuation and independent world-frame FK errors."""
    d=mj.MjData(m)
    sid=m.site(side+'_tcp').id
    off=SIDES.index(side)*9
    hand=m.body(side+'_hand').id
    J=np.zeros((6,m.nv))
    lo,hi=m.jnt_range[off:off+7].T
    if seed is None:seed=[0,-.35,0,-2.2,0,1.8,.78]
    q=np.array(seed,float);qs=[];stats=[]
    for i,(pose,R) in enumerate(zip(poses,Rot.from_quat(orientation(poses[:,3])).as_matrix())):
        for j in range(140):
            d.qpos[off:off+7]=q
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            b=d.body(hand)
            orient=b.xmat.reshape(3,3)
            tcp=b.xpos+TCP*orient[:,2]
            err=np.r_[pose[:3]-tcp,Rot.from_matrix(R@orient.T).as_rotvec()]
            mj.mj_jac(m,d,J[:3],J[3:],tcp,hand)
            jac=J[:,off:off+7]
            if np.linalg.norm(err)<1.e-9:break
            step=jac.T@np.linalg.solve(jac@jac.T+1.e-7*np.eye(6),err)
            q=np.clip(q+step/max(1.,np.abs(step).max()/.18),lo+.012,hi-.012)
        if np.linalg.norm(err)>1.e-6:
            raise ValueError((side,i,pose,q,err))
        qs.append(q.copy())
        stats.append([np.linalg.norm(err[:3]),np.linalg.norm(err[3:]),np.linalg.svd(jac,compute_uv=False)[-1]])
    return np.array(qs),np.array(stats)

def tray_quat(yaw):
    right=np.asarray(yaw)>90
    return (Rot.from_euler('z',yaw-180.*right,degrees=True)*Rot.from_euler('x',np.where(right,-12.,12.),degrees=True)*Rot.from_euler('z',180.*right,degrees=True)*Rot.from_euler('x',np.pi)).as_quat()

def check(k):
    s=Scene(k)
    tl=Timeline(0.,0.)
    tl.key=[(i,name,fr,np.array(pos))for i,name,fr,pos in read(D/k/'waypoints.json')]
    phase,_,tcp=tl.samples()
    if s.family=='tray':
        poses=np.array(s.plan['poses'])
        for tag,i,j in [('transfer',0,1),('return',1,2)]:
            ids=np.flatnonzero(np.array(phase)==tag)
            if not len(ids):continue
            u=np.arange(1,len(ids)+1)/len(ids)
            h=u**3*(10-15*u+6*u*u)
            center=poses[i][:2]+h[:,None]*(poses[j][:2]-poses[i][:2])
            R=Rot.from_euler('z',tcp[ids,0,3],degrees=True).as_matrix()[:,:2,:2]
            for side,off in enumerate([[.052,.096],[-.049,-.096]]):
                tcp[ids,side,:2]=center+R@off
    orientation=tray_quat if s.family=='tray' else goal_quat
    q=np.column_stack([solve(s.m,name,tcp[:,i],orientation)[0] for i,name in enumerate(SIDES)])
    saved=s.z['joints_rad'].reshape(s.n,-1)
    err=abs(q-saved).max()
    assert err<1e-9 and np.max(abs(q-s.q))<1e-9
    assert np.array_equal(s.w,tcp[:,:,4])
    return dict(id=k,pose_difference_rad=float(err),stored_vs_waypoint_max_rad=float(abs(s.q-q).max()),changed_entries=int((s.q!=saved).sum()))

if __name__=='__main__':
    rows=[check(k) for k in ['hoyer_pick-04860','hoyer_tray-03300']]
    print(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'knot_check.json',rows)
