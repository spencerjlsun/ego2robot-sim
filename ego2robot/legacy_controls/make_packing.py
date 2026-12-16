"""Regenerate all 40 transfers from 20 annotated events and re-solve the Panda joint path."""
from stock_fixture import stock_arm, MESH, ROOT, TCP
import dual_control as v
import numpy as np
import mujoco as mj
import json,math
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
SOURCE=ROOT/'packing'
EVENTS=json.loads((SOURCE/'events.json').read_text())
FPS=15
SUB=64
DT=1/(FPS*SUB)
ITEMS=('tube','sponge')
SIZE={'tube':(.023,.075,.027),'sponge':(.056,.078,.032)}
STYLE={'tube':(.18,.63,.63,1),'sponge':(.98,.82,.12,1)}
H=.113
OPEN={'tube':.044,'sponge':.066}
def num(a):return ' '.join(f'{u:.12g}' for u in a)
def lens(cx,view):
    # In the operator's view local +X runs along the table to the right.
    if view=='ego':yaw,pitch,f,z,u,v=0,49,844,.731,642,314
    else:yaw,pitch,f,z,u,v=21,27,953,1.61,730,492
    a,b=np.deg2rad([yaw,pitch])
    c=np.cos;s=np.sin
    R=np.array([[c(a),-s(a),0],[-s(a)*s(b),-c(a)*s(b),-c(b)],[s(a)*c(b),c(a)*c(b),-s(b)]])
    K=np.array([[f,0,639.5],[0,f,359.5],[0,0,1.]])
    t=np.array([(u-639.5)/f,(v-359.5)/f,1])*z-R@[cx,.050,.019]
    return K,R,t
def backproject(cx,uv,z):
    K,R,t=lens(cx,'ego')
    p=-R.T@t
    d=R.T@np.linalg.solve(K,[*uv,1.])
    return p+d*(z-p[2])/d[2]
def item_pose(cx,name,inside,uv,degrees):
    z=SIZE[name][2]/2
    if inside:
        # Two lanes. The narrow item goes left and the wide item right.
        return np.array([cx+(-.043 if name=='tube' else .028),.050,z+.004,0.])
    p=backproject(cx,uv,z)
    if abs(p[0]-cx)<.120:p[1]=min(p[1],-.073)
    else:p[1]=min(p[1],-.056 if name=="sponge" and abs(p[0]-cx)<.156 else -.012)
    yaw=np.clip(-math.radians(degrees),-.53,.53)
    return np.r_[p,yaw]
def starts(cx):
    return {n:item_pose(cx,n,False,uv,deg) for n,uv,deg in [('tube',(456,406),3.7),('sponge',(840,386),-7.)]}
def model(cx,dest):
    root=stock_arm()
    root.find('compiler').set('meshdir',MESH)
    asset=root.find('asset'); world=root.find('worldbody')
    for item in list(asset):
        if item.get('name') in ['surface','peel']:asset.remove(item)
    for item in list(world):
        if item.tag in ('light',) or item.get('name')=='link0':continue
        world.remove(item)
    root.find('visual/global').attrib.update(offwidth='1280',offheight='720')
    root.find('visual/quality').attrib.update(shadowsize='1024',offsamples='2')
    root.find('option').set('timestep',str(DT))
    for view in ['ego','wide']:
        K,R,t=lens(cx,view)
        ET.SubElement(world,'camera',name=view,pos=num(-R.T@t),xyaxes=num(np.r_[R[0],-R[1]]),
                      fovy=str(np.degrees(2*np.arctan(360/K[0,0]))))
    def box(parent,name,pos,size,color,**params):
        return ET.SubElement(parent,'geom',name=name,pos=num(pos),size=num(np.asarray(size)*.5),type='box',
                             rgba=num(color),solref='.003 1',**params)
    box(world,'desk',(cx,0,-.020),(1.32,1.1,.04),(.65,.73,.69,1))
    color=(.85,.90,.93,1)
    box(world,'bin_floor',(cx,.05,.002),(.196,.137,.004),color)
    for i,s in enumerate([-1,1]):
        box(world,'bin_side'+str(i),(cx+s*.096,.05,.022),(.004,.137,.039),color)
        box(world,'bin_end'+str(i),(cx,.05+s*.0665,.022),(.188,.004,.039),color)
    for name,p in starts(cx).items():
        body=ET.SubElement(world,'body',name=name,pos=num(p[:3]),euler=num([0,0,p[3]]))
        ET.SubElement(body,'freejoint',name=name+'_free')
        box(body,name,(0,0,0),SIZE[name],STYLE[name],mass='.033' if name=='tube' else '.025',
            condim='6',friction='.82 .004 .001')
        if name=='tube':
            for i,s in enumerate([-1,1]):
                box(body,'cap'+str(i),(0,s*.027,.01355),(.022,.019,.00025),(.92,.94,.90,1),mass='0',contype='0',conaffinity='0')
        else:
            box(body,'stripe',(0,0,-.009),(.0564,.0784,.004),(.10,.35,.24,1),mass='0',contype='0',conaffinity='0')
    ET.indent(root)
    ET.ElementTree(root).write(dest/'scene.xml',encoding='unicode')
    return mj.MjModel.from_xml_path(str(dest/'scene.xml'))
def design(cx):
    current=starts(cx)
    start=np.array([cx,.01,.178,0.,.062])
    orders=[];legs=[]
    for j,event in enumerate(EVENTS['movements']):
        inside=event['direction']=='in'
        order=ITEMS if inside else ITEMS[::-1]
        for name in order:
            info=event[name];a=current[name];b=item_pose(cx,name,inside,info['end_uv'],info['end_deg'])
            # Raise the grip slightly for the compliant pads at the table.
            grip=SIZE[name][0]-.0024;opened=OPEN[name]
            current[name]=b
            orders.append(dict(id=len(orders)+1,cycle=event['cycle'],direction=event['direction'],item=name,
                source_contact_frames=[info['on'],info['off']],source_destination_uv=info['end_uv'],
                source_axis_deg=info['end_deg'],start=a,goal=b))
            def leg(phase,p,z,w,floor):
                legs.append((phase,np.r_[p[:2],z,p[3],w],floor,orders[-1]))
            leg('approach',a,H,opened,7)
            leg('pre_grasp',a,a[2]+.0012,opened,9)
            leg('grasp',a,a[2]+.0012,grip,6)
            leg('lift',a,H,grip,9)
            leg('transfer',b,H,grip,8)
            leg('place',b,b[2]+.002,grip,9)
            leg('release',b,b[2]+.002,opened,6)
            leg('retreat',b,H,opened,9)
    return start,legs,orders
def sample(start,legs,counts):
    prev=start; rows=[]; blocks=[]
    for j,((phase,target,lo,op),N) in enumerate(zip(legs,counts)):
        before=len(rows)
        for i in range(int(j!=0),N+1):
            u=i/N
            val=prev+(target-prev)*(u**3*(10+u*(-15+6*u)))
            theta=val[3]+np.pi/2
            quat=[math.cos(theta/2),math.sin(theta/2),0.,0.]
            rows.append(dict(frame_idx=len(rows),timestamp_s=len(rows)/FPS,phase=phase,operation=op['id'],cycle=op['cycle'],
                direction=op['direction'],item=op['item'],pos_xyz_base=val[:3],quat_xyzw_base=quat,
                gripper_setpoint_m=val[4],gripper_cmd='close' if phase=='grasp' else 'open' if phase in ('release','approach','retreat','pre_grasp') else 'hold',
                is_corrected_from_human=True,correction_tag='serial_two_lane_sort',source_contact_frames=op['source_contact_frames']))
        blocks.append((max(0,before-1),len(rows)-1))
        prev=target
    # Each pair of serial arm operations is associated with one simultaneous human event.
    knots=[0]+[blocks[j][1] for j in range(15,len(blocks),16)]
    human=[EVENTS['first']]+[e['to_frame'] for e in EVENTS['movements']]
    human[-1]=EVENTS['last']
    for r,src in zip(rows,np.interp(np.arange(len(rows)),knots,human)):
        r.update(source_frame_idx=int(round(src)),source_time_s=src/30.)
    return rows,blocks
def solve(m,cx):
    start,legs,ops=design(cx)
    prev=start; counts=[]
    for phase,target,lo,op in legs:
        counts.append(max(lo,math.ceil(FPS*1.875*max(np.linalg.norm(target[:3]-prev[:3])/.482,abs(target[3]-prev[3])/1.28,abs(target[4]-prev[4])/.130))))
        prev=target
    for trial in range(4):
        rows,blocks=sample(start,legs,counts)
        q,stats=ik(m,rows)
        t=np.arange(len(rows))/FPS
        sp=CubicSpline(t,q,bc_type='clamped')
        grid=np.arange(8*(len(t)-1)+1)/(FPS*8)
        ratio=np.maximum.reduce([np.max(np.abs(sp(grid,k))/bound,axis=1)**(1/k) for k,bound in enumerate([v.VEL,v.ACC,v.JERK],1)])
        print("trial",trial,len(rows),ratio.max(),ratio.argmax()//8,q.min(axis=0),q.max(axis=0),flush=True)
        if ratio.max()<.991:break
        for j,(a,b) in enumerate(blocks):
            f=ratio[a*8:b*8+1].max()
            if f>=.991:counts[j]=math.ceil(counts[j]*f*1.055)
    assert ratio.max()<1
    for op in ops:op['robot_frames']=[blocks[(op['id']-1)*8][0],blocks[op['id']*8-1][1]]
    return rows,ops,q,stats

def ik(m,rows,seed=None):
    """Damped Jacobian with warm starts. Keep the redundant coordinate on the same branch."""
    d=mj.MjData(m)
    tcp=m.site('tcp').id
    J=np.empty((6,m.nv))
    low,high=m.jnt_range[:7].T
    yaw=0 if rows[0]['quat_xyzw_base'][1]==0 else np.pi/2
    if seed is None and rows[0]['correction_tag']=='short_side': seed=[-.4,-.4,.2,-2.35,.05,1.9,-1.]
    if seed is None: seed=[0,-.45,0,-2.35,0,1.9,.785398-yaw]
    q=np.array(seed,dtype=float)
    qs=[]; stats=[]
    for r in rows:
        goal=Rot.from_quat(r['quat_xyzw_base']).as_matrix()
        for it in range(120):
            d.qpos[:7]=q
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            hand=d.body('hand')
            R=hand.xmat.reshape((3,3))
            point=hand.xpos+TCP*R[:,2]
            err=np.r_[r['pos_xyz_base']-point,Rot.from_matrix(goal@R.T).as_rotvec()]
            mj.mj_jac(m,d,J[:3],J[3:],point,m.body('hand').id)
            jac=J[:,:7].copy()
            jac[:,2]=0.
            if np.linalg.norm(err)<1e-9: break
            step=jac.T@np.linalg.solve(jac@jac.T+1.e-7*np.eye(6),err)
            q=np.clip(q+step/max(1.,np.max(np.abs(step))/.18),low+.015,high-.015)
        if np.linalg.norm(err)>1.e-6:
            raise ValueError((r['frame_idx'],q,err))
        qs.append(q.copy())
        stats.append([np.linalg.norm(err[:3]),np.linalg.norm(err[3:]),np.linalg.svd(jac,compute_uv=False)[-1]])
    return np.array(qs),np.array(stats)

def build():
    m=model(.466,SOURCE)
    rows,ops,q,stats=solve(m,.466)
    assert len(rows)==2782 and len(ops)==40 and np.isfinite(q).all()
    def save(name,items):
        (SOURCE/name).write_text(json.dumps(items,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':')))
    data=[]
    for i,row in enumerate(rows):
        item={k:row[k] for k in ('phase','item','operation','gripper_setpoint_m','pos_xyz_base','quat_xyzw_base')}
        data.append(dict(item,joint_positions_rad=q[i]))
    save('motion.json',data)
    save('operations.json',[{k:r[k] for k in ('direction','cycle','goal','robot_frames')} for r in ops])
    return dict(frames=len(rows),moves=len(ops),ik_max_m=stats[:,0].max(),ik_max_rad=stats[:,1].max())
