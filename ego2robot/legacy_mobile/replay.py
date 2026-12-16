"""Independent verification of the English report's calibration and mobile protocols.

The archive is read-only. Recompute frame clocks, annotation residuals, wheel
odometry, and the mobile pickup simulation. Compare original Panda joint tracks
against the current unmodified Panda FK. Never include these in the V8 cohort.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid


def read_table(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf8'))))


def write_rows(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def column(rows,k):
    return np.array([r[k] for r in rows])


def distance(v):
    return np.linalg.norm(v,axis=-1)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pickup(root,rows,paper,hz,out):
    t0=perf_counter()
    scene=root/'suite/05_mobile_pick/scene.xml'
    assert json.loads((scene.parent/'eef_trajectory.json').read_text())==rows
    m=mj.MjModel.from_xml_path(str(scene))
    dt=m.opt.timestep
    sub=round(1/(hz*dt))
    assert sub==64
    n=len(rows)
    ts=np.arange(n)/hz
    base=column(rows,'base_xyyaw')
    joints=column(rows,'joint_positions_rad')
    jaw=column(rows,'gripper_setpoint_m')
    # Integrate the stored mecanum wheel angles without using the base waypoints.
    k=.319+.2755
    J=np.array([[1,-1,-k],[1,1,k],[1,1,-k],[1,-1,k]])/.0759
    local_steps=np.einsum('ij,jk->ik',np.diff(column(rows,'wheel_positions_rad'),axis=0),np.linalg.pinv(J.T))
    theta=base[0,2]+np.cumsum(local_steps[:,2])-local_steps[:,2]*.5
    dx,dy=local_steps[:,:2].T
    delta=np.c_[np.cos(theta)*dx-np.sin(theta)*dy,np.sin(theta)*dx+np.cos(theta)*dy,local_steps[:,2]]
    error=(base[0]+delta.cumsum(axis=0))-base[1:]
    assert max(distance(error))<.0002
    # Reconstruct commanded base, arm and jaw at the original 960 Hz.
    spline=CubicSpline(ts,np.c_[base,joints,jaw],bc_type='clamped')
    t=np.arange((n-1)*sub+1)*dt
    q=spline(t)
    dq=spline(t,1)
    c,s=np.cos(q[:,2]),np.sin(q[:,2])
    twist=np.c_[c*dq[:,0]+s*dq[:,1],-s*dq[:,0]+c*dq[:,1],dq[:,2]]
    wheels=np.einsum('ij,jk->ik',twist,J.T)
    phi=cumulative_trapezoid(wheels,t,axis=0,initial=0)
    speed=distance(dq[:,:2])
    assert np.max(abs(wheels[::sub]-column(rows,'wheel_velocities_rad_s')))<1.e-7
    dep=next(i for i,r in enumerate(rows)if r['phase']=='depart_loaded')
    loaded=float(speed[dep*sub:].sum()*dt)
    assert round(loaded,3)==.852
    cups=['glass1','glass2','glass3']
    cup_body=np.array([m.body(name).id for name in cups])
    body=[m.body(id).name or 'world' for id in m.geom_bodyid]
    geom=[m.geom(i).name or body[i] for i in range(m.ngeom)]
    pads=['left_pad','right_pad']
    d=mj.MjData(m)
    d.qpos[:10]=q[0,:10]
    d.qpos[10:12]=q[0,10]*.5
    mj.mj_forward(m,d)
    support_trace=[]; position_trace=[]; force_trace=[]; grip_order=[]
    min_dot=np.ones(3);peak_lift=np.zeros(3)
    force=np.zeros(6)
    pad_min=np.inf
    missed=0
    for j,(u,v) in enumerate(zip(q,dq)):
        i=j//sub
        d.qpos[:10]=u[:10]; d.qvel[:10]=v[:10]
        d.qpos[12:16]=phi[j]; d.qvel[12:16]=wheels[j]
        d.qfrc_applied[:10]=d.qfrc_bias[:10]
        d.qfrc_applied[12:16]=d.qfrc_bias[12:16]
        d.qfrc_applied[10:12]=np.clip(8500*(u[10]/2-d.qpos[10:12])+34*(v[10]/2-d.qvel[10:12]),-14,14)
        mj.mj_step(m,d)
        support=set()
        pad=[0.,0.]
        active='glass'+str(rows[i]['cup_id'])
        for z,contact in enumerate(d.contact):
            a,b=contact.geom
            if body[b] in cups:a,b=b,a
            if body[a] in cups:
                if geom[b]=='tray':support.add(body[a])
                if geom[b] in pads and body[a]==active:
                    mj.mj_contactForce(m,d,z,force)
                    pad[pads.index(geom[b])]+=max(0.,force[0])
        if rows[i]['phase']in ('lift','transfer','place'):
            pad_min=min(pad_min,min(pad))
            missed+=int(min(pad)<.1)
        if j%4==0:
            min_dot=np.minimum(min_dot,d.xmat[cup_body,-1])
            peak_lift=np.maximum(peak_lift,d.xpos[cup_body,2]-(.75+.052))
        if j%sub==0:
            support_trace.append(sorted(support))
            position_trace.append(d.site('tcp').xpos.copy())
            force_trace.append(pad)
            if max(pad)>.01 and (not grip_order or grip_order[-1]!=active):
                grip_order.append(active)
    tilt=np.degrees(np.arccos(np.clip(min_dot,-1,1)))
    err=distance(column(rows,'pos_xyz_world')-position_trace)
    drops=np.array([[.287,.166],[.328,.304],[.425,.197]])
    end=(d.xpos[cup_body]-[base[-1,0],base[-1,1],.75])@R.from_euler('z',base[-1,2]).as_matrix()
    slot_error=distance(end[:,:2]-drops)
    placements=[i for i in range(1,n) if len(support_trace[i])>len(support_trace[i-1])]
    assert support_trace==[r['tray_supports']for r in rows]
    assert np.array_equal(np.max(force_trace,axis=1)>.01,column(rows,'contact_flag'))
    assert grip_order==cups and not missed and max(err)<1e-6 and max(tilt)<6 and min(peak_lift)>.124
    assert support_trace[-1]==cups and max(force_trace[-1])<=.01 and max(slot_error)<.013
    fig=np.genfromtxt(io.BytesIO(paper.read('figures/pickup.csv')),delimiter=',',skip_header=1)
    rebuilt=np.c_[np.arange(n),ts,speed[::sub],list(map(len,support_trace))]
    assert np.max(abs(fig-rebuilt))<1e-9
    np.savetxt(out/'legacy_mobile_pickup.csv',np.c_[rebuilt,base,err],delimiter=',',comments='',
               header='frame,time_s,speed_m_s,cups_on_tray,base_x_m,base_y_m,base_yaw_rad,tcp_error_m')
    return dict(frames=n,hz=hz,steps=len(t),step_hz=1/dt,wall_s=perf_counter()-t0,
                loaded_m=loaded,path_m=speed.sum()*dt,cups=len(support_trace[-1]),order=grip_order,
                model_sha256=digest(scene.read_bytes()),placement_frames=placements,departure_frame=dep,
                peak_tilt_deg=float(tilt.max()),lift_m=peak_lift.tolist(),tray_xy_error_m=slot_error.tolist(),
                wheel_xy_error_m=float(max(distance(error[:,:2]))),wheel_yaw_error_rad=float(max(abs(error[:,2]))),
                peak_tcp_error_m=max(err),min_pad_N=pad_min,missed_hold_steps=missed,
                max_speed_m_s=float(speed.max()),peak_trace_error=float(np.max(abs(fig-rebuilt))),
                published_trace_reproduced=True)


def navigation(root,rows,paper,hz,out):
    t0=perf_counter()
    folder=root/'expansion/06_nav'
    assert json.loads((folder/'base_trajectory.json').read_text())==rows
    with np.load(folder/'aria_motion.npz') as data:
        points=data['room_points_xyz']
    low=points[(points[:,2]>.125)&(points[:,2]<.345)]
    cloud=cKDTree(low[cKDTree(low).query(low,k=5)[0][:,-1]<.060,:2])
    xy=column(rows,'pos_xyz_room')[:,:2]
    yaw=column(rows,'yaw_rad_unwrapped')
    rate=column(rows,'wheel_rad_s_left_right')
    # Independent 300 Hz propagation of the two wheel speeds on SE(2).
    step=20
    v=np.repeat(rate[:-1].mean(1)*.033,step)
    w=np.repeat((rate[:-1,1]-rate[:-1,0])*.033/.16,step)
    ds=v/(hz*step)
    da=w/(hz*step)
    heading=yaw[0]+np.r_[0.,np.cumsum(da)]
    mid=heading[:-1]+da/2
    increments=np.c_[np.cos(mid),np.sin(mid)]*(ds*np.sinc(da/(2*np.pi)))[:,None]
    path=xy[0]+np.vstack((np.zeros(2),np.cumsum(increments,axis=0)))
    err=distance(path[::step]-xy)
    yawerr=abs(heading[::step]-yaw)
    assert max(err)<1e-7 and max(yawerr)<1e-7,(max(err),max(yawerr))
    boxes=np.array([[float(r[k])for k in ('xmin','xmax','ymin','ymax')]for r in read_table(paper.read('figures/room.csv'))])
    delta=np.maximum(np.maximum(path[:,None,:]-boxes[None,:,1::2],boxes[None,:,::2]-path[:,None,:]),0)
    clearance=distance(delta).min(1)-.13
    cloud_margin=cloud.query(path)[0]-.13
    assert min(clearance)>.04 and min(cloud_margin)>.04
    assert np.max(abs(cloud_margin[::step]-column(rows,'cloud_clearance_m')))<1e-7
    assert np.max(abs(clearance[::step]-column(rows,'model_clearance_m')))<1e-7
    step_area=np.flatnonzero((path[:,0]>=2)&(path[:,0]<=2.52))
    side=np.flatnonzero((path[:,1]>1.05)&(path[:,1]<1.65)&(path[:,0]>4.46))
    goal=np.array([3.84,1.39])-path[-1]
    aim=np.array([np.cos(heading[-1]),np.sin(heading[-1])])@goal/distance(goal)
    passed=bool(step_area.max()<side.min() and path[step_area,1].min()>.32 and path[side,0].max()<4.83
        and 3.78<path[-1,0]<4.1 and 1.985<path[-1,1]<2.10 and aim>np.cos(np.deg2rad(3))
        and np.max(abs(v[-100:]))<1e-4 and np.max(abs(w[-100:]))<1e-4)
    assert passed
    fig=np.genfromtxt(io.BytesIO(paper.read('figures/route.csv')),delimiter=',',skip_header=1)
    rebuilt=np.c_[column(rows,'timestamp_s'),column(rows,'head_xyz_room')[:,:2],path[::step]]
    assert np.max(abs(fig-rebuilt))<1e-7
    length=distance(np.diff(path[::step],axis=0)).sum()
    assert round(length,2)==6.91
    np.savetxt(out/'legacy_mobile_route.csv',np.c_[rebuilt,heading[::step],clearance[::step],cloud_margin[::step]],delimiter=',',comments='',
               header='time_s,head_x_m,head_y_m,base_x_m,base_y_m,yaw_rad,box_clearance_m,cloud_clearance_m')
    return dict(frames=len(rows),hz=hz,step_hz=hz*step,steps=len(ds),path_m=float(length),wheel_integral_m=float(np.abs(ds).sum()),
        wall_s=perf_counter()-t0,max_speed_m_s=max(abs(v)),max_yaw_rate_rad_s=max(abs(w)),success=passed,
        min_box_clearance_m=min(clearance),min_cloud_clearance_m=min(cloud_margin),peak_xy_error_m=max(err),
        peak_yaw_error_rad=max(yawerr),peak_trace_error=float(np.max(abs(fig-rebuilt))),published_trace_reproduced=True)


def landmarks(paper):
    points=read_table(paper.read('figures/registration.csv'))
    result=[]
    # The annotation archive contains 6 fitting points and 8 held-out points.
    for case in dict.fromkeys(p['case'] for p in points):
        subset=[p for p in points if p['case']==case]
        def uv(k):
            return np.array([[float(p[k+'_u']),float(p[k+'_v'])]for p in subset])
        errs={key+'_px':float(distance(uv(key)-uv('source')).mean()) for key in ('initial','registered')}
        result.append(dict(case=case,role=subset[0]['role'],n=len(subset),**errs))
    expected={'packing':(34.41,6.47),'fruit':(28.69,.23),'erase':(91.97,.07),'close':(4.03,.73),'insert':(27.31,13.07)}
    assert all((round(d['initial_px'],2),round(d['registered_px'],2))==expected[d['case']]for d in result)
    return result


def native_fk(v8,primary,out):
    """Forward kinematics in the local mount frame of each archived Panda arm."""
    start=perf_counter()
    sys.path.insert(0,str(v8.resolve()))
    from sim.embodiments import compose_scene
    scenes={}
    for mobile in [True,False]:
        h=.75 if mobile else 0
        s=compose_scene('mobile_panda' if mobile else 'panda',dict(base_mounts=[[0,0,h]],table_z=0.,table=False))
        scenes[mobile]=(s,s.data(),s.indices(s.arms[0]),s.indices(s.fingers[0]))
    metrics=[]
    for case,rows in primary.items():
        if case=='nav': continue
        mobile=case=='pick'
        scene,d,arm,fingers=scenes[mobile]
        model=scene.model
        sides=['left','right']if 'left' in rows[0] else ['single']
        for side in sides:
            poses=rows if side=='single' else [r[side]for r in rows]
            q=column(poses,'joint_positions_rad')
            assert q.shape==(len(rows),7)
            target='world' if mobile else 'base'
            desired=column(poses,'pos_xyz_'+target)
            target_rot=R.from_quat(column(poses,'quat_xyzw_'+target))
            actual=[];orient=[]
            for row,x,joints in zip(rows,poses,q):
                if mobile:
                    d.qpos[:3]=row['base_xyyaw']
                    d.qpos[3:7]=row['wheel_positions_rad']
                d.qpos[arm]=joints
                d.qpos[fingers]=x.get('finger_qpos_m',[x['gripper_width_m']/2]*2)
                mj.mj_fwdPosition(model,d)
                tcp=d.site(scene.sites[0])
                actual.append(tcp.xpos.copy())
                orient.append(tcp.xmat.copy().reshape(3,3))
            pos=distance(np.asarray(actual)-desired)
            angle=(R.from_matrix(np.asarray(orient)).inv()*target_rot).magnitude()
            joint_ranges=model.jnt_range[arm]
            good=((q>=joint_ranges[:,0])&(q<=joint_ranges[:,1])).all(1)
            passed=(pos<=.001)&(angle<=.01)&good
            metrics.append(dict(case=case,arm=side,frames=len(poses),arm_joint_limits=int(sum(good)),
                fk_within_tolerance=int(sum(passed)),max_error_mm=float(max(pos)*1000),max_error_rad=float(max(angle))))
    write_rows(out/'legacy_mobile_native.csv',metrics)
    return dict(cases=len({r['case']for r in metrics}),arms=len(metrics),arm_samples=sum(r['frames'] for r in metrics),
        passed=sum(r['fk_within_tolerance']for r in metrics),max_mm=max(r['max_error_mm']for r in metrics),
        max_rad=max(r['max_error_rad']for r in metrics),wall_s=perf_counter()-start,
        comparison='Panda FK per arm and joint limits. Mobile pickup uses the full Ridgeback + Panda model in world coordinates. Dual-arm rows use each local Panda mount independently.')


def decode(english,manifest,out):
    import cv2
    start=perf_counter()
    table={r['file']:r for r in read_table((english/'verification.csv').read_bytes())}
    results=[]
    for name,v in manifest.items():
        path=english/'site'/name
        assert digest(path.read_bytes())==table[name]['sha256']
        cap=cv2.VideoCapture(str(path))
        fps=cap.get(cv2.CAP_PROP_FPS)
        count=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            count+=1
        cap.release()
        assert abs(fps-v['fps'])<.0001 and count==v['frames']==int(table[name]['decoded'])
        results.append(dict(view=name,track=v['trajectory'],case=v['case'],frames=count,fps=fps,sha256=table[name]['sha256']))
    write_rows(out/'legacy_mobile_views.csv',results)
    return dict(views=len(results),decoded=sum(x['frames']for x in results),wall_s=perf_counter()-start)


def run(root,v8,out):
    t0=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    english=root/'english'
    checks={name:h for h,name in (line.split(maxsplit=1)for line in (english/'SHA256SUMS').read_text().strip().splitlines())}
    files=['Motion.zip','Ego2Robot-LaTeX.zip']
    hashes={name:digest((english/name).read_bytes())for name in files}
    assert all(checks[name]==h for name,h in hashes.items())
    with ZipFile(english/files[0])as z,ZipFile(english/files[1])as paper:
        manifest=json.loads(z.read('manifest.json'))
        trajectories={}
        cases={}
        for name,row in manifest.items():
            key=row['trajectory']
            if key not in trajectories:
                data=z.read(key)
                trajectories[key]=(json.loads(data),digest(data))
            x,h=trajectories[key]
            assert h==row['sha256'] and len(x)==row['frames']
            assert all(r['frame_idx']==i and abs(r['timestamp_s']-i/row['fps'])<1e-8 for i,r in enumerate(x))
            if name==row['case']+'-ego.mp4':
                cases[row['case']]=x
        samples=sum(len(x) for x in cases.values())
        assert (len(manifest),len(trajectories),len(cases),samples)==(39,25,15,9185)
        assert len([r for r in cases['close']if r.get('source_frame_idx') is None])==257
        ledger=[r for r in read_table(paper.read('costs.csv')) if r['category']=='Camera']
        assert {r['case'] for r in ledger}==set(cases)
        report=dict(cases=len(cases),views=len(manifest),tracks=len(trajectories),
            recordings=len({'drawer' if k=='close' else k for k in cases}),samples=samples,
            landmarks=landmarks(paper),inputs=hashes,tokens=0,usd=0,mujoco=mj.__version__,
            archive_camera_calls=len(ledger),archive_camera_tokens=sum(int(r['total_tokens'])for r in ledger),
            archive_camera_usd=sum(float(r['estimated_usd'])for r in ledger))
        write_rows(out/'legacy_mobile_landmarks.csv',report['landmarks'])
        write_rows(out/'legacy_mobile_cases.csv',[dict(case=k,samples=len(v),views=sum(1 for r in manifest.values()if r['case']==k),
            trajectories=len({r['trajectory'] for r in manifest.values() if r['case']==k}),fps=manifest[k+'-ego.mp4']['fps'],
            registration_tokens=next(r['total_tokens']for r in ledger if r['case']==k)) for k,v in cases.items()])
        report['audit_wall_s']=perf_counter()-t0
        report['navigation']=navigation(root,cases['nav'],paper,manifest['nav-ego.mp4']['fps'],out)
        print('Navigation',report['navigation'],flush=True)
        report['native']=native_fk(v8,cases,out)
        print('Native',report['native'],flush=True)
        report['pickup']=pickup(root,cases['pick'],paper,manifest['pick-ego.mp4']['fps'],out)
        print('Pickup',report['pickup'],flush=True)
        report['movies']=decode(english,manifest,out)
    report['wall_s']=perf_counter()-t0
    (out/'legacy_mobile.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Complete',report['movies'],report['wall_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',type=Path,required=True)
    parser.add_argument('--v8',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args=parser.parse_args()
    run(args.outputs,args.v8,args.results)
