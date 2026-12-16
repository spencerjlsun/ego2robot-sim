from pathlib import Path
import sys, csv
from env8 import OUT,read,write,cv,np
from plans import dual
from plans.dual import IDS
from agent.fit import SceneFit,compose_scene,angles
from agent.draw import Renderer

def measure(n,g,t,f,mod):
    P,R=f.object()
    G=f.goals
    W=np.array([f.world(i,p)for i,p in enumerate(P)])
    k=lambda frame:int(np.argmin(np.abs(t-frame)))
    gap=np.linalg.norm(G[:,0]-G[:,1],axis=1)
    if n==0:
        basket=f.object(g['fixtures'][0])[0][0]
        err=np.linalg.norm(P[-1,:2]-basket[:2])
        lowered=P[k(74),2]-.035
        travels=np.linalg.norm(P[k(74)]-P[-1])
        release=f.closures[[k(74),-1],:].max()
        return dict(end_basket_offset_mm=1000*err,mat_clearance_mm=lowered*1000,transfer_m=travels,release_level=release),err<.008 and -.002<lowered<.005 and travels>.10 and release<.1
    if n==1:
        left=f.object(g['fixtures'][0])[0]
        offset=np.linalg.norm(P[-1,:2]-left[-1,:2])
        lift=np.max(P[:,2]-left[:,2])
        dz=P[-1,2]-left[-1,2]
        return dict(nest_axis_error_mm=offset*1000,entry_clearance_mm=1000*(lift-.086),final_rim_gap_mm=1000*dz),offset<.002 and .004<dz<.010 and lift>.086 and f.closures[-1,1]<.1
    if n==2:
        return dict(initial_span_m=gap[0],open_span_m=gap[k(87)],gather_span_m=gap[k(122)],final_span_m=gap[-1]),gap[k(87)]>gap[0]*2 and gap[k(122)]<.13 and gap[-1]>.15
    if n==3:
        mates=[k(i)for i in [442,479,504]]
        arrival=float(P[-1,0]-P[k(518),0])
        travel=float(P[mates[0],1]-P[mates[2],1])
        return dict(press_heights_m=P[mates,2].tolist(),belt_axis_travel_m=travel,draw_toward_base_m=-arrival),max(P[mates,2])<.10 and arrival<-.05 and travel<-.045
    if n==4:
        return dict(hem_span_min_m=gap.min(),hem_span_max_m=gap.max(),corner_lift_m=P[-1,2]-P[0,2],lateral_move_m=f.base[-1,1]),np.ptp(gap)>.09 and P[-1,2]-P[0,2]>.055 and f.base[-1,1]>.09
    if n==5:
        angle=np.ptp(f.base[:,2])*180/np.pi
        return dict(base_yaw_span_deg=angle,base_forward_m=f.base[-1,0],grip_span_variation_mm=np.ptp(gap)*1000),angle>16 and f.base[-1,0]>.15 and np.ptp(gap)<.003
    if n==6:
        A,B=f.object(g['fixtures'][0])
        dist=np.linalg.norm(W[-1,:2]-A[-1,:2])
        dz=W[-1,2]-A[-1,2]
        tilt=np.rad2deg(np.arccos(np.clip(R[:,2,2],-1,1)))
        return dict(start_tip_deg=tilt[0],end_tip_deg=tilt[-1],stack_axis_error_mm=1000*dist,seat_spacing_m=dz),tilt[0]>80 and tilt[-1]<3 and dist<.012 and .07<dz<.11
    local=(G-P[:,None,:])@R
    err=np.max(np.linalg.norm(local-np.asarray(g['grip_offsets']),axis=2))
    yaw=np.ptp(f.angle)
    return dict(max_grasp_drift_mm=1000*err,yaw_span_deg=yaw,base_travel_m=np.linalg.norm(f.shift[-1]-f.shift[0])),err<.0001 and yaw>15 and np.linalg.norm(f.shift[-1]-f.shift[0])>.26


def delivered(n):
    eid=IDS[n]
    b=OUT/'episodes'/eid
    g=read(b/'scene_plan.json')
    log=read(b/'motion_correction_log.json')
    info=log['mount_candidates'][log['choice']]
    motion=np.load(b/'replay.npz')
    photo=cv.imread(str(b/'plate.png'))
    m=dict(width=photo.shape[1],height=photo.shape[0],fps=read(b/'task_analysis.json')['source_fps'])
    f=SceneFit(g,m,motion['source_frame'],info['reach'],info['lateral'],info['scale'])
    f.axes=angles(f,info['incline'],info.get("yaw_flip",0))
    s=compose_scene(g['robot'],f.config())
    assert [s.model.joint(i).name for i in range(s.model.njnt)]==read(b/'task_analysis.json')['qpos_names']
    assert np.allclose(motion['tcp_target'],f.goals) and np.allclose(motion['base'],f.base)
    assert np.allclose(motion['tcp_rotation'],f.axes)
    pos,rot=f.object()
    assert np.allclose(pos,motion['object_xyz']) and np.allclose(rot,motion['object_rotation'])
    # Check measurements against exported object states and FK. The fixtures
    # continue to use scene_plan, as their per-frame poses are not in the NPZ.
    authored=f.object
    f.object=lambda entry=None:authored(entry)if entry is not None else(motion['object_xyz'],motion['object_rotation'])
    return b,g,s,f,motion,photo

def frames(path,resize=None):
    cap=cv.VideoCapture(str(path))
    assert cap.isOpened()
    while True:
        ok,a=cap.read()
        if not ok:break
        yield cv.resize(a,resize,interpolation=cv.INTER_AREA)if resize else a
    cap.release()

def stats(n):
    b,g,s,f,motion,photo=delivered(n)
    q=motion['qpos']
    snapshots=np.linspace(0,len(q)-1,7,dtype=int)
    if n==0:snapshots=[0,13,27,46,65,75,101]
    human=list(frames(b/'human.mp4',(320,180)))
    assert len(human)==len(q)
    width,height=photo.shape[1],photo.shape[0]
    refmask=cv.imread(str(b/'repair_mask.png'),0)
    render=Renderer(s,f,dual,width,height)
    replay_xyz=[];diameter=[];illegal=[];similar=[];
    fmt=read(b/'task_analysis.json')
    ex=read(b/'eef_trajectory.json')
    assert len(ex)==len(q)*2
    for i,img in enumerate(frames(b/'robot_reconstructed.mp4')):
        d=s.data(q[i])
        p=np.array([d.site(site).xpos for site in s.sites])
        pos=(p-f.shift[i])@f.brot[i]
        replay_xyz.append(pos)
        diameter.append([d.qpos[s.indices(fing)].sum()for fing in s.fingers])
        for arm in range(2):
            row=ex[2*i+arm]
            assert np.allclose(pos[arm],row['pos_xyz_base'])
            assert np.allclose(row['joint_angles_rad'],q[i,s.indices(s.arms[arm])])
        for contact in d.contact:
            names=[s.model.body(s.model.geom_bodyid[x]).name for x in contact.geom]
            if contact.dist<-.001 and any(x.startswith('arm')for x in names):
                illegal.append([i,*names,float(contact.dist)])
        if i in snapshots:
            src=int(round(f.X[i]))
            bg,_=dual.reproject_plate(IDS[n],g,photo,refmask,src)
            actual,_=render.paint(d,i,bg)
            similar.append(float(np.mean(cv.absdiff(img,actual))))
    assert i==len(q)-1
    assert np.allclose(replay_xyz,motion['fk_xyz'])
    assert np.allclose(diameter,motion['nominal_width'])
    logged,desired=measure(n,g,f.X,f,dual)
    f.goals=np.array(replay_xyz)
    measured,success=measure(n,g,f.X,f,dual)
    vis=list(csv.DictReader((b/'visibility.csv').open()))
    assert len(vis)==len(q)
    assert all(int(r['source_frame'])==round(f.X[i])for i,r in enumerate(vis))
    visibility={k:[float(v)for v in np.percentile([float(r[k])for r in vis],[0,50,100])]for k in ('active_fraction','robot_fraction','fixture_fraction','unmasked_plate_fraction')}
    # Source counts in all four actual encoded deliverables.
    counts={p.stem:sum(1 for _ in frames(p))for p in [b/'comparison_orig_vs_robot.mp4',b/'wide.mp4']}
    counts.update(human=len(human),robot_reconstructed=len(replay_xyz))
    tol=np.linalg.norm(np.array(replay_xyz)-motion['tcp_target'],axis=2)
    assert all(num==len(q)for num in counts.values())
    row=dict(id=IDS[n],model=fmt['robot'],native_only=fmt['native_only'],frames=counts,retimed_source_range=[float(f.X[0]),float(f.X[-1])],target_geometry=logged,passed_target_rule=bool(desired),replayed_fk=measured,passed_same_rule_at_fk=bool(success),peak_fk_error_mm=1000*tol.max(),arm_contacts_gt_1mm=illegal,pixel_fractions_min_median_max=visibility,sampled_rgb_mae_8bit=similar)
    return row

if __name__=='__main__':
    write(OUT/'dual_checks.json',dict(method='Compare authored targets and forward kinematics over all retimed samples. Decode each camera and independently render seven instants.',cases=[stats(i)for i in range(8)]))
