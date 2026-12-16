"""Independent V8 stock Panda forward-kinematics checks and trial-level verification."""
import argparse
from hashlib import sha256
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from run_fixtures import ROOT,OUT,DATA,export,write
from cap_task import MOUNTS
from run_packing import trial
sys.path.insert(0,str(ROOT.parent))
from sim.embodiments import compose_scene

def table(name,n):
    with (OUT/('legacy_controls_'+name+'.csv')).open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==n
    return rows

def read(p):
    return json.loads(p.read_text())

def arm_check(task,mode):
    if task=='packing':
        rows=read(ROOT/'packing/motion.json')
        q=np.array([r['joint_positions_rad'] for r in rows])[:,None,:]
        xyz=np.array([r['pos_xyz_base'] for r in rows])[:,None,:]
        quat=np.array([r['quat_xyzw_base'] for r in rows])[:,None,:]
        fingers=np.repeat(np.array([r['gripper_setpoint_m'] for r in rows])[:,None,None]/2,2,axis=2)
    else:
        with np.load(DATA/(task+'_'+mode+'.npz')) as arr:
            q,xyz,quat,fingers=[arr[k] for k in ('q','xyz','quat','finger')]
    n,arms,_=q.shape
    rate=30 if task=='cap' else 15
    mounts=list(MOUNTS.values()) if arms==2 else [dict(translation_xyz=[0.,0.,0.],yaw_deg=0.)]
    cfg=[]
    for mount in mounts:
        R=Rotation.from_euler('z',mount['yaw_deg'],degrees=True)
        cfg.append(dict(pos=mount['translation_xyz'],quat=np.roll(R.as_quat(),1).tolist()))
    s=compose_scene('dual_panda' if arms==2 else 'panda',dict(base_mounts=cfg,precision_tool='jaw',
                    table=True,table_pos=(.47,0,-.036),table_size=(.76,.82,.036)))
    assert s.model.nq==9*arms
    ai=s.indices(sum(s.arms,[]))
    fi=s.indices(sum(s.fingers,[]))
    angles=np.repeat(s.home[None],n,axis=0)
    angles[:,ai]=q.reshape(n,-1)
    angles[:,fi]=fingers.reshape(n,-1)
    assert np.isfinite(angles).all()
    pos=np.empty_like(xyz)
    rot=np.empty((n,arms,3,3))
    overlaps=0
    for i,u in enumerate(angles):
        d=s.data(u)
        for j,site in enumerate(s.sites):
            pos[i,j]=d.site(site).xpos
            rot[i,j]=d.site(site).xmat.reshape(3,3)
        overlap=False
        for contact in d.contact:
            if contact.dist>=-.001:continue
            b=[s.model.body(s.model.geom_bodyid[k]).name for k in contact.geom]
            overlap |= all(k.startswith('arm') or k=='world' for k in b) and any(k.startswith('arm') for k in b)
        overlaps+=int(overlap)
    local=np.empty_like(pos)
    axes=np.empty_like(rot)
    for j,mount in enumerate(mounts):
        R=Rotation.from_euler('z',mount['yaw_deg'],degrees=True).as_matrix()
        local[:,j]=np.einsum('ni,ij->nj',pos[:,j]-mount['translation_xyz'],R,optimize=False)
        axes[:,j]=R.T@rot[:,j]
    err=1000*np.linalg.norm(local-xyz,axis=-1)
    target=Rotation.from_quat(quat.reshape(-1,4)).as_matrix()
    angular=Rotation.from_matrix(axes.reshape(-1,3,3).transpose(0,2,1)@target).magnitude().reshape(n,-1)
    speed=rate*np.linalg.norm(np.diff(pos,axis=0),axis=-1).max()
    omega=rate*Rotation.from_matrix((rot[1:]@rot[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().max()
    joint=rate*abs(np.diff(q,axis=0)).max()
    rad=np.linalg.norm(local,axis=-1)
    within=((err<=1)&(angular<=.01)).all(1)
    limited=s.model.jnt_limited.astype(bool)
    low,high=s.model.jnt_range[limited].T
    u=angles[:,s.model.jnt_qposadr[limited]]
    limits=int(((u<low-1.e-8)|(u>high+1.e-8)).sum())
    passed=bool(within.all() and speed<=.60 and omega<=1.5 and joint<=2.175 and rad.min()>=.25 and
                rad.max()<=.8 and local[:,:,2].min()>=.01 and not limits and not overlaps)
    return dict(task=task,mode=mode,arms=arms,frames=n,sample_rate_hz=rate,
        tracked_frames=int(within.sum()),max_error_mm=err.max(),max_error_rad=angular.max(),
        max_speed_m_s=speed,max_angular_rad_s=omega,max_joint_rad_s=joint,
        min_radius_m=rad.min(),max_radius_m=rad.max(),min_z_m=local[:,:,2].min(),
        limit_violations=limits,overlap_frames=overlaps,motion_pass=passed,
        fingers='nominal setpoint' if task=='packing' else 'physical replay')

def audit_packing():
    rows=table('packing',31)
    transfers=table('transfers',1240)
    for i,row in enumerate(rows):
        seed=i-1
        for k,v in trial(seed).items():
            assert float(row[k])==v
        group=transfers[40*i:40*i+40]
        assert all(int(r['seed'])==seed and int(r['operation'])==j+1 for j,r in enumerate(group))
        assert all((r['passed']=='True')==(r['failure_tags']=='') for r in group)
        assert (row['all_40_passed']=='True')==all(r['passed']=='True' for r in group)
        if seed==-1:assert row['all_40_passed']=='True'
    return dict(packing_trials=31,packing_nominal_pass=True,packing_perturbed_pass=sum(r['all_40_passed']=='True' for r in rows[1:]),
                packing_perturbed_total=30,packing_transfer_pass=sum(r['passed']=='True' for r in transfers[40:]),
                packing_transfer_total=1200)

def aggregate(audit):
    generation=read(OUT/'legacy_controls_generation.json')
    for key in ('inputs','products'):
        for name,value in generation[key].items():
            assert sha256((ROOT/name).read_bytes()).hexdigest()==value,name
    assert sha256((ROOT.parent/'assets/robots/panda/panda.xml').read_bytes()).hexdigest()==generation['panda_xml']
    assert generation['frames']==2782 and generation['moves']==40
    fixtures=read(OUT/'legacy_controls_fixtures.json')
    packing=read(OUT/'legacy_controls_packing.json')
    cap={r['mode']:r for r in table('cap',4)}
    terminal={r['mode']:r for r in table('terminal',3)}
    assert packing['all_steps_pass']==audit['packing_perturbed_pass']
    assert packing['transfers_pass']==audit['packing_transfer_pass']
    assert packing['perturbations']==audit['packing_perturbed_total']==30
    intervals=[]
    for item in (fixtures,packing):
        start=datetime.fromisoformat(item['start_utc']).timestamp()
        intervals.append((start,start+item['wall_s']))
    intervals.sort()
    overlap=max(0.,min(t[1] for t in intervals)-intervals[1][0])
    sim_time=fixtures['wall_s']+packing['wall_s']-overlap
    tags={}
    for row in table('transfers',1240)[40:]:
        for tag in row['failure_tags'].split('|'):
            if tag:tags[tag]=tags.get(tag,0)+1
    result=dict(closed_deg=float(cap['without_release']['final_angle_deg']),
                open_deg=float(cap['constrained']['final_angle_deg']),
                aligned_mm=float(terminal['corrected']['min_insertion_depth_mm']),
                packing_passed=packing['all_steps_pass'],packing_n=packing['perturbations'],
                wall_s=sim_time,
                scope='Union of fixture and packing simulation intervals. Independent verification recorded separately.',
                generation_wall_s=generation['wall_s'],generated_products=len(generation['products']),
                fixtures_wall_s=fixtures['wall_s'],packing_wall_s=packing['wall_s'],audit_wall_s=audit['wall_s'],
                concurrent_s=overlap,api_usd=0,tokens=0,physics_hz=960,
                start_utc=min(fixtures['start_utc'],packing['start_utc']),
                end_utc=max(fixtures['end_utc'],packing['end_utc']),
                detachment_s=float(cap['constrained']['detachment_s']),
                final_right_mm=float(cap['constrained']['final_right_mm']),
                final_clearance_mm=float(cap['constrained']['vertical_clearance_mm']),
                aligned_offset_mm=float(terminal['corrected']['end_peg_offset_mm']),
                aligned_rim_N=float(terminal['corrected']['peak_pin_rim_N']),
                direct_rim_N=float(terminal['direct']['peak_pin_rim_N']),
                direct_depth_mm=float(terminal['direct']['min_insertion_depth_mm']),
                terminal_jerk_m_s3={mode:float(r['max_transfer_jerk_m_s3']) for mode,r in terminal.items()},
                packing_nominal_pass=packing['nominal_pass'],packing_transfers_passed=packing['transfers_pass'],
                packing_transfer_n=packing['all_transfers'],packing_failure_tags=tags,
                matched_panda_meshes=fixtures['matched_robot_assets'],
                v8_arm_frames=audit['v8_total_frames'],v8_tracking_passed=audit['v8_tracked_frames'],
                v8_fwd_max_error_mm=audit['v8_max_error_mm'])
    write(OUT/'legacy_controls.json',result)
    print(result)

def main():
    if not __debug__:raise RuntimeError('Run verification without optimization.')
    p=argparse.ArgumentParser()
    p.add_argument('--pending-packing',action='store_true',help='Inspect fixtures before the last randomized transfer.')
    args=p.parse_args()
    t0=time.perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    cap=table('cap',4)
    terminal=table('terminal',3)
    assert cap[0]['arm_q_sha256']==cap[1]['arm_q_sha256']
    assert len(set(r['common_profile_sha256'] for r in terminal))==1
    for task,rows in [('terminal',terminal),('cap',cap)]:
        traces=table(task+'_traces',sum(int(r['frames']) for r in rows))
        for r in rows:
            seq=[x for x in traces if x['mode']==r['mode']]
            assert len(seq)==int(r['frames'])
            if task=='terminal':
                with np.load(DATA/('force_'+r['mode']+'.npz')) as loads:
                    assert np.isclose(loads['rim_N'].max(),float(r['peak_pin_rim_N']))
                assert np.isclose(float(seq[-1]['min_pin_depth_mm']),float(r['min_insertion_depth_mm']))
            else:
                assert np.isclose(float(seq[-1]['cap_angle_deg']),float(r['final_angle_deg']))
    scans=[arm_check(k,r['mode']) for k,rows in [('terminal',terminal),('cap',cap)] for r in rows]
    scans.append(arm_check('packing','commanded'))
    export('v8_tracking',scans)
    result=dict(v8_trajectories=len(scans),v8_motion_pass=sum(int(x['motion_pass']) for x in scans),
                v8_total_frames=sum(x['frames'] for x in scans),v8_tracked_frames=sum(x['tracked_frames'] for x in scans),
                v8_max_error_mm=max(x['max_error_mm'] for x in scans),
                physics_hz=960,paired_cap_q=True,matched_insert_reset_jaw_z=True)
    if not args.pending_packing:result.update(audit_packing())
    result.update(start_utc=start,end_utc=datetime.now(timezone.utc).isoformat(),
                  wall_s=time.perf_counter()-t0,tokens=0,api_usd=0)
    if not args.pending_packing:
        write(OUT/'legacy_controls_audit.json',result)
        aggregate(result)
    print(result)

if __name__=='__main__':main()
