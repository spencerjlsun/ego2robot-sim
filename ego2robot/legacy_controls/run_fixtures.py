"""960 Hz contact controls with the V8 Panda mesh bundle and legacy task fixtures."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,csv,time
import numpy as np
import mujoco as mj
import cap_task
import terminal_task
from dual_control import write

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'results'
DATA=OUT/'legacy_controls_runs'

def export(name,rows):
    with (OUT/('legacy_controls_'+name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def trajectories(kind,mode,rows):
    records=[[r[s] for s in ('left','right')] if kind=='cap' else [r] for r in rows]
    def arrays(k):return np.array([[arm[k] for arm in frame] for frame in records])
    q=arrays('joint_positions_rad')
    np.savez_compressed(DATA/(kind+'_'+mode+'.npz'),q=q,xyz=arrays('pos_xyz_base'),
       quat=arrays('quat_xyzw_base'),finger=arrays('finger_qpos_m'),jaw=arrays('gripper_setpoint_m'))
    return q

def run():
    t0=time.perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    DATA.mkdir(exist_ok=True,parents=True)
    meshes=json.loads((ROOT/'panda_mesh_sha256.json').read_text())
    for name,h in meshes.items():
        assert hashlib.sha256((ROOT.parent/'assets/robots/panda/assets'/name).read_bytes()).hexdigest()==h
    timing={}
    for kind in ('terminal','cap'):
        t=time.perf_counter()
        model=mj.MjModel.from_xml_path(str(ROOT/kind/'scene.xml'))
        assert abs(model.opt.timestep-1/960)<1e-12
        summaries=[]
        traces=[]
        reference=None
        if kind=='cap':
            for mode in ('without_release','constrained','direct','smooth'):
                rows,states,report=cap_task.run(model,mode)
                summary=cap_task.summary(report)
                q=trajectories(kind,mode,rows)
                if mode=='without_release':reference=q
                if mode=='constrained':assert np.array_equal(q,reference) and len(rows)==366
                summary['vertical_clearance_mm']=report['outcome']['final_vertical_clearance_m']*1000
                summary['arm_q_sha256']=hashlib.sha256(q.tobytes()).hexdigest()
                write(DATA/(kind+'_'+mode+'.json'),report)
                traces.extend(dict(mode=mode,frame_idx=j,timestamp_s=r['timestamp_s'],phase=r['phase'],
                    cap_angle_deg=r['cap_relative_degrees'],engaged=r['thread_engaged'],
                    width_cmd_m=r['right']['gripper_setpoint_m']) for j,r in enumerate(rows))
                summaries.append(summary)
                print(kind,mode,summary['passed'],summary['final_angle_deg'],flush=True)
        else:
            for mode in terminal_task.MODES:
                rows,states,forces,summary,checks,metrics=terminal_task.run(model,mode)
                assert len(rows)==180
                trajectories(kind,mode,rows)
                common=np.r_[states[0]['qpos'],[r['gripper_setpoint_m'] for r in rows],[r['pos_xyz_base'][2] for r in rows]]
                if reference is None:reference=common
                assert np.array_equal(common,reference)
                summary['common_profile_sha256']=hashlib.sha256(common.tobytes()).hexdigest()
                write(DATA/(kind+'_'+mode+'.json'),dict(checks=checks,metrics=metrics,predicates=terminal_task.predicates(metrics)))
                np.savez_compressed(DATA/('force_'+mode+'.npz'),time_s=np.arange(len(forces))/960,
                                  pad_N=forces[:,:2],rim_N=forces[:,2],seat_N=forces[:,3])
                traces.extend(dict(mode=mode,frame_idx=j,timestamp_s=r['timestamp_s'],phase=r['phase'],
                                  min_pin_depth_mm=1000*min(r['pin_depth_m']),
                                  max_pin_offset_mm=1000*max(r['peg_offset_m']),jaw_cmd_m=r['gripper_setpoint_m'])
                                  for j,r in enumerate(rows))
                summaries.append(summary)
                print(kind,mode,summary['passed'],summary['min_insertion_depth_mm'],flush=True)
        export(kind,summaries)
        export(kind+'_traces',traces)
        timing[kind+'_s']=time.perf_counter()-t
    write(OUT/'legacy_controls_fixtures.json',dict(start_utc=start,end_utc=datetime.now(timezone.utc).isoformat(),
            wall_s=time.perf_counter()-t0,tokens=0,api_usd=0,physics_hz=960,mujoco=mj.__version__,
            matched_robot_assets=len(meshes),cap_trials=4,terminal_trials=3,**timing))
if __name__=='__main__':
    run()
