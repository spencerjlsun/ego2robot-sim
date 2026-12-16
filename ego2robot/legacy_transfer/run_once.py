# Jianli Sun | Institute of Automation, Chinese Academy of Science
"""Offline timing transfer of a fixed two-arm template with independent FK readback."""
from pathlib import Path
import argparse,sys,json,time,hashlib,subprocess,datetime,csv
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source';MODEL=ROOT.parent/'legacy_controls'
def read(p):return json.loads(p.read_text())
def save(p,a):p.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def to_csv(out,rows):
    import numpy as np
    SIDES=('left','right')
    def flat(row):
        result={}
        for key,val in row.items():
            if key not in SIDES:result[key]=val
            else:
                for key2,v in val.items():
                    name=key+'_'+key2
                    if np.ndim(v)==0:result[name]=v
                    else:
                        names=['x','y','z','w'] if key2.startswith(('pos_xyz','quat_xyzw')) else [str(i+1) for i in range(len(v))]
                        for a,b in zip(names,v):result[name+'_'+a]=b
        return result
    with (out/'eef_trajectory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat(rows[0])))
        writer.writeheader()
        writer.writerows(flat(x) for x in rows)

def locks():
    for name,sha in read(ROOT/'freeze.json')['sha256'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Frozen dependency changed: '+name)
def prepare(tag):
    locks()
    from frozen import assess
    info=read(SOURCE/'source.json')[tag]
    # Verify the reviewed identity against the corpus catalog. The simulation
    # consumes the annotations and source clock. Video bytes are optional.
    source_id={'ep0001':'smartdeer_01','ep0003':'smartdeer_03'}[tag]
    src=read(ROOT.parent/'corpus/sources.json')[source_id]
    assert src['sha256']==info['sha256'] and src['source_url']==info['download']
    if (SOURCE/info['file']).exists():
        assert digest(SOURCE/info['file'])==info['sha256']
    assert digest(SOURCE/info['annotation'])==info['analysis_sha256']
    return assess(read(SOURCE/info['annotation']),info['frames'],info['fps'])
def process(tag,out):
    tick=time.perf_counter()
    gate=prepare(tag)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'gate.json',gate)
    record=dict(episode=tag,gate=gate['decision'],reasons=gate['reasons'],eligible=gate['eligible'],
          detached_confidence=gate['detachment_phase_confidence'],gate_snapshot_s=time.perf_counter()-tick,
          attempted=False,simulation_passed=None,robot_frames=None,single_turn_frames=None,simulation_seconds=None)
    if gate['eligible']:
        sys.path.insert(0,str(MODEL))
        import cap_task as tw
        from frozen import adapt
        m=tw.mj.MjModel.from_xml_path(str(MODEL/'cap/scene.xml'))
        timeline=adapt(tw.plan(),gate)
        ds=[(int(j),name,int(f)) for j,name,f,_ in timeline.key]
        assert all(a[2]<=b[2] for a,b in zip(ds,ds[1:]))
        record['single_turn_frames']=next(b[0]-a[0] for a,b in zip(ds,ds[1:]) if b[1]=='turn_1')
        save(out/'clock_map.json',[dict(robot_frame=k,phase=label,source_frame=z) for k,label,z in ds])
        record['attempted']=True
        t=time.perf_counter()
        # Supply the frozen clock to the unmodified constrained pipeline, in this child only.
        original=tw.plan
        try:
            tw.plan=lambda:timeline
            rows,states,report=tw.run(m,'constrained')
        except Exception as ex:
            record.update(simulation_passed=False,simulator_exception=repr(ex))
        else:
            cur=tw.summary(report)
            record.update(simulation_passed=bool(report['passed']),robot_frames=len(rows),simulation_seconds=float(report['wall_seconds']),
                          detached=bool(report['outcome']['detached']),angle_deg=float(cur['final_angle_deg']),
                          right_clearance_mm=float(cur['final_right_mm']),height_clearance_mm=float(report['outcome']['final_vertical_clearance_m'])*1000,
                          faults=int(cur['arm_contact_faults']),IK_rate=float(cur['min_IK_rate']),failure_modes=cur['failure_modes'])
            tw.da.write(out/'validation_report.json',report);to_csv(out,rows)
            tw.da.write(out/'eef_trajectory.json',rows);tw.da.write(out/'object_states.json',states)
        finally:tw.plan=original
        record['run_and_export_s']=time.perf_counter()-t
    record['local_wall_s']=time.perf_counter()-tick
    save(out/'result.json',record)
def check_files(tag,out):
    gate=prepare(tag);result=read(out/'result.json')
    assert read(out/'gate.json')==gate
    check=dict(episode=tag,gate_reproduced=True,physical_replay_in_review=False)
    if not gate['eligible']:
        assert not result['attempted'] and result['simulation_passed'] is None and not (out/'eef_trajectory.json').exists()
        check.update(no_synthetic_result_for_reviewed_case=True)
    elif 'simulator_exception' in result:
        assert result['simulation_passed'] is False
        check.update(recorded_exception=result['simulator_exception'])
    else:
        import numpy as np
        import mujoco as mj
        m=mj.MjModel.from_xml_path(str(MODEL/'cap/scene.xml'));d=mj.MjData(m)
        rows=read(out/'eef_trajectory.json');states=read(out/'object_states.json')
        report=read(out/'validation_report.json')
        assert len(rows)==len(states)==report['frames']==result['robot_frames']
        assert result['simulation_passed']==report['passed']
        with (out/'eef_trajectory.csv').open() as fp:table=list(csv.DictReader(fp))
        assert len(table)==len(rows)
        poses=[];angles=[];source=[]
        for i,(row,state,flat) in enumerate(zip(rows,states,table,strict=True)):
            assert row['frame_idx']==i and int(flat['frame_idx'])==i and abs(row['timestamp_s']-i/30)<1e-9
            source.append(row['source_frame_idx']);d.qpos[:]=state['qpos'];mj.mj_forward(m,d)
            for j,side in enumerate(('left','right')):
                q=row[side]['joint_positions_rad']
                pose=row[side]['pos_xyz_world']
                assert np.allclose(q,d.qpos[j*9:j*9+7],rtol=0,atol=1e-10)
                assert np.allclose(q,[float(flat[side+'_joint_positions_rad_'+str(k)]) for k in range(1,8)],rtol=0,atol=1e-10)
                poses.append(np.linalg.norm(d.site(side+'_tcp').xpos-pose))
            a=d.body('obj_bottle').xmat.reshape(3,3).T@d.body('obj_cap').xmat.reshape(3,3)
            angles.append(np.arctan2(a[1,0],a[0,0]))
        assert max(poses)<1e-6 and min(source)>=0 and max(source)<gate['nframes'] and min(np.diff(source))>=0
        observed=np.degrees(np.unwrap(angles)[-1])
        assert abs(observed-report['outcome']['relative_rotation_deg'])<1e-4
        check.update(rows=len(rows),maximum_fk_error_m=float(max(poses)),rotation_from_free_body_states_deg=float(observed),timing_csv_and_joint_checks=True)
    save(out/'review.json',check)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT.parent/'results/frozen_cap')
    parser.add_argument('--child',choices=('ep0001','ep0003'));parser.add_argument('--review',choices=('ep0001','ep0003'))
    a=parser.parse_args();out=a.out.resolve()
    if a.child:return process(a.child,out/a.child)
    if a.review:return check_files(a.review,out/a.review)
    locks()
    start=time.perf_counter()
    # Refuse to overwrite a prior first-pass result or a prior replication.
    if out.exists():
        if out==ROOT/'first_pass':raise FileExistsError(out)
        parent=out
        for i in range(2,1000):
            out=parent.with_name(parent.name+'_'+str(i))
            if not out.exists():break
    out.mkdir(parents=True,exist_ok=False)
    episodes=[]
    for tag in ['ep0001','ep0003']:
        times={}
        for flag,label in [('--child','cold_local_process_wall_s'),('--review','independent_readback_wall_s')]:
            t=time.perf_counter()
            subprocess.run([sys.executable,'-B',__file__,'--out',str(out),flag,tag],check=True)
            times[label]=time.perf_counter()-t
        record=read(out/tag/'result.json');record.update(times);episodes.append(record)
        print(record,flush=True)
    accepted=sum(d['eligible'] for d in episodes);run=sum(d['attempted'] for d in episodes)
    passed=sum(d['simulation_passed'] is True for d in episodes)
    summary=dict(author='Jianli Sun',institution='Institute of Automation, Chinese Academy of Science',
                total=len(episodes),eligible=accepted,manual_review=len(episodes)-accepted,attempted=run,passed=passed,
                gate_rate=accepted/len(episodes),sim_pass_rate_given_run=passed/run if run else None,first_pass_rate=passed/len(episodes),
                completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),episodes=episodes,
                wall_s=time.perf_counter()-start,scope='Local fresh interpreters after visual extraction. Readback is separate and does not rerun physics. Excludes remote API time, downloading, review of source images and programming.')
    save(out/'summary.json',summary)
    keys=list(dict.fromkeys(k for row in episodes for k in row))
    with (out/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(episodes)
if __name__=='__main__':main()
