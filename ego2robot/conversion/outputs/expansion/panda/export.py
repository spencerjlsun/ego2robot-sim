"""Write machine-readable trajectories, timing pairs, MJCF state and contact events."""
from replay import *
import json,csv,itertools

def write(p,data):
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=convert)+'\n',encoding='utf-8')

def align(k,rows,states,ann):
    transitions=[]; prev=None
    for i,(r,s) in enumerate(zip(rows,states)):
        a=r['contact_object']
        if a!=prev:
            if prev: transitions.append((i,prev+'_off'))
            if a: transitions.append((i,a+'_on'))
        prev=a
    ids=[['hand_fruit_on','hand_fruit_off'],
         ['hand_front_lip_on','hand_front_lip_off','hand_cube_on','hand_cube_off'],
         ['hand_tool_on','hand_tool_off']][k-1]
    assert len(ids)==len(transitions),transitions
    events={e['event']:e['frame_idx'] for e in ann['events']}
    pairs={i:events[name] for (i,_),name in zip(transitions,ids)}
    if k==3:
        active=[i for i,r in enumerate(rows) if r['tool_board_contact']]
        pairs[active[0]]=events['tool_board_on_inferred']
        pairs[active[-1]+1]=events['tool_board_off_inferred']
    pairs[0]=0; pairs[len(rows)-1]=ann['frames']-1
    # Additional monotone action anchors prevent a long gaze from changing the timing of a loaded move.
    for i in range(1,len(rows)-1):
        if rows[i]['phase']==rows[i+1]['phase'] or i in pairs: continue
        j=round(rows[i]['source_time_s']*HZ)
        a=max(t for t in pairs if t<i); b=min(t for t in pairs if t>i)
        if pairs[a]<j<pairs[b]: pairs[i]=j
    order=sorted(pairs); idx=[pairs[i] for i in order]
    assert np.all(np.diff(idx)>0)
    for r,s in zip(rows,np.interp(np.arange(len(rows)),order,idx)):
        r['source_time_s']=float(s/HZ)
        r['source_frame_idx']=int(np.rint(s))
    return [{'robot_frame':i,'source_frame':pairs[i]} for i in order]

def export_csv(folder,rows):
    # Array columns retain the exact requested names. Flat numeric columns support direct ingestion.
    def row(r):
        out={key:json.dumps(val,ensure_ascii=False,separators=(',',':')) if not isinstance(val,str) else val for key,val in r.items()}
        for key,labels in [('pos_xyz_base','x_base_m y_base_m z_base_m'),('quat_xyzw_base','qx qy qz qw'),
                           ('pos_xyz_cam','x_cam_m y_cam_m z_cam_m'),('joint_positions_rad','q1 q2 q3 q4 q5 q6 q7'),
                           ('joint_velocities_rad_s','dq1 dq2 dq3 dq4 dq5 dq6 dq7')]:
            out.update(zip(labels.split(),r[key]))
        return out
    with open(folder/'eef_trajectory.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(row(rows[0]))); w.writeheader()
        w.writerows(row(r) for r in rows)

def export(k):
    folder=ROOT/NAMES[k-1]; ann=json.loads((ROOT/'annotations.json').read_text())['clips'][k-1]
    m=build(k);rows=plan(k);q,stats=ik(m,rows)
    states,cam,phys=run_physics(k,m,rows,q)
    pairs=align(k,rows,states,ann)
    write(folder/'object_states.json',states)
    write(folder/'eef_trajectory.json',rows); export_csv(folder,rows)
    write(folder/'physics.json',phys);write(folder/'camera.json',cam)
    write(folder/'alignment.json',pairs)
    print(folder.name,len(rows),[(i,a) for a,group in itertools.groupby(enumerate(rows),key=lambda t:t[1]['contact_object']) for i,r in [next(group)]],flush=True)
    return rows,states,cam

if __name__=='__main__':
    import sys
    for k in map(int,sys.argv[1:] or [1,2,3]): export(k)
