"""Audit target tracking separately from alignment with registered grasp points.

Run dual_checks.py, tray.py and tool_contacts.py first. All distances are mm.
"""
from contact_readback import CASES,OUT,read,write,np,delivered,is_tool,is_dual
from tool_contacts import reference
from tray import is_tray
from collections import Counter
from time import perf_counter
import csv,hashlib

def distribution(values):
    a=np.asarray(values,dtype=float)
    assert np.isfinite(a).all()
    if not len(a):return dict(n=0)
    q=np.percentile(a,[0,50,95,99,100])
    return dict(n=len(a),minimum=q[0],median=q[1],p95=q[2],p99=q[3],maximum=q[4],
                within_1mm=int((a<=1.).sum()),over_10mm=int((a>10.).sum()))

def subset(episode_rows,mask_key):
    keep=[(eid,r[mask_key]) for eid,r in episode_rows.items() if len(r[mask_key])]
    array=np.concatenate([a for _,a in keep]) if keep else []
    return dict(eligible_episodes=len(keep),episodes_without_samples=len(episode_rows)-len(keep),
                pooled_frames=distribution(array),
                episode_medians=distribution([np.median(v) for _,v in keep]),
                episode_maxima=distribution([np.max(v) for _,v in keep]),
                largest_error_episode=max(keep,key=lambda pair:np.max(pair[1]))[0] if keep else None)

def measurements(x):
    target,active=reference(x)
    level=x.objects['arm_contact_request'][:,0]
    held=level>.94
    assert not np.any(held & ~active)
    actual=(x.f.brot@x.motion['fk_xyz'][:,0,:,None])[:,:,0]+x.f.shift
    command=(x.f.brot@x.motion['tcp_target'][:,0,:,None])[:,:,0]+x.f.shift
    def dist(a,b):return 1000*np.linalg.norm(a-b,axis=1)
    annotation=dist(actual,target)
    tracking=dist(actual,command)
    delta=dist(command,target)
    assert np.isfinite([annotation,tracking,delta]).all()
    return dict(protocol=annotation[active],held=annotation[held],tool_unheld=annotation[active & ~held],
            fk_to_command=tracking[active],command_to_annotation=delta[active]), [
            dict(eid=x.id,frame_idx=i,source_frame=float(x.f.X[i]),time_s=float(x.motion['time_s'][i]),
                 closure=float(level[i]),in_protocol=int(active[i]),held=int(held[i]),
                 fk_to_annotation_mm=annotation[i],fk_to_command_mm=tracking[i],command_to_annotation_mm=delta[i])
            for i in range(len(level))]

def tool_report(records):
    groups={}
    rows=[]
    details=[]
    for item in records:
        x=delivered(item['eid'])
        assert x.input_sha256==item['input_sha256'],x.id
        values,frames=measurements(x)
        assert len(values['protocol'])==item['hold_frames']
        if len(values['protocol']):
            assert np.isclose(values['protocol'].max(),item['max_grip_center_error_mm'],atol=1.e-7)
        else:assert item['max_grip_center_error_mm'] is None
        assert x.id not in groups
        groups[x.id]=values
        rows.extend(frames)
        details.append(dict(eid=x.id,robot=x.g['robot'],mode=x.g['mode'],family=CASES[x.id]['family'],
            subject=x.g['subject'],frames=len(frames),input_sha256=x.input_sha256,
            **{name:distribution(data) for name,data in values.items()}))
    assert len(groups)==len(records)
    return dict(episodes=len(records),frames=len(rows),units='mm',clock_hz=20,
        selection='Single-arm mobile or internet episodes, plus other tool-mode episodes with opposing fingers.',
        modes=dict(Counter(r['mode'] for r in details)),
        metric='Euclidean distance from FK TCP to the registered object-relative grasp point in world coordinates. '
               'Secondary transfers use the recorded handoff weight between landmarks.',
        protocol_rule='All tool-mode frames and frames with closure request above 0.94 for other modes.',
        held_rule='Closure request strictly above 0.94 for every mode. This is the requested state.',
        quantiles='Linear empirical quantiles. Pooled frames weight each frame equally. '
            'Episode medians and maxima weight each nonempty episode equally.',
        **{name:subset(groups,name) for name in ('protocol','held','tool_unheld','fk_to_command','command_to_annotation')},
        maximum_pad_opening_error_mm=max((r['max_native_opening_error_mm'] for r in records
                                           if r['max_native_opening_error_mm'] is not None),default=None),
        cases=details),rows

def main():
    start=perf_counter()
    dual=read(OUT/'dual_checks.json')
    tools=read(OUT/'tool_contacts.json')
    trays=read(OUT/'tray_contacts.json')
    plans={k:read(OUT/'episodes'/k/'scene_plan.json') for k in CASES}
    assert [r['id'] for r in dual['cases']]==[k for k in CASES if is_dual(k)]
    assert [r['eid'] for r in tools]==[k for k in CASES if is_tool(k,plans[k])]
    assert [r['summary']['episode'] for r in trays['cases']]==[k for k in CASES if is_tray(k,plans[k])]
    hashes={}
    for r in dual['cases']:
        k=r['id']
        digest=hashlib.sha256()
        for name in ('scene_plan.json','replay.npz','objects.npz','validation.json'):
            digest.update((OUT/'episodes'/k/name).read_bytes())
        hashes[k]=digest.hexdigest()
        assert hashes[k]==r['input_sha256']
    held=[]
    for row in trays['cases']:
        r=row['summary']; k=r['episode']
        assert hashes[k]==r['input_sha256']
        samples=[a for a in row['samples'] if a['eligible']]
        assert len(samples)==r['fully_closed_frames']
        assert sum(np.max(np.abs(a['gaps_mm']))<1. for a in samples)==r['all_four_within_1mm']
        held.extend(samples)
    assert len(held)==trays['summary']['fully_closed_frames']
    assert sum(np.max(np.abs(a['gaps_mm']))<1. for a in held)==trays['summary']['all_four_within_1mm']
    summary,rows=tool_report(tools)
    with (OUT/'tool_contact_frames.csv').open('w',newline='') as fh:
        csvw=csv.DictWriter(fh,fieldnames=list(rows[0]));csvw.writeheader();csvw.writerows(rows)
    write(OUT/'dual_checks_summary.json',{k:v for k,v in dual.items() if k!='cases'})
    write(OUT/'tray_contacts_summary.json',trays['summary'])
    summary['audit_wall_s']=perf_counter()-start
    summary['api_usd']=0
    summary['tokens']=0
    write(OUT/'tool_contacts_summary.json',summary)
    print('passed',dual['episodes'],'dual',trays['summary']['episodes'],'tray',summary['episodes'],'tools')
    for name in ('protocol','held','tool_unheld','fk_to_command'):
        print(name,summary[name]['eligible_episodes'],summary[name]['pooled_frames'])
if __name__=='__main__':main()
