"""Dual-arm registration, stock FK, object-relative motion and independent RGB readback."""
import csv
from contact_readback import CASES,OUT,ROOT,read,write,cv,np,is_dual,delivered,hold_drift,quantiles
from plans import registered
from preview import clean
from agent.draw import Renderer

IDS=[k for k in CASES if is_dual(k)]

def measure(x,local):
    f=x.f
    world=local@f.brot.swapaxes(1,2)+f.shift[:,None]
    relative=(world-x.objects['world_xyz'][:,0,None])@x.primary_R
    mask=x.objects['arm_contact_request'].min(axis=1)>.94
    span=np.linalg.norm(local[:,0]-local[:,1],axis=1)
    reference=(x.motion['tcp_target']-x.motion['object_xyz'][:,None])@x.motion['object_rotation']
    drift=1000*np.linalg.norm(relative-reference,axis=2)
    radii=np.linalg.norm(local-np.asarray(x.meta['mounts'])[None],axis=2)
    z=local[:,:,2]-np.asarray(x.meta['mounts'])[None,:,2]
    dt=np.diff(x.motion['time_s'])
    speed=max((np.linalg.norm(np.diff(p,axis=0),axis=2)/dt[:,None]).max() for p in [local,world])
    data=dict(min_span_m=span.min(),max_span_m=span.max(),initial_span_m=span[0],final_span_m=span[-1],
          grip_span_variation_mm=1000*np.ptp(span),paired_hold_frames=int(mask.sum()),
          held_span_mm=quantiles(1000*span[mask]),hold_drift_mm=hold_drift(relative,mask),
          base_travel_m=np.linalg.norm(np.diff(f.base[:,:2],axis=0),axis=1).sum(),
          base_yaw_span_deg=np.rad2deg(np.ptp(np.unwrap(f.base[:,2]))),
          object_path_m=np.linalg.norm(np.diff(x.objects['world_xyz'][:,0],axis=0),axis=1).sum(),
          max_object_relative_target_error_mm=drift.max(),max_speed_m_s=speed,
          min_radius_m=radii.min(),max_radius_m=radii.max(),min_z_m=z.min())
    passed=bool(drift.max()<=1 and speed<=.6 and radii.min()>=.25 and radii.max()<=.8 and z.min()>=.01)
    return data,passed

def stream(path):
    cap=cv.VideoCapture(str(path))
    if not cap.isOpened():raise IOError(path)
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            yield image
    finally:cap.release()

def stats(x):
    b,g,s,f=x.b,x.g,x.s,x.f
    n=len(x.q)
    snapshots=set(np.linspace(0,n-1,min(7,n),dtype=int))
    refmask=cv.imread(str(b/'repair_mask.png'),0)
    render=Renderer(s,f,registered,x.plate.shape[1],x.plate.shape[0])
    ex=read(b/'eef_trajectory.json')
    assert len(ex)==n*2
    native=[]
    widths=[]
    illegal=[]
    similar=[]
    source=cv.VideoCapture(str(ROOT/'corpus/clips'/(x.id+'.mp4'))) if g.get('dynamic') else None
    cursor=-1
    try:
        for i,img in enumerate(stream(b/'robot_reconstructed.mp4')):
            q=x.q[i]
            d=s.data(q)
            p=np.array([d.site(site).xpos for site in s.sites])
            pos=(p-f.shift[i])@f.brot[i]
            native.append(pos)
            widths.append([q[s.indices(fing)].sum() for fing in s.fingers])
            for arm in range(2):
                row=ex[2*i+arm]
                assert np.allclose(pos[arm],row['pos_xyz_base'])
                assert np.allclose(row['joint_angles_rad'],q[s.indices(s.arms[arm])])
            for c in d.contact:
                names=[s.model.body(s.model.geom_bodyid[j]).name for j in c.geom]
                if c.dist<-.001 and any(a.startswith('arm') for a in names):
                    illegal.append([i,*names,float(c.dist)])
            if i in snapshots:
                src=int(round(f.X[i]))
                bg,mask=x.plate,refmask
                if source is not None:
                    while cursor<src:
                        ok,raw=source.read()
                        assert ok,(x.id,src,cursor)
                        cursor+=1
                    bg,mask=clean(registered,g,raw,src)
                if hasattr(registered,'reproject_plate'):
                    bg,mask=registered.reproject_plate(x.id,g,bg,mask,src)
                actual,_=render.paint(d,i,bg)
                similar.append(float(cv.absdiff(img,actual).mean()))
    finally:
        if source is not None:source.release()
    assert len(native)==n and len(similar)==len(snapshots)
    assert np.allclose(native,x.motion['fk_xyz']) and np.allclose(widths,x.motion['nominal_width'])
    target,planned=measure(x,x.motion['tcp_target'])
    fk,measured=measure(x,np.array(native))
    with (b/'visibility.csv').open() as fh:vis=list(csv.DictReader(fh))
    assert len(vis)==n and all(int(r['source_frame'])==round(f.X[i]) for i,r in enumerate(vis))
    visibility={k:quantiles([float(r[k]) for r in vis]) for k in
        ('active_fraction','robot_fraction','fixture_fraction','unmasked_plate_fraction')}
    counts={name:sum(1 for _ in stream(b/(name+'.mp4'))) for name in ('human','comparison_orig_vs_robot','wide')}
    counts['robot_reconstructed']=n
    assert all(v==n for v in counts.values())
    return dict(id=x.id,model=g['robot'],native_only=True,frames=counts,
        retimed_source_range=[float(f.X[0]),float(f.X[-1])],target_geometry=target,passed_target_rule=planned,
        replayed_fk=fk,passed_same_rule_at_fk=measured,
        peak_fk_error_mm=1000*np.linalg.norm(native-x.motion['tcp_target'],axis=2).max(),
        arm_contacts_gt_1mm=illegal,pixel_fractions_min_median_max=visibility,
        sampled_rgb_mae_8bit=similar,input_sha256=x.input_sha256)

def report(cases):
    return dict(method='Compare planned and stock FK object-relative TCPs through every frame. '
        'Joint rule checks position within 1 mm, reach 0.25–0.80 m, height at least 0.01 m and speed up to 0.6 m/s. '
        'Decode four views and independently re-render seven instants per case.',
        episodes=len(cases),frames=sum(r['frames']['human'] for r in cases),
        passing_fk_rules=sum(r['passed_same_rule_at_fk'] for r in cases),
        peak_fk_error_mm=max((r['peak_fk_error_mm'] for r in cases),default=None),
        rgb_mae_8bit=quantiles([d for r in cases for d in r['sampled_rgb_mae_8bit']]),cases=cases)
if __name__=='__main__':
    write(OUT/'dual_checks.json',report([stats(delivered(k)) for k in IDS]))
