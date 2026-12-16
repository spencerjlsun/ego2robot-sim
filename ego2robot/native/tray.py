"""Signed distances from four native finger pad sets to the registered tray.

The measurement follows its scripted world pose and uses only the visible
primary body's component geometry. An annulus has 48 convex sectors, matching
the rendered hollow interior. Side tabs are included only when present.
"""
from contact_readback import OUT,CASES,read,write,np,mj,delivered,is_dual,native_pad_boxes
from agent.draw import one_part
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

def is_tray(k,g):
    label=(g['subject']+' '+CASES[k]['task']).lower()
    return is_dual(k) and any(t in label for t in ('tray','platter','托盘','餐盘'))

def xyz(a):return ' '.join(str(float(x)) for x in np.asarray(a).ravel())

def sectors(p):
    x,y,z=np.asarray(p[2])/2
    wall=(p[5] if len(p)>5 else None) or .002
    inside=max(.00005,x-wall)/x
    angles=2*np.pi*np.arange(49)/48
    for i in range(48):
        yield np.array([[r*x*np.cos(a),r*y*np.sin(a),h] for r in (inside,1.)
                       for h in (-z,z) for a in angles[i:i+2]])

def clearance_model(x):
    xml=ET.fromstring(x.s.xml)
    asset=xml.find('asset')
    body=ET.SubElement(xml.find('worldbody'),'body',name='tracked_primary',mocap='true')
    names=[]
    for j,p in enumerate(x.g['parts']):
        center,R,_,geom=one_part(p)
        pose=dict(pos=xyz(center),quat=xyz(np.roll(Rotation.from_matrix(R).as_quat(),1)),
                  contype='0',conaffinity='0')
        if p[0]=='box':
            name='tracked_box_%d'%j
            ET.SubElement(body,'geom',name=name,type='box',size=xyz(np.asarray(p[2])*.5),**pose)
            names.append(name)
        else:
            # Boxes are exact primitives. Other rendered shapes use their vertex hulls.
            pieces=sectors(p) if p[0]=='ring' else [geom[0]]
            for l,vertices in enumerate(pieces):
                name=f'tracked_part_{j}_{l}'
                ET.SubElement(asset,'mesh',name=name,vertex=xyz(vertices))
                ET.SubElement(body,'geom',name=name,mesh=name,type='mesh',**pose)
                names.append(name)
    model=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    assert model.nq==x.q.shape[1] and model.nmocap==1
    for i in range(x.s.model.njnt):assert model.joint(i).name==x.s.model.joint(i).name
    pads=[ids for a in range(2) for ids in native_pad_boxes(model,a).values()]
    assert len(pads)==4 and all(pads)
    return model,pads,[model.geom(name).id for name in names]

def check(x):
    model,pads,target=clearance_model(x)
    d=mj.MjData(model)
    rows=[]
    for i,a in enumerate(x.q):
        d.qpos[:]=a
        d.mocap_pos[0]=x.objects['world_xyz'][i,0]
        d.mocap_quat[0]=np.roll(x.objects['world_quat_xyzw'][i,0],1)
        mj.mj_forward(model,d)
        distance=[min(mj.mj_geomDistance(model,d,gi,gj,10.,None) for gi in finger for gj in target)
                  for finger in pads]
        rows.append(distance)
    gaps=1000*np.array(rows)
    level=x.objects['arm_contact_request'].min(axis=1)
    mask=(level>=.995)&x.objects['geometry_active'][:,0].astype(bool)
    measured=gaps[mask]
    assert np.isfinite(gaps).all()
    record=dict(episode=x.id,frames=len(rows),subject=x.g['subject'],components=len(x.g['parts']),
             fully_closed_frames=int(mask.sum()),units='mm',input_sha256=x.input_sha256,
             min_distance=float(measured.min()) if mask.any() else None,
             max_distance=float(measured.max()) if mask.any() else None,
             median=float(np.median(measured)) if mask.any() else None,
             all_four_within_1mm=int((abs(measured).max(1)<1.).sum()))
    samples=[dict(frame_idx=i,frame=t,level=v,gaps_mm=a,eligible=bool(keep))
           for i,(t,v,a,keep) in enumerate(zip(x.f.X,level,gaps,mask))]
    return dict(summary=record,samples=samples)

def report(cases):
    held=[r for c in cases for r in c['samples'] if r['eligible']]
    gaps=np.asarray([r['gaps_mm'] for r in held]).reshape(-1,4)
    summary=dict(episodes=len(cases),units='mm',
      method='Signed nearest distance of each native pad set to all rendered tray components in world coordinates. Dual closure requests at least 0.995.',
      fully_closed_frames=len(held),all_four_within_1mm=int((abs(gaps).max(1)<1.).sum()),
      min_distance=float(gaps.min()) if len(held) else None,
      max_distance=float(gaps.max()) if len(held) else None,
      median=float(np.median(gaps)) if len(held) else None)
    return dict(summary=summary,cases=cases)

if __name__=='__main__':
    cases=[check(delivered(k)) for k in CASES if is_tray(k,read(OUT/'episodes'/k/'scene_plan.json'))]
    write(OUT/'tray_contacts.json',report(cases))
