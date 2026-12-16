"""Native opposing pad opening and measured error relative to the registered grasp feature."""
from contact_readback import CASES,OUT,read,write,np,delivered,is_tool,native_pad_boxes,interp

def reference(x):
    """Registered grasp point before motion correction, expressed in world coordinates."""
    f,obj=x.f,x.objects
    active=(obj['arm_contact_request'][:,0]>.94) if x.g['mode']!='tool' else np.ones(len(x.q),bool)
    target=obj['world_xyz'][:,0]+x.primary_R@np.asarray(x.g.get('grip_local',[0,0,0]))
    if 'secondary_contact' in x.g:
        idx=next(j+1 for j,a in enumerate(x.g['fixtures']) if a.get('secondary'))
        blend=np.clip(interp(x.g['secondary_contact'],f.X,.65)[:,1],0.,1.)
        target=target*(1-blend[:,None])+obj['world_xyz'][:,idx]*blend[:,None]
    return target,active

def check(x):
    s,f=x.s,x.f
    target,active=reference(x)
    pads=native_pad_boxes(s.model,0)
    if len(pads)!=2:raise ValueError((x.id,'opposing contact geometry',pads))
    gaps=[]
    errors=[]
    for i in np.flatnonzero(active):
        d=s.data(x.q[i])
        site=d.site(s.sites[0])
        R=site.xmat.reshape(3,3)
        widths=[]
        for ids in pads.values():
            inner=[]
            for gid in ids:
                center=R.T@(d.geom_xpos[gid]-site.xpos)
                extent=np.abs(R.T@d.geom_xmat[gid].reshape(3,3))@s.model.geom_size[gid]
                inner.append(abs(center[1])-extent[1])
            widths.append(min(inner))
        gaps.append(sum(widths)-f.jaws[i,0])
        errors.append(R.T@(target[i]-site.xpos))
    e=np.asarray(errors).reshape(-1,3)
    peak=lambda a:float(np.max(np.abs(a))*1000) if len(a) else None
    return dict(eid=x.id,robot=x.g['robot'],frames=len(x.q),hold_frames=int(active.sum()),
        max_native_opening_error_mm=peak(gaps),max_grip_center_error_mm=peak(np.linalg.norm(e,axis=1)),
        max_lateral_error_mm=peak(e[:,1]),ik_rate=x.val['ik_rate'],
        robot_and_table_contacts=x.val['arm_contact_frames'],max_joint_speed_rad_s=x.val['max_joint_rad_s'],
        input_sha256=x.input_sha256)
if __name__=='__main__':
    ids=[k for k in CASES if is_tool(k,read(OUT/'episodes'/k/'scene_plan.json'))]
    write(OUT/'tool_contacts.json',[check(delivered(k)) for k in ids])
