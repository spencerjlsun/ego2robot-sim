"""FK checks of pad openings and the nominal grasp feature, in SI units."""
from env8 import *
from agent.timeline import plan
IDs=[k for k,d in CASES.items() if d['family'] in ('internet_wild','mobile_nav_manip')]

def check(n):
    g,m,mod,clip=load(IDs[n]);s,f,q,e,d,tr,j=plan(g,m)
    assert np.allclose(q,np.load(OUT/'episodes'/IDs[n]/'replay.npz')['qpos'])
    p,Q=f.object()
    local=[.108,-.169,0] if n==1 else g.get('offset',[0,0,0])
    nominal=p+Q@local
    active=(f.grip>.94) if g['mode']!='tool' else np.ones(len(f.X),bool)
    errors=[];gaps=[];forces=[]
    for i in np.flatnonzero(active):
        dat=s.data(q[i]);site=dat.site(s.sites[0]);R=site.xmat.reshape(3,3)
        target=f.world(i,nominal[i])
        local_error=R.T@(target-site.xpos)
        widths=[]
        for gid in range(s.model.ngeom):
            geom=s.model.geom(gid)
            name=s.model.body(int(geom.bodyid[0])).name
            if geom.type[0]!=6 or not (name.endswith('_pad') or name.endswith('_finger')):continue
            center=R.T@(dat.geom_xpos[gid]-site.xpos)
            extent=np.abs(R.T@dat.geom_xmat[gid].reshape(3,3))@geom.size
            widths.append(abs(center[1])-extent[1])
        gap=2*min(widths)
        gaps.append(gap-f.jaws[i,0]);errors.append(local_error)
    errors=np.array(errors)
    return dict(eid=IDs[n],frames=int(len(q)),hold_frames=int(active.sum()),max_native_opening_error_mm=float(np.max(np.abs(gaps))*1000),max_grip_center_error_mm=float(np.max(np.linalg.norm(errors,axis=1))*1000),max_lateral_error_mm=float(np.max(abs(errors[:,1]))*1000),
        ik_rate=d[0]['ik_rate'],robot_and_table_contacts=d[0]['arm_contact_frames'],max_joint_speed_rad_s=d[0]['max_joint_rad_s'])
if __name__=='__main__':
    data=[check(i) for i in range(8)]
    for row in data:print(row)
    write(OUT/'tool_contacts.json',data)
