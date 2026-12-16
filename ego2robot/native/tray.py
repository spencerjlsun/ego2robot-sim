"""Native pad to tab clearances in a MuJoCo geometric replay, in millimetres.

The placed tab proxies match the visual side-tab cuboids. Mocap reproduces the
trajectory of the tray. This measures proximity, without integrating dynamics.
"""
from dual_checks import OUT, delivered, np, IDS, Path, write
from scipy.spatial.transform import Rotation
import mujoco as mj
from xml.etree import ElementTree as ET

def xyz(v):
    return ' '.join(str(z) for z in v)

def main():
    b,g,s,f,motion,photo=delivered(0)
    q=motion['qpos']
    xml=ET.fromstring(s.xml)
    tray=ET.SubElement(xml.find('worldbody'),'body',name='tracked_tray',mocap='true')
    for j,(_,p,sz,*_) in enumerate(g['parts'][-2:]):
        ET.SubElement(tray,'geom',name='tab'+str(j),type='box',size=xyz(np.array(sz)*.5),pos=xyz(p))
    mo=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    dt=mj.MjData(mo)
    targ,R=f.object()
    sites=[(mo.geom('tab'+str(j)).id,[g for g in range(mo.ngeom)if mo.body(mo.geom_bodyid[g]).name=='arm%d_%s_finger'%(j,finger)and mo.geom_type[g]==mj.mjtGeom.mjGEOM_BOX])for j in [0,1]for finger in ['left','right']]
    D=[]
    for i,a in enumerate(q):
        dt.qpos[:]=a
        dt.mocap_pos[0]=targ[i]
        dt.mocap_quat[0]=np.roll(Rotation.from_matrix(R[i]).as_quat(),1)
        mj.mj_forward(mo,dt)
        D.append([min(mj.mj_geomDistance(mo,dt,gi,tab,.3,None)for gi in pads)for tab,pads in sites])
    D=np.array(D)*1.e3
    # Exclude deliberately changing grip widths at the two grip transitions.
    mask=(f.closures.min(axis=1)>=.995)
    summary=dict(episode=IDS[0],method='Exported replay.npz qpos, MuJoCo native pad collision box to moving tab cuboid signed distance',units='mm',fully_closed_frames=int(mask.sum()),min_distance=float(D[mask].min()),max_distance=float(D[mask].max()),median=float(np.median(D[mask])),all_four_within_1mm=int((abs(D[mask]).max(1)<1.).sum()))
    print(summary)
    write(OUT/'tray_contacts.json',dict(summary=summary,samples=[dict(frame=t,level=v,gaps_mm=a)for t,v,a in zip(f.X,f.closures[:,0],D)]))

if __name__=='__main__':
    main()
