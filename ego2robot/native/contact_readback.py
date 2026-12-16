"""Read the selected scene and replay. Reconstruct fresh stock FK and world object anchors."""
from env8 import CASES,OUT,ROOT,read,write,np,cv
from pathlib import Path
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from agent.fit import SceneFit,angles,compose_scene,interp
import hashlib
import mujoco as mj

def version(eid):
    root=OUT/'episodes'/eid
    files=['scene_plan.json','task_analysis.json','replay.npz','validation.json']
    if not all((root/n).exists() for n in files):return None
    return tuple((root/n).stat().st_mtime_ns for n in files)

def is_dual(eid):
    return CASES[eid]['robot'] in ('dual_panda','mobile_bimanual')

def is_tool(eid,g):
    if is_dual(eid):return False
    return (CASES[eid]['family'] in ('internet_wild','mobile_nav_manip') or
            (g['mode']=='tool' and g['robot']!='dexterous_allegro'))

def load_npz(file):
    with np.load(file) as a:
        return {n:a[n] for n in a.files}

def delivered(eid):
    root=OUT/'episodes'/eid
    g=read(root/'scene_plan.json')
    analysis=read(root/'task_analysis.json')
    validation=read(root/'validation.json')
    log=read(root/'motion_correction_log.json')
    info=log['mount_candidates'][log['choice']]
    replay=load_npz(root/'replay.npz')
    image=cv.imread(str(root/'plate.png'))
    meta=dict(width=image.shape[1],height=image.shape[0],fps=analysis['source_fps'])
    f=SceneFit(g,meta,replay['source_frame'],info['reach'],info['lateral'],info['scale'])
    f.axes=angles(f,info['incline'],info.get('yaw_flip',0))
    s=compose_scene(g['robot'],f.config())
    assert g['eid']==eid and g['robot']==analysis['robot'] and analysis['native_only']
    assert [s.model.joint(i).name for i in range(s.model.njnt)]==analysis['qpos_names']
    q=replay['qpos']
    assert len(q)==len(f.X)==validation['frames']
    assert np.allclose(replay['base'],f.base,atol=1.e-9)
    assert np.allclose(replay['tcp_target'],f.goals,atol=1.e-9)
    assert np.allclose(replay['tcp_rotation'],f.axes,atol=1.e-9)
    tracks=root/'objects.npz'
    if not tracks.exists() or tracks.stat().st_mtime_ns<(root/'replay.npz').stat().st_mtime_ns:
        from object_tracks import objects
        objects(eid)
    obj=load_npz(tracks)
    assert np.allclose(obj['t_s'],replay['time_s']) and np.allclose(obj['source_frame'],f.X)
    assert np.allclose(obj['arm_contact_request'],f.closures)
    assert np.allclose(obj['world_xyz'][:,0],np.einsum('nij,nj->ni',f.brot,replay['object_xyz'])+f.shift)
    ori=Rotation.from_quat(obj['world_quat_xyzw'][:,0]).as_matrix()
    assert np.allclose(ori,f.brot@replay['object_rotation'])
    digest=hashlib.sha256()
    for fn in ('scene_plan.json','replay.npz','objects.npz','validation.json'):
        digest.update((root/fn).read_bytes())
    return SimpleNamespace(id=eid,b=root,g=g,s=s,f=f,q=q,motion=replay,objects=obj,primary_R=ori,
          plate=image,meta=analysis,val=validation,input_sha256=digest.hexdigest())

def native_pad_boxes(m,arm):
    result={}
    for gid in range(m.ngeom):
        geom=m.geom(gid)
        body=m.body(int(geom.bodyid[0])).name
        if geom.type[0]!=mj.mjtGeom.mjGEOM_BOX or not body.startswith('arm%d_'%arm):continue
        if not body.endswith(('_finger','_pad')):continue
        if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):continue
        result.setdefault(body,[]).append(gid)
    return result

def quantiles(v):
    a=np.asarray(v)
    if not a.size:return None
    assert np.isfinite(a).all()
    return np.percentile(a,[0,50,100]).tolist()

def hold_drift(points,mask):
    """Peak change in the object-relative grasp vector within each continuous hold."""
    starts=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])==1)
    ends=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])==-1)
    valid=[]
    for begin,end in zip(starts,ends):
        if end-begin<2:continue
        valid.append(float(np.linalg.norm(points[begin:end]-points[begin],axis=-1).max())*1000)
    return max(valid,default=None)
