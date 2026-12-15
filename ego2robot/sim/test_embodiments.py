"""End-to-end tests. Run as a script or via pytest. No display or network required."""
import json
from pathlib import Path
import numpy as np
import cv2
import mujoco as mj

if __package__:
    from .embodiments import ASSETS, BASE, REGISTRY, WHEELS, compose_scene
    from .kinematics import (DOWN, adapt_mobile_bimanual, adapt_precision_insert,
                             adapt_cap_unscrew_dexterous, adapt_parallel_jaw_drawer, min_jerk, solve_ik)
    from .physics_verifier import verify, evaluate_perturbed
    from .selective_renderer import SelectiveRenderer
else:
    from embodiments import ASSETS, BASE, REGISTRY, WHEELS, compose_scene
    from kinematics import (DOWN, adapt_mobile_bimanual, adapt_precision_insert,
                            adapt_cap_unscrew_dexterous, adapt_parallel_jaw_drawer, min_jerk, solve_ik)
    from physics_verifier import verify, evaluate_perturbed
    from selective_renderer import SelectiveRenderer

QA = Path(__file__).resolve().parent/'qa'
ORDER = ['panda','iiwa','ur5e','dual_panda','dexterous_allegro','mobile_panda',
         'precision_panda','mobile_bimanual']


def lift(name):
    xyz = np.array([.49,0,.032])
    cube = dict(name='cube',type='box',pos=xyz,size=(.027,.027,.032),mass=.055,rgba=(.93,.38,.09,1))
    bin_ = dict(type='bin',pos=(.43,.27,.005),size=(.12,.105,.032))
    s = compose_scene(name,dict(task_family='lift',objects=[cube],fixtures=[bin_],
                                target=xyz+[0,0,.11],tolerance=.015))
    R = s.data().site(s.sites[0]).xmat.reshape(3,3).copy()
    q = solve_ik(s,xyz,R)
    assert q.success
    plan = [dict(positions=xyz+[0,0,t],rotations=R,jaw=.015)
            for t in np.r_[np.zeros(17),min_jerk(0,.11,np.linspace(0,1,32))]]
    return s,plan,q.qpos


def tray(name):
    mobile = REGISTRY[name].mobile
    z = .99 if mobile else .005
    tray = dict(name='tray',type='tray',pos=(.53,0,z),mass=.09)
    obstacles = [dict(name='post',pos=(.82,-.57,.34),size=(.08,.08,.34),rgba=(.88,.36,.09,1))] if mobile else []
    target = [2.17,0,z] if mobile else [.53,0,z+.15]
    s = compose_scene(name,dict(task_family='tray' if mobile else 'lift',objects=[tray],
                                obstacles=obstacles,target=target,tolerance=.025))
    handles = np.array([[.53,.243,z+.05],[.53,-.243,z+.05]])
    q = solve_ik(s,handles,DOWN,base=[0,0,0],fingers=[.023]*4)
    assert q.success
    if mobile:
        plan = adapt_mobile_bimanual([0,0,0],[1.64,0,0],handles,obstacles,n=78)
        assert max(p['base'][1] for p in plan)>.15
        for p in plan:
            p['jaw'] = 0.
    else:
        plan = [dict(positions=handles+[0,0,h],rotations=DOWN,jaw=0.)
                for h in np.r_[np.zeros(15),min_jerk(0,.15,np.linspace(0,1,40))]]
    return s,plan,q.qpos


def scenario(name):
    if name in ('panda','iiwa','ur5e'):
        return lift(name)
    if name in ('dual_panda','mobile_bimanual'):
        return tray(name)
    if name=='dexterous_allegro':
        jar = dict(type='threaded_cap',name='jar',pos=(.5,0,0))
        s = compose_scene(name,dict(task_family='cap',objects=[jar]))
        plan = adapt_cap_unscrew_dexterous([.5,0,.17])
        q = solve_ik(s,**plan[0])
        assert q.success
        # Begin clear of the rim, with the three drive fingers extended.
        q.qpos[s.indices(s.fingers[0])[ [0,8,5] ]] = [-.12,.12,.61]
        assert not s.data(q.qpos).ncon
        return s,plan,q.qpos
    if name=='precision_panda':
        s = compose_scene(name,dict(task_family='precision_insert',hz=800))
        return s,adapt_precision_insert(s.data().site(s.sites[0]).xpos.copy(),[.47,0,.03]),None
    station = dict(type='box',pos=(1.2,.12,.39),size=(.15,.28,.39))
    s = compose_scene(name,dict(task_family='reach',fixtures=[station],tolerance=.01,
            obstacles=[dict(pos=(.3,-.61,.31),size=(.09,.09,.31),rgba=(.83,.41,.09,1))]))
    start = s.data().site(s.sites[0]).xpos.copy()
    plan = [dict(positions=p,rotations=DOWN,base=u*np.array([.42,.1,.16]))
            for p,u in zip(min_jerk(start,[1.11,.12,.9],np.linspace(0,1,64)),
                           min_jerk(0,1,np.linspace(0,1,64)))]
    return s,plan,None


def regression_checks():
    drawer = dict(type='drawer',name='drawer',pos=(.68,0,.085),mass=.35)
    s = compose_scene('panda',dict(task_family='drawer',objects=[drawer]))
    plan = adapt_parallel_jaw_drawer([.5,0,.12],[-1,0,0],.13,width=0.)
    q = solve_ik(s,plan[0]['positions'],plan[0]['rotations'],fingers=[.014,.014])
    assert q.success and not s.data(q.qpos).ncon
    calibration = dict(world_to_camera=np.eye(4),K=np.diag([500.,500.,1.]),
                       landmarks=[[.2,.1,1.]],pixels=[[100.,50.]])
    pulled = verify(s,[plan[0]]*10+plan,initial_q=q.qpos,calibration=calibration)
    assert pulled['task_success'] and pulled['reprojection_err_px']<1e-8
    assert not solve_ik(s,[10.,0.,0.]).success
    mobile = compose_scene('mobile_bimanual')
    ik = solve_ik(mobile,[[1.3,.31,.94],[1.3,-.31,.94]],DOWN)
    assert ik.success and ik.qpos[mobile.indices(BASE)[0]]>.5
    s,plan,_ = scenario('precision_panda')
    for p in plan:
        p['positions'][0] += .004
    failed = verify(s,plan)
    assert failed['peak_rim_load_N']>5 and not failed['task_success']
    s,plan,q = lift('panda')
    runs = evaluate_perturbed(s,plan,initial_q=q)
    (QA/'panda_sweep.json').write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n')
    return dict(drawer=pulled,misaligned_insertion=failed,
                panda_sweep=dict(draws=len(runs),passed=sum(r['task_success'] for r in runs)))


def test_embodiments():
    QA.mkdir(exist_ok=True)
    report = dict(mujoco=mj.__version__,assets=json.loads((ASSETS/'provenance.json').read_text()),
                  embodiments={})
    assert set(ORDER)==set(REGISTRY)
    for number,name in enumerate(ORDER,1):
        s,plan,q = scenario(name)
        trace = []
        result = verify(s,plan,initial_q=q,trace=trace,settle=1.)
        if s.spec.mobile:
            assert np.all(np.abs(trace[-1][1][s.indices(WHEELS)])>.5)
            assert result['obstacle_clearance_m']>0
            # Follow only the verification camera, leaving the physics path unchanged.
            s.model.cam_pos[s.model.camera('wide').id,:2] += trace[-1][1][s.indices(BASE)[:2]]
        if name=='dexterous_allegro':
            arm = s.indices(s.arms[0])
            result['arm_drift_rad'] = float(np.max(np.abs(np.array([q[arm] for _,q in trace])-trace[0][1][arm])))
            assert result['arm_drift_rad']<.01 and result['continuous_contact_rate']>.95
        img = SelectiveRenderer(s,aa=3).render(s.data(trace[-1][1]))
        png = QA/f'{number:02}_{name}.png'
        assert img.shape==(480,640,3)
        assert cv2.imwrite(str(png),img[:,:,::-1])
        rgb = cv2.imread(str(png))
        result.update(png=png.name,pixel_std=float(rgb.std()),active_dof=s.spec.active_dof,
                      nq=s.model.nq,task_family=s.world['task_family'])
        report['embodiments'][name] = result
        print(name,json.dumps(result),flush=True)
    report['regressions'] = regression_checks()
    (QA/'qa_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,result in report['embodiments'].items():
        assert result['steps']>0 and result['ik_success_rate']>.95,name
        assert result['task_success'] and result['pixel_std']>12,name
        assert not result['self_collision_count'] and not result['workspace_violation_count'],name


if __name__=='__main__':
    test_embodiments()
