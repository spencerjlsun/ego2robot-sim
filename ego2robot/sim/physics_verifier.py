"""Position-servo rollouts. No state writes after initialization. All metrics are SI."""
from copy import deepcopy
import numpy as np
import mujoco as mj
import cv2
if __package__:
    from .embodiments import BASE, WHEELS, wheels, compose_scene
    from .kinematics import solve_ik
else:
    from embodiments import BASE, WHEELS, wheels, compose_scene
    from kinematics import solve_ik


def reprojection_error(cal):
    if cal is None:
        return None
    T = np.array(cal['world_to_camera'],float)
    pts = np.array(cal['landmarks'],float)
    uv,_ = cv2.projectPoints(pts,T[:3,:3],T[:3,3],np.array(cal['K'],float),None)
    return float(np.sqrt(np.mean(np.sum((uv.reshape(-1,2)-cal['pixels'])**2,axis=1))))


def _command(scene,d,q,cmd):
    m = scene.model
    for i in range(m.nu):
        if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_TENDON:
            if 'jaw' in cmd:
                arm = int(m.actuator(i).name[3])
                width = np.broadcast_to(cmd['jaw'],(scene.spec.arms,))[arm]
                u = np.clip(width/scene.spec.jaw_width,0,1)
                d.ctrl[i] = 255*(1-u if scene.embodiment_id=='ur5e' else u)
        elif not m.actuator(i).name.startswith('spin_'):
            d.ctrl[i] = q[m.jnt_qposadr[m.actuator_trnid[i,0]]]


def _descendants(m,name):
    ids = {m.body(name).id}
    for i,p in enumerate(m.body_parentid):
        if p in ids:
            ids.add(i)
    return ids


def _subject(scene):
    w = scene.world
    if w.get('subject'):
        return w['subject']
    if w.get('task_family') in ('insert','precision_insert'):
        return next(o['name'] for o in w['fixtures'] if o['type']=='socket')
    objects = w['objects']+w['fixtures']
    return objects[0]['name'] if objects else None


def _pose(scene,d):
    return np.array([d.site(k).xpos.copy() for k in scene.sites])


def _predicate(scene,d,metric,last,subject,initial,minimum_height,max_tilt,held):
    w = scene.world
    family = w.get('task_family','reach')
    tol = w.get('tolerance',.012)
    if family=='reach':
        err = np.linalg.norm(_pose(scene,d)-w.get('target',last['positions']),axis=1).max()
        metric['final_tracking_err_m'] = float(err)
        return err<=tol
    if family in ('drawer','door','oven_door'):
        metric['opening'] = float(d.joint(subject+'_joint').qpos[0])
        if w.get('closing'):
            if w['objects'][0].get('flap'):
                return metric['opening']<=.02 and metric['continuous_contact_rate']>0
            return metric['opening']<= (.01 if family=='drawer' else .05)
        return metric['opening']>=w.get('threshold',.1 if family=='drawer' else .8)
    if family in ('cap','cap_unscrew','threaded_cap'):
        metric['rotation_deg'] = float(np.rad2deg(d.joint(subject+'_turn').qpos[0]))
        return metric['rotation_deg']>=w.get('threshold',200)
    if family=='collar':
        radius,h = next(f['size'] for f in w['fixtures'] if f['name']==subject)
        b = d.body(subject)
        tips = np.array([d.site(f'tip{i}').xpos for i in range(2)])
        local = (tips-b.xpos)@b.xmat.reshape(3,3)
        offset = np.linalg.norm(local[:,:2]-[[-.018,0],[.018,0]],axis=1).max()
        metric.update(insertion_depth_m=float(2*h-local[:,2].max()),pin_offset_m=float(offset))
        return (offset<=.001 and metric['insertion_depth_m']>=.0075 and
                local[:,2].min()>=0 and np.linalg.norm(local[:,:2],axis=1).max()+.004<=radius
                and metric['peak_rim_load_N']<=5 and
                (not w.get('polish') or metric['bore_contact_fraction']>=.4))
    if family in ('insert','precision_insert'):
        b = d.body(subject)
        tips = np.array([d.site(f'tip{i}').xpos for i in range(2)])
        local = (tips-b.xpos)@b.xmat.reshape(3,3)
        metric['insertion_depth_m'] = float(.03-local[:,2].max())
        offset = np.abs(local[:,:2]-[[-.018,0],[.018,0]]).max()
        metric['pin_offset_m'] = float(offset)
        return (offset<=.001 and metric['insertion_depth_m']>=.0075 and
                local[:,2].min()>=0 and metric['peak_rim_load_N']<=5)
    if family in ('wipe','wiping'):
        return metric['coverage']>=.8
    if family in ('tray','mobile_bimanual','tray_transport'):
        metric.update(max_tilt_deg=float(max_tilt),min_height_m=float(minimum_height),
                      supported_fraction=float(held))
        if max_tilt>5 or minimum_height<initial[2]-.035 or held<.9:
            return False
        if scene.spec.mobile:
            delta = d.qpos[scene.indices(BASE)]-last['base']
            metric['base_error'] = float(np.linalg.norm(delta))
            if np.linalg.norm(delta)>tol:
                return False
    if family in ('move','pick_place','tray','mobile_bimanual','tray_transport','lift'):
        metric['object_error_m'] = float(np.linalg.norm(d.body(subject).xpos-w['target']))
        return metric['object_error_m']<=tol
    raise ValueError(f'unknown task family {family}')


def verify(scene,commands,*,period=.04,settle=.65,initial_q=None,trace=None,calibration=None,
           observe=None, feedback=None, ik_options=None):
    """Execute one Cartesian command per period. Optional trace collects (time,qpos) for export."""
    m,w = scene.model,scene.world
    dt = m.opt.timestep
    d = scene.data(initial_q)
    previous = d.qpos.copy()
    commands = list(commands)
    if not commands or period<dt or settle<0:
        raise ValueError('provide commands, a period >= timestep and nonnegative settle time')
    subject = _subject(scene)
    body_ids = _descendants(m,subject) if subject else set()
    initial = d.body(subject).xpos.copy() if subject else None
    is_tray = w.get('task_family') in ('tray','mobile_bimanual','tray_transport')
    is_wipe = w.get('task_family') in ('wipe','wiping')
    if is_wipe:
        half = m.geom(subject+'_surface').size[:2]
        grid = np.stack(np.meshgrid(*[np.linspace(-.95*r,.95*r,30) for r in half]),-1)
        covered = np.zeros(grid.shape[:2],bool)
    robot = set()
    arm_by_body = {}
    for i,arm in enumerate(scene.arms):
        for b in _descendants(m,m.body(m.jnt_bodyid[m.joint(arm[0]).id]).name):
            arm_by_body[b] = i
            robot.add(b)
    if scene.spec.mobile:
        robot = _descendants(m,'chassis')
        wheel_ids = [m.actuator('spin_'+k).id for k in WHEELS]
        base_v = [m.joint(k).dofadr[0] for k in BASE]
    obstacle = set()
    for o in w['obstacles']:
        obstacle.update(_descendants(m,o['name']))
    coll = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
    clearance_pairs = [(int(g),int(h)) for h in coll if m.geom_bodyid[h] in obstacle
                       for g in coll if m.geom_bodyid[g] in robot or ((is_tray or scene.spec.mobile) and m.geom_bodyid[g] in body_ids)]
    rim = {i for i in range(m.ngeom) if '_rim' in m.geom(i).name}
    bore_contacts = set()
    peak_load = max_tilt = 0.
    min_height = clearance = np.inf
    good = held = violations = self_hits = contacts = steps = 0
    positions,errors = [],[]
    force = np.zeros(6)
    if trace is not None:
        trace.append((0.,d.qpos.copy()))
    for idx,cmd in enumerate(commands):
        if feedback is not None:
            mj.mj_forward(m,d)
            cmd = feedback(idx,d)
            commands[idx] = cmd
        ik = solve_ik(scene,previous=previous,**(ik_options or {}),**{k:v for k,v in cmd.items() if k!='jaw'})
        previous = ik.qpos
        good += ik.success
        errors.append(ik.err_m)
        start_ctrl = d.ctrl.copy()
        _command(scene,d,previous,cmd)
        change = d.ctrl-start_ctrl
        frames = round(period/dt)
        ramp = frames
        if idx==len(commands)-1:
            frames += round(settle/dt)
        for step in range(frames):
            if step<ramp:
                d.ctrl[:] = start_ctrl+change*((step+1)/ramp)
            if scene.spec.mobile:
                vx,vy,wz = d.qvel[base_v]
                a = d.joint('mobile_yaw').qpos[0]
                c,s = np.cos(a),np.sin(a)
                d.ctrl[wheel_ids] = wheels(c*vx+s*vy,-s*vx+c*vy,wz)
            mj.mj_step(m,d)
            steps += 1
            pos = _pose(scene,d)
            positions.append(pos)
            if 'workspace' in w:
                lo,hi = w['workspace']
                violations += int(np.any((pos<lo)|(pos>hi)))
            elif not scene.spec.mobile:
                violations += int(np.any(pos[:,2]<w['table_z']))
            touching = set()
            load = 0.
            for j,contact in enumerate(d.contact):
                g,h = contact.geom
                a,b = m.geom_bodyid[[g,h]]
                if a in robot and b in robot and contact.dist < -1e-6:
                    self_hits += 1
                if a in body_ids:
                    a,b = b,a
                if a not in robot or b not in body_ids:
                    continue
                mj.mj_contactForce(m,d,j,force)
                if g in rim or h in rim:
                    load += max(0.,force[0])
                    if w.get('polish') and force[0]>.001:
                        for geom_id in (g,h):
                            if geom_id in rim and m.geom_bodyid[geom_id] in body_ids:
                                bore_contacts.add(geom_id)
                if force[0]>.001 and a in arm_by_body:
                    touching.add(arm_by_body[a])
                    if is_wipe:
                        board = d.body(subject)
                        pt = (contact.pos-board.xpos)@board.xmat.reshape(3,3)
                        if pt[2]>0:
                            covered |= np.linalg.norm(grid-pt[:2],axis=2)<w.get('wipe_radius',.025)
            contacts += bool(touching)
            held += len(touching)==scene.spec.arms
            peak_load = max(peak_load,load)
            if is_tray:
                tray = d.body(subject)
                min_height = min(min_height,tray.xpos[2])
                max_tilt = max(max_tilt,np.rad2deg(np.arccos(np.clip(tray.xmat[8],-1,1))))
            instant = np.inf
            for g,h in clearance_pairs:
                instant = min(instant,mj.mj_geomDistance(m,d,g,h,100.,None))
            clearance = min(clearance,instant)
            if observe is not None:
                observe(d,load,instant,touching)
            if trace is not None and ((step+1)%round(period/dt)==0 or step==frames-1):
                trace.append((float(d.time),d.qpos.copy()))
    mj.mj_forward(m,d)
    if not np.isfinite(d.qpos).all() or abs(steps*dt-d.time)>dt/2 or any(w.number for w in d.warning):
        raise RuntimeError('unstable or incomplete MuJoCo rollout')
    jerk = np.diff(positions,n=3,axis=0)/dt**3
    metrics = dict(ik_success_rate=good/len(commands),max_ik_err_m=max(errors),
                   continuous_contact_rate=contacts/steps,peak_rim_load_N=float(peak_load),
                   peak_jerk_m_s3=float(np.linalg.norm(jerk,axis=-1).max(initial=0)),
                   self_collision_count=self_hits,workspace_violation_count=violations,
                   obstacle_clearance_m=float(clearance) if clearance_pairs else None,
                   reprojection_err_px=reprojection_error(calibration or w.get('calibration')),
                   steps=steps,hz=1/dt)
    if is_wipe:
        metrics['coverage'] = float(covered.mean())
    if w.get('task_family')=='collar':
        metrics['bore_contact_fraction'] = len(bore_contacts)/24
    success = _predicate(scene,d,metrics,commands[-1],subject,initial,min_height,max_tilt,held/steps)
    if scene.spec.mobile and w.get('check_stop'):
        metrics['base_error'] = float(np.linalg.norm(d.qpos[scene.indices(BASE)]-w['base_goal']))
        metrics['base_stop_speed'] = float(np.linalg.norm(d.qvel[base_v]))
        success = success and metrics['base_error']<=w.get('tolerance',.012) and metrics['base_stop_speed']<=.01
    metrics['task_success'] = bool(success and clearance>=0 and not violations)
    return metrics


def evaluate_perturbed(scene,commands,n_draws=30,seed=None,**kwargs):
    rng = np.random.default_rng(scene.seed if seed is None else seed)
    runs = []
    commands = list(commands)
    for _ in range(n_draws):
        world = deepcopy(scene.world)
        offsets = {}
        # Some tasks have only a fixed workpiece (e.g. a socket).
        subjects = world['objects'] or [o for o in world['fixtures'] if o['name']==_subject(scene)]
        for o in subjects:
            delta = rng.uniform(-.01,.01,2)
            o['pos'] = np.asarray(o['pos'])+np.r_[delta,0]
            offsets[o['name']] = delta.tolist()
        scale = rng.uniform(.8,1.2)
        friction = rng.uniform(.65,1.4)
        perturbed = compose_scene(scene.embodiment_id,world)
        m = perturbed.model
        for o in subjects:
            b = list(_descendants(m,o['name']))
            m.body_mass[b] *= scale
            m.body_inertia[b] *= scale
        for i,b in enumerate(m.geom_bodyid):
            if any(k in m.body(b).name for k in ('finger','_pad','_tip','_distal','_proximal','_medial')):
                m.geom_friction[i,0] *= friction
        mj.mj_setConst(m,mj.MjData(m))
        options = dict(kwargs)
        if options.get('initial_q') is not None:
            q = perturbed.home.copy()
            names = sum(scene.arms+scene.fingers,[]) + (list(BASE) if scene.spec.mobile else [])
            ids = scene.indices(names)
            q[ids] = np.asarray(options['initial_q'])[ids]
            options['initial_q'] = q
        runs.append(dict(offsets_m=offsets,mass_scale=scale,friction_scale=friction,
                         **verify(perturbed,commands,**options)))
    return runs
