"""Compile metric estimates into conservative contact proxies and servo trajectories."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sim import kinematics as k
from sim.embodiments import REGISTRY, compose_scene
from sim.physics_verifier import verify
sys.path.pop(0)

MODES = ('astra_corrected','direct_1to1','gaussian_smooth')


def clip(x,lo,hi):
    return float(np.clip(x,lo,hi))


def rz(deg):
    return Rotation.from_euler('z',deg,degrees=True).as_matrix()


def calibration(camera, resolution):
    eye,target = (np.array(camera[key],float) for key in ('pos','target'))
    forward = target-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1])
    right = right/np.linalg.norm(right) if np.linalg.norm(right)>1e-8 else np.array([1.,0,0])
    R = np.array([right,np.cross(forward,right),forward])
    w,h = resolution
    f = h*.5/np.tan(np.deg2rad(camera['fovy'])*.5)
    pts = camera['landmarks']
    return dict(world_to_camera=np.c_[R,-R@eye],K=[[f,0,w/2],[0,f,h/2],[0,0,1]],
                landmarks=[p['world_xyz_m'] for p in pts],
                pixels=[np.multiply(p['normalized_xy'],resolution) for p in pts])


def make_world(spec, embodiment_id, resolution=(960,540)):
    s = REGISTRY[embodiment_id]
    plan = spec['plan']
    partition = spec['selective_partition']
    objs = partition['active_3d_objects']
    obj = next(o for o in objs if o['name']==plan['subject'])
    kind = obj['shape_primitive']
    receiver = next((o for o in objs if o is not obj and o['role']=='target_container'),None)
    cam = partition['camera_fit']
    camera = dict(pos=cam['cam_pos_m'],target=cam['cam_target_m'],fovy=cam['fovy_deg'],
                  landmarks=cam['2D_landmarks'])
    w = dict(camera_pose=camera, calibration=calibration(camera,resolution), subject='payload',
             objects=[],fixtures=[],obstacles=[],check_stop=s.mobile,proxy_notes=[],source_subject=obj['name'])
    x,y,_ = obj['est_pos_world_m']
    sx,sy,sz = np.array(obj['est_size_m'])/2
    mass = obj['mass_kg']
    goal = np.array(plan['target_xyz_m'],float)
    moving = dict(name='payload',active=True,mass=clip(mass,.015,.20),
                  friction=[clip(obj['friction_prior'],.45,1.8),.004,.0001])
    x,y = clip(x,.39,.55),clip(y,-.19,.19)
    strategies = {a['adaptation_strategy'] for a in spec.get('embodiment_adaptations',[])}
    if embodiment_id=='mobile_panda':
        end = np.asarray(plan['base_end'],float)
        w.update(base_goal=end, target=goal)
        # A stationary workpiece marks the inspection/reach station.
        mode = plan.get('task',plan.get('mode'))
        if mode in ('reach','mobile_nav') or (mode not in ('move','pick_place') and
                                               obj['role'] in ('fixture','obstacle')):
            moving.update(type='box',pos=obj['est_pos_world_m'],size=[sx,sy,sz],ego_invisible=True)
            w['fixtures'].append(moving)
            w.update(task_family='reach')
        else:
            size = [clip(sx,.022,.05),clip(sy,.018,.031),clip(sz,.022,.047)]
            moving.update(type='box',pos=[x,y,.75+size[2]],size=size,rgba=[.70,.68,.64,1])
            w['objects'].append(moving)
            w.update(task_family='pick_place',tolerance=.025)
            shared_support=np.max(np.abs(goal[:2]-[x,y]))<.185 and goal[2]>.89
            if shared_support:
                # Overlapping vertical extrusions are a single worktop.
                # Keep the horizontal displacement and use the measured pick level.
                goal[2]=.75+size[2]
                w['proxy_notes'].append('Unified overlapping pick and drop shelves on their common support plane.')
            for i,(cx,cy,top) in enumerate([(x,y,.75),(goal[0],goal[1],goal[2]-size[2])]):
                w['fixtures'].append(dict(type='box',name=f'support{i}',pos=[cx,cy,top-.012],
                                          size=[.09,.09,.012],ego_invisible=True))
            w['proxy_notes'].append('Rigid handheld payload and two local support shelves.')
    elif kind=='threaded_cap' or (kind=='bottle' and (obj['role']=='articulated' or
              strategies.intersection(('open_jaw_wrist_reset','dexterous_finger_gait',
                                       'fixture_brace_replacement')))):
        w.update(task_family='cap')
        if s.precision:
            w.update(precision_tool='jaw',hz=800)
            w['proxy_notes'].append('Interchangeable precision station in jaw configuration.')
        moving.update(type='threaded_cap',pos=[x,y,0])
        w['fixtures'].append(moving)
    elif s.precision or kind in ('socket','collar'):
        if not s.precision:
            raise ValueError('mating fixture needs precision_panda')
        w.update(task_family='precision_insert',hz=800,precision_tool='pins')
        moving.update(type='socket',pos=[x,clip(y,-.12,.12),0],ego_invisible=True)
        if kind=='collar':
            # Bore radius must clear both pin centres and the 4 mm tip radii.
            r = clip(min(sx,sy)-.008,.025,.05)
            moving.update(type='collar',size=[r,clip(sz,.015,.05)],ego_invisible=True)
            w.update(task_family='collar',polish=any(e['phase']=='manipulate'
                                                    for e in spec.get('event_graph',[])))
        elif kind!='socket':
            w['proxy_notes'].append('Tight mating represented by a dual-pin socket.')
        w['fixtures'].append(moving)
    elif kind in ('drawer','door','oven_door'):
        travel = obj.get('joint_travel_m_or_deg') or (.14 if kind=='drawer' else 75)
        w['closing'] = travel<0
        travel = abs(travel)
        if kind=='drawer':
            travel = clip(travel,.055,.22)
            dx,dy,dz = clip(sx,.055,.18),clip(sy,.045,.20),clip(sz,.016,.085)
            dpos = [clip(obj['est_pos_world_m'][0],.40,.72),
                    clip(obj['est_pos_world_m'][1],-.22,.22),
                    max(dz,clip(obj['est_pos_world_m'][2],.018,.12))]
            knob = dz<=.042
            hx = -(dx+.070)
            hz = min(.014,.32*dz) if not knob else .008
            w['threshold'] = max(.042,.72*travel)
            moving.update(type=kind,pos=dpos,axis=[-1,0,0],travel=travel,mass=clip(mass,.15,1.5),
                          size=[dx,dy,dz],hollow=True,knob=knob,handle_offset=[hx,0.,hz],
                          rgba=[.58,.58,.52,1])
        else:
            travel = np.deg2rad(clip(travel,55,95))
            moving.update(type=kind,pos=[clip(obj['est_pos_world_m'][0],.67,.72),y,.04],
                          axis=[0,-1,0],travel=travel,mass=clip(mass,.25,1.5))
            if kind=='door' and w['closing'] and abs((obj.get('joint_axis') or [0,0,0])[0])>.7:
                # Thin horizontal lid. The joint origin is on the fixed outer edge.
                axis = np.sign(obj['joint_axis'][0])
                moving.update(axis=[axis,0,0],flap=True,size=[sx,sy,sz],mass=mass,
                              pos=goal-[0,axis*sy,0],travel=np.deg2rad(abs(obj['joint_travel_m_or_deg'])))
                w['proxy_notes'].append('Horizontal flap press with hinge resistance. Tape omitted.')
            elif kind=='door' and abs((obj.get('joint_axis') or [0,0,0])[2])>.7:
                moving.update(axis=[0,0,1],side_hinge=True)
                moving['pos'][1] -= .17
        w.update(task_family=kind)
        if embodiment_id=='iiwa':
            w['base_mounts'] = [[-.15,0,0]]
        w['objects'].append(moving)
    elif kind=='wiping_board' and s.arms==1:
        moving.update(type=kind,pos=[x,y,.012],size=[clip(sx,.05,.13),clip(sy,.05,.18),.012],ego_invisible=True)
        w.update(task_family='wipe')
        w['fixtures'].append(moving)
    elif s.arms==2:
        if kind not in ('tray','bin'):
            w['proxy_notes'].append('Two-handed transport only. Proxy does not simulate folding or deformation.')
        # A single rigid proxy includes tray contents; handles are part of the body.
        x,y = clip(x,.47,.54),clip(y,-.045,.045)
        z = clip(obj['est_pos_world_m'][2]-sz,.94,1.06) if s.mobile else .005
        moving.update(type='tray',pos=[x,y,z],size=[clip(sx,.085,.15),clip(sy,.16,.24),
                      clip(sz,.022,.038)],mass=clip(mass,.075,.22),rgba=[.55,.60,.62,1])
        if s.mobile:
            end = np.array(plan['base_end'],float)
            w.update(task_family='mobile_bimanual',base_goal=end,
                     target=rz(np.rad2deg(end[2]))@moving['pos']+np.r_[end[:2],0.])
        else:
            gx,gy = clip(goal[0],.37,.59),clip(goal[1],-.15,.15)
            if receiver and receiver['shape_primitive']=='bin':
                a,b,h = np.clip([sx,sy,sz],[.065,.09,.022],[.15,.24,.038])
                bx,by,bh = np.array(receiver['est_size_m'])/2
                moving.update(size=[a,b,h],pos=[x,y,max(.015,obj['est_pos_world_m'][2]-h)])
                w['fixtures'].append(dict(name='receiver',type='bin',active=True,ego_invisible=True,
                    pos=[gx,gy,.005],size=[max(bx,a+.022),max(by,b+.085),clip(bh,.02,.08)],
                    rgba=[.33,.59,.68,1]))
                z = .015
                w['proxy_notes'].append('Basket widened for rigid handles and jaw clearance. '
                    'Tray verification ends at supported seating before release.')
            w.update(task_family='tray_transport',target=[gx,gy,z])
        w['tolerance'] = .025
        w['objects'].append(moving)
        w['proxy_notes'].append('Rigid load and handles. Tray origin is the bottom panel centre.')
    else:
        # Use an axis-aligned dynamic collision proxy. The Allegro grasps
        # opposite sides of a hollow cup with its two outer fingers.
        if kind=='cup' and s.jaw_width is None:
            radius = clip((sx+sy)/2,.031,.035)
            half = clip(sz,.037,.049)
            moving.update(type='cup',size=[radius-.008,half],pos=[x,y,0],
                          mass=clip(mass,.018,.055),rgba=[.74,.76,.78,1])
            z = 0.
        else:
            z = clip(sz,.022,.047)
            size = [clip(max(sx,sy),.023,.05),clip(min(sx,sy),.018,.031),z]
            moving.update(type='box',size=size,pos=[x,y,z],rgba=[.70,.68,.64,1])
            if kind in ('cylinder','sphere'):
                r = clip(min(sx,sy),.021,.03)
                amount = [r,z] if kind=='cylinder' else [r]
                z = amount[-1]
                moving.update(type=kind,size=amount,pos=[x,y,z])
        w['objects'].append(moving)
        dest = receiver
        if dest:
            gx,gy = dest['est_pos_world_m'][:2]
            gx,gy = clip(gx,.39,.56),clip(gy,-.20,.20)
            bx,by = np.clip(np.array(dest['est_size_m'][:2])/2,[.065,.085],[.115,.104])
            if s.jaw_width is None:
                bx,by = .115,.104
            separation = by+(.101 if s.jaw_width is None else .084)
            if abs(gy-y)<separation:
                gy = y+(separation if y<=0 else -separation)
                w['proxy_notes'].append('Receiver shifted laterally for open-jaw and handle clearance.')
            height = clip(dest['est_size_m'][2]/2,.019,.036)
            w['fixtures'].append(dict(name='receiver',type='bin',pos=[gx,gy,.005],
                size=[bx,by,height],active=True,ego_invisible=True,rgba=[.33,.59,.68,1]))
            z += .010
        else:
            gx,gy = clip(goal[0],.37,.59),clip(goal[1],-.24,.24)
        w.update(task_family='pick_place',target=[gx,gy,z],tolerance=.025)
    for i,o in enumerate(objs):
        if o['role']=='obstacle' and o is not obj:
            size = np.clip(np.array(o['est_size_m'])/2,.01,.6)
            pos = np.array(o['est_pos_world_m'],float)
            pos[2] = max(pos[2],size[2])
            w['obstacles'].append(dict(name=f'barrier{i}',type='box',pos=pos,size=size,active=True,ego_invisible=True))
    if embodiment_id=='mobile_panda':
        # Pick the closest free initial chassis position, preserving every
        # barrier in world coordinates. Shell half widths plus 10 mm margin.
        inflated = [(o['pos'][:2],o['size'][:2]+[.49,.4065]) for o in w['obstacles']
                    if o['pos'][2]-o['size'][2]<.73]
        def edges(axis):
            return [0.]+[c[axis]+sign*r[axis] for c,r in inflated for sign in (-1,1)]
        candidates = ([x,y,0.] for x in edges(0) for y in edges(1)
                      if all(np.any(np.abs(c-[x,y])>=r-1e-9) for c,r in inflated))
        base = np.array(min(candidates,key=np.linalg.norm))
        if np.linalg.norm(base)>0:
            w['base_pose'] = base
            w['proxy_notes'].append('Initial chassis shifted outside estimated barriers. Destination unchanged.')
    compiled = [obj['name']]+[o['name'] for o in objs if o['role']=='obstacle']
    if any(o['name']=='receiver' for o in w['fixtures']):
        compiled.append(receiver['name'])
    w['unmodeled_objects'] = [o['name'] for o in objs if o['name'] not in compiled]
    w['proxy_notes'].append('Canonical upright station axes. Source extents and poses are clamped to adapter reach.')
    return w


def interpolate(a,b,n):
    return k.min_jerk(a,b,np.linspace(0,1,n))


def grip_fingers(closure):
    # Oppose index and ring digits about the cup. Keep middle and thumb clear.
    u = -.18+.65*closure
    return [-u,.30,.30,.14, 0,-.16,0,.05, u,.30,.30,.14, 1,.46,.63,.5]


def pick_place(scene,p,n):
    obj = scene.world['objects'][0]
    dex = scene.spec.jaw_width is None
    if dex:
        offset = np.array([.008,0,.081 if obj['type']=='cup' else .042])
    else:
        offset = np.zeros(3)
    offset += np.clip(p['grasp_offset_m'],-.012,.012)
    origin = np.array(obj['pos'])
    dest = np.array(scene.world['target'])
    yaw = clip(p['yaw_deg'],-65,65)
    up = np.array([0,0,clip(p['lift_m'],.135,.22)])
    waypoints = [(origin+up,0,0,0),(origin,0,0,n(26)),(origin,0,1,n(17)),
                 (origin+up,0,1,n(30)),(dest+up,yaw,1,n(42)),
                 (dest,yaw,1,n(31)),(dest,yaw,0,n(17)),(dest+up,yaw,0,n(27))]
    result = []
    for (a,r,g,_),(b,t,h,count) in zip(waypoints,waypoints[1:]):
        for u in interpolate(0,1,count):
            rot = rz(r+u*(t-r))
            closure = (g+u*(h-g))*clip(p['closure'],.6,1)
            cmd = dict(positions=a+u*(b-a)+rot@offset,rotations=rot@k.DOWN)
            if dex:
                if obj['type']=='cup':
                    cmd['fingers'] = grip_fingers(closure)
                else:
                    grip = 'pinch' if obj['type']=='box' else 'power_wrap'
                    cmd['fingers'] = k.synergy(grip,closure)
            else:
                cmd['jaw'] = .079-.071*closure
            result.append(cmd)
    return result


def navigate(world,hand,n):
    # Both gripper and chassis follow the same SE(2) transform. A blocked
    # inflated route is still subject to physical collision and stop tests.
    base = world.get('base_pose',np.zeros(3))
    shelves = [o for o in world['fixtures'] if o['name'].startswith('support')]
    for radius in (.66,.5):
        barriers = [dict(pos=o['pos'],size=np.array(o['size'])[:2]+radius)
                    for o in world['obstacles']]
        barriers.extend(dict(pos=o['pos'],size=np.array(o['size'])[:2]+.145) for o in shelves)
        try:
            return k.adapt_mobile_bimanual(base,world['base_goal'],hand,
                                            barriers,n=n(115),radius=0.)
        except ValueError:
            continue
    world['proxy_notes'].append('No inflated route. Direct attempt subject to substep clearance checks.')
    return k.adapt_mobile_bimanual(base,world['base_goal'],hand,n=n(115))


def mobile_single(scene,p,n,delta):
    world = scene.world
    pick = world['task_family']=='pick_place'
    up = np.array([0,0,clip(p['lift_m'],.135,.22)])
    goal = world['target']+delta
    path = []
    def segment(a,b,opening,closed,base,count):
        for u in interpolate(0,1,n(count)):
            path.append(dict(base=base,positions=a+u*(b-a),rotations=rz(np.rad2deg(base[2]))@k.DOWN,
                             jaw=opening+u*(closed-opening)))
    jaw = .079
    base = world.get('base_pose',np.zeros(3))
    if pick:
        start = np.asarray(world['objects'][0]['pos'])+delta
        carry = start+up
        jaw -= .071*clip(p['closure'],.6,1)
        segment(carry,start,.079,.079,base,26)
        segment(start,start,.079,jaw,base,17)
        segment(start,carry,jaw,jaw,base,30)
    else:
        carry = base+[.42,0,1.05]
    transit = navigate(world,carry,n)
    path.extend(dict(cmd,jaw=jaw) for cmd in transit)
    end = world['base_goal']
    last = transit[-1]['positions']
    segment(last,last,jaw,jaw,end,21)
    segment(last,goal+up,jaw,jaw,end,34)
    segment(goal+up,goal,jaw,jaw,end,30)
    if pick:
        segment(goal,goal,jaw,.079,end,17)
        segment(goal,goal+up,.079,.079,end,27)
    return path


def motion_plan(scene,p):
    w = scene.world
    family = w['task_family']
    o = (w['objects'] or w['fixtures'])[0]
    pos = np.array(o['pos'])
    delta = np.clip(p['grasp_offset_m'],-.015,.015)
    def n(count):
        return round(count/clip(p['speed_scale'],.6,1.4))
    if scene.embodiment_id=='mobile_panda':
        return mobile_single(scene,p,n,delta)
    if family=='collar':
        radius,h = o['size']
        top = pos+[0,0,2*h]+delta
        depth = clip(p['insert_depth_m'],.008,.018)
        start = scene.data().site(scene.sites[0]).xpos.copy()
        path = k.adapt_precision_insert(start,top,depth,n(36))
        if w['polish']:
            centre = top+[0,0,.05-depth]
            # Sweep half of the 24-facet bore with the outer pin.
            # Compensate for the changing face normal, then recenter.
            def radial(angle):
                normal = np.deg2rad((angle+7.5)%15-7.5)
                return (radius-.004+.00001)/np.cos(normal)-.018
            edge = centre+[radial(0),0,0]
            path.extend(dict(positions=pt,rotations=k.DOWN) for pt in interpolate(centre,edge,n(24)))
            for a,b in [(0,85),(85,0),(0,-85),(-85,0)]:
                for angle in interpolate(a,b,n(90)):
                    R = rz(angle)
                    path.append(dict(positions=centre+R[:,0]*radial(angle),rotations=R@k.DOWN))
            path.extend(dict(positions=pt,rotations=k.DOWN) for pt in interpolate(edge,centre,n(24)))
        return path
    if family=='precision_insert':
        start = scene.data().site(scene.sites[0]).xpos.copy()
        return k.adapt_precision_insert(start,pos+[0,0,.03]+delta,
                                        clip(p['insert_depth_m'],.008,.018),n(36))
    if family=='cap':
        cap = pos+[0,0,.185 if scene.embodiment_id=='iiwa' else .17]+delta
        if scene.spec.jaw_width is None:
            return k.adapt_cap_unscrew_dexterous(cap,int(clip(p['cycles'],2,10)))
        count = n(24)
        dual = k.adapt_cap_unscrew_dual_jaw(pos+[0,.012,.075],cap,angle=np.deg2rad(340),n=count)
        # Oppose across X from the side so the bracing palm clears the driver.
        brace = Rotation.from_euler('x',-75,degrees=True).as_matrix()@k.DOWN@rz(-90)
        # Keep the final drive under load. Only intermediate strokes need resets.
        dual = dual[:-(count+count//3)]
        for step in dual:
            step['rotations'][0] = brace
            if step['jaw'][1]<.06:
                step['jaw'][1] = .035
        if scene.spec.arms==1:
            return [{key:val[1] for key,val in c.items()} for c in dual]
        return dual
    if family=='wipe':
        a,b,h = o['size']
        # Short overlapping passes avoid dragging a high-friction fingertip
        # sideways under load. Unload along the normal between passes.
        path = []
        xs = np.linspace(-a+.02,a-.02,max(2,int(np.ceil((2*a-.04)/.036))+1))
        ys = np.linspace(-b+.028,b-.028,max(2,int(np.ceil((2*b-.056)/.051))+1))
        for i,y in enumerate(ys):
            for x in xs[::(-1)**i]:
                finger_extension = .045 if scene.spec.jaw_width is None else 0.
                site = pos+[x,y,h+.005+finger_extension]+delta
                raised = site+[0,0,.02]
                stop = site+[.012,0,0]
                path.extend(dict(positions=pt,jaw=.05,rotations=k.DOWN)
                            for pt in interpolate(raised,site,n(6)))
                path.extend(dict(cmd,jaw=.05) for cmd in k.adapt_wiping_sweep([site,stop],n(6)))
                path.extend(dict(positions=pt,jaw=.05,rotations=k.DOWN)
                            for pt in interpolate(stop,raised,n(6)))
        return path
    if family=='drawer':
        hoff = np.array(o.get('handle_offset',[-.18,0.,.035]),float)
        grasp = pos+hoff+delta
        grasp[2] = max(grasp[2],.022)
        pull = k.adapt_parallel_jaw_drawer(grasp,o['axis'],o['travel'],n(44),0.)
        if w['closing']:
            pull.reverse()
        return [pull[0]]*n(12)+pull
    if family in ('door','oven_door'):
        if o.get('flap'):
            _,half,thickness = o['size']
            edge = pos+[0,o['axis'][0]*1.5*half,thickness+.008]+delta
            above = edge+[0,0,1.5*half*np.sin(o['travel'])+.06]
            return [dict(positions=pt,rotations=k.DOWN,jaw=.04)
                    for pt in interpolate(above,edge,n(46))]
        path = []
        # Keep a fixed oblique grasp on the round handle as it rolls in the jaws.
        grasp = k.DOWN@rz(-90)@Rotation.from_euler('x',-30,degrees=True).as_matrix()
        sweep = o['travel'] if w['closing'] else min(o['travel'],1.06)
        a,b = (sweep,0) if w['closing'] else (0,sweep)
        for angle in np.r_[np.full(n(12),a),interpolate(a,b,n(47))]:
            R = Rotation.from_rotvec(angle*np.asarray(o['axis'])).as_matrix()
            if o.get('side_hinge'):
                path.append(dict(positions=pos+R@([-.082,.25,.24]+delta),
                                 rotations=R@grasp,jaw=0.))
            else:
                path.append(dict(positions=pos+R@([-.082,0,.24]+delta),
                                 rotations=grasp,jaw=0.))
        return path
    if family in ('tray_transport','mobile_bimanual'):
        _,b,h = o['size']
        handles = pos+np.array([[0,b+.013,2*h],[0,-b-.013,2*h]])+delta
        if scene.spec.mobile:
            path = navigate(w,handles,n)
            return [dict(c,jaw=0.) for c in [path[0]]*10+path]
        up = np.array([0,0,clip(p['lift_m'],.09,.18)])
        dest = np.subtract(w['target'],pos)
        shifts = [(np.zeros(3),np.zeros(3),14),(np.zeros(3),up,34),
                  (up,dest+up,44),(dest+up,dest,36)]
        return [dict(positions=handles+t,rotations=k.DOWN,jaw=0.) for a,b,count in shifts
                for t in interpolate(a,b,n(count))]
    return pick_place(scene,p,n)


def baseline(scene,spec,length,smooth):
    track = spec['source_track']
    frames = np.array([t['frame'] for t in track])
    grid = np.linspace(spec['event_graph'][0]['source_frame_range'][0],
                       spec['event_graph'][-1]['source_frame_range'][1],length)
    def sample(key):
        data = np.asarray([x[key] for x in track])
        a = np.array([np.interp(grid,frames,col) for col in data.reshape(len(track),-1).T])
        a = a.T.reshape((length,)+data.shape[1:])
        return gaussian_filter1d(a,3,axis=0) if smooth else a
    result = []
    for pos,yaw,jaw,base in zip(*map(sample,['hands_xyz_m','yaw_deg','aperture_m','base_xyyaw'])):
        cmd = dict(positions=pos,rotations=rz(yaw)@k.DOWN)
        if scene.spec.mobile:
            cmd['base'] = base
        if scene.spec.jaw_width is None:
            cmd['fingers'] = k.synergy('power_wrap',clip(1-jaw[0]/.08,0,1))
        else:
            cmd['jaw'] = jaw
        result.append(cmd)
    return result


def initial(scene,cmd):
    args = {key:value for key,value in cmd.items() if key!='jaw'}
    if scene.world['task_family'] in ('precision_insert','collar'):
        return scene.home.copy()
    if all(len(f)==2 for f in scene.fingers):
        opening = dict(drawer=.030,door=.014,oven_door=.014,tray_transport=.024,
                       mobile_bimanual=.024).get(scene.world['task_family'],.04)
        args['fingers'] = [opening]*(scene.spec.arms*2)
    q = k.solve_ik(scene,**args).qpos
    if scene.world['task_family']=='cap' and scene.spec.jaw_width is None:
        q[scene.indices(scene.fingers[0])[[0,8,5]]] = [-.12,.12,.61]
    return q


def check_spawn(scene,q):
    d = scene.data(q)
    for c in d.contact:
        if c.dist < -1e-5:
            names = [scene.model.body(scene.model.geom_bodyid[i]).name for i in c.geom]
            raise ValueError(f'intersecting spawn {names} ({c.dist:.5f} m)')
    # Static obstacles do not generate contacts against other fixed bodies.
    for i,a in enumerate(scene.world['obstacles']):
        for b in scene.world['obstacles'][:i]+scene.world['fixtures']:
            half = b.get('size', [.05,.05,.03])
            if len(half)==3 and np.all(np.abs(np.subtract(a['pos'],b['pos']))<a['size']+half):
                raise ValueError('overlapping fixed geometry')


def compile_scene(spec,embodiment_id,baseline_mode='astra_corrected',resolution=(960,540),seed=0):
    if baseline_mode not in MODES:
        raise ValueError(baseline_mode)
    world = make_world(spec,embodiment_id,resolution)
    def build():
        scene = compose_scene(embodiment_id,world,seed)
        if scene.world.get('closing'):
            scene.home[scene.indices(['payload_joint'])] = scene.world['objects'][0]['travel']
        commands = motion_plan(scene,spec['plan'])
        q = initial(scene,commands[0])
        check_spawn(scene,q)
        return scene,commands,q
    try:
        scene,commands,q = build()
    except ValueError as exc:
        if world['task_family']!='tray_transport' or 'receiver' not in str(exc):
            raise
        # A monocular fit can put the initial tray/hand inside the bin wall.
        # Allocate a separate loading position before initializing MuJoCo.
        # Preserve receiver, goal, dimensions, lift, height and all obstacles.
        tray = world['objects'][0]
        receiver = next(f for f in world['fixtures'] if f['name']=='receiver')
        original = tray['pos'][0]
        tray['pos'][0] = receiver['pos'][0]-receiver['size'][0]-max(.085,tray['size'][0])-.02
        if tray['pos'][0]<.30:
            mount = tray['pos'][0]-.30
            world['base_mounts'] = [[mount,.31,0],[mount,-.31,0]]
            world['proxy_notes'].append('Dual mounts set back to clear loading station.')
        world['proxy_notes'].append(f"Separated loading station from receiver before spawn. "
                                    f"Tray x {original:.4f} to {tray['pos'][0]:.4f} m.")
        scene,commands,q = build()
    if baseline_mode!='astra_corrected':
        commands = baseline(scene,spec,len(commands),baseline_mode=='gaussian_smooth')
    trace = []
    metrics = verify(scene,commands,trace=trace,initial_q=q,settle=1.)
    if scene.world['task_family']=='pick_place':
        d = scene.data(trace[-1][1])
        R = d.body('payload').xmat.reshape(3,3)
        yaw = float(np.rad2deg(np.arctan2(R[1,0],R[0,0])))
        target_yaw = clip(spec['plan']['yaw_deg'],-65,65)
        metrics.update(achieved_yaw_deg=yaw,yaw_error_deg=abs((yaw-target_yaw+180)%360-180),
                       tilt_deg=float(np.rad2deg(np.arccos(np.clip(R[2,2],-1,1)))))
    return scene,commands,metrics,trace
