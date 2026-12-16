"""Behavior cloning with measured-state feedback at 25 Hz, physics at 500/800 Hz."""
from bench import *
from time import perf_counter

TASKS=['hoyer_pick-00156','v6_open_drawer','humyn_terminal-00150',
       'hoyer_reorient-01620','humyn_36258d50-01260']
REGIMES=['1x Direct-Mapped Human','1x Astra-Corrected',
         '10x Astra Code-World Digital Cousins','25x Astra Code-World Digital Cousins']
CACHE=RESULTS/'exp5_runs'/'bc'
SEEDS=[19,43,97]
COUNTS=[1,1,10,25]

def draw(eid,seed):
    w=source(eid,'world_spec')
    plan=source(eid)['plan']
    o=(w['objects'] or w['fixtures'])[0]
    if seed is not None:
        rng=np.random.default_rng(seed)
        o['pos'][:2]+=rng.uniform(-.01,.01,2)
        o['pos']=list(o['pos'])
        o['friction'][0]*=rng.uniform(.8,1.2)
        scale=rng.uniform(.96,1.04)
        shift=rng.uniform(-.012,.012,2)
        if o['type']=='socket':
            o['rim_half_width']=.049*scale
            plan['insert_depth_m']=rng.uniform(.009,.014)
        elif o['type']=='drawer':
            if 'size' in o:
                o['size'][1]*=scale
            else:
                o['drawer_half_width']=.17*scale
            o['travel']+=shift[0]
        elif o['type']=='tray':
            o['size'][1]*=scale
            w['base_goal'][:2]+=shift
            w['target']=np.add(o['pos'],[*w['base_goal'][:2],0])
        else:
            o['size'][0]*=scale
            w['target'][:2]+=shift
            w['fixtures'][0]['pos'][:2]=w['target'][:2]
    s=compose_scene(ROWS[eid]['primary_embodiment'],w)
    # Only the reset pose and horizon are shared with the teacher.
    cmds=sc.motion_plan(s,plan)
    q=sc.initial(s,cmds[0])
    sc.check_spawn(s,q)
    if o['type']=='socket':
        goal=np.add(o['pos'],[0,0,.03-plan['insert_depth_m']])
    elif o['type']=='drawer':
        goal=np.add(o['pos'],[-o['travel'],0,0])
    else:
        goal=np.array(w['target'])
    return s,cmds,q,goal

class Interface:
    """Actions are desired pose, gripper and base minus measured state.
    Yaw is relative to the downward tool frame. All teachers use this family.
    """
    def __init__(self,s,n,goal):
        self.s,self.goal,self.n=s,goal,n
        self.arms=s.spec.arms
        self.fi=s.indices(sum(s.fingers,[]))
        self.bi=s.indices(BASE) if s.spec.mobile else []
        self.dex=s.spec.jaw_width is None
        self.pins=s.spec.precision
        self.phase=np.exp(-.5*((np.linspace(0,1,n)[:,None]-np.linspace(0,1,32))/.033)**2)
    def state(self,i,d):
        xyz=pv._pose(self.s,d)
        yaw=np.array([np.arctan2(d.site(k).xmat[3],d.site(k).xmat[0]) for k in self.s.sites])
        fingers=d.qpos[self.fi]
        grip=[] if self.pins else fingers if self.dex else fingers.reshape(-1,2).sum(1)
        base=d.qpos[self.bi]
        pose=np.concatenate([xyz.ravel(),yaw,grip,base])
        obj=d.body('payload').xpos
        obs=np.concatenate([pose,(obj-xyz).ravel(),(self.goal-xyz).ravel(),self.phase[i]])
        return obs,pose
    def label(self,c,pose):
        rot=np.broadcast_to(c['rotations'],(self.arms,3,3))
        yaw=np.arctan2(rot[:,1,0],rot[:,0,0])
        grip=[] if self.pins else c['fingers'] if self.dex else np.broadcast_to(c['jaw'],(self.arms,))
        delta=np.concatenate([np.ravel(c['positions']),yaw,grip,c.get('base',[])])-pose
        sl=slice(3*self.arms,4*self.arms)
        delta[sl]=(delta[sl]+np.pi)%(2*np.pi)-np.pi
        return delta
    def command(self,p):
        a=self.arms
        c=dict(positions=p[:3*a].reshape(a,3),rotations=sc.rz(np.degrees(p[3*a:4*a]))@sc.k.DOWN)
        if not self.pins:
            if self.dex:
                c['fingers']=p[4*a:]
            else:
                c['jaw']=np.clip(p[4*a:5*a],0,.08)
        if self.s.spec.mobile:
            c['base']=p[-3:]
        return c

def train(x,y,seed,monitor=None):
    """Two tanh hidden layers, linear output, minibatch Adam."""
    multiply=np.matmul if monitor is None else monitor.multiply
    rng=np.random.default_rng(seed)
    xm,ym=x.mean(0),y.mean(0)
    xs=np.maximum(x.std(0),.035)
    ys=np.maximum(y.std(0),1e-5)
    x,y=(x-xm)/xs,(y-ym)/ys
    dims=[x.shape[1],64,64,y.shape[1]]
    params=[]
    for a,b in zip(dims,dims[1:]):
        params.extend([rng.normal(0,np.sqrt(2/(a+b)),(a,b)),np.zeros(b)])
    m,v=[np.zeros_like(p) for p in params],[np.zeros_like(p) for p in params]
    for t in range(1,1801):
        ids=rng.integers(len(x),size=min(128,len(x)))
        z=x[ids]
        w,b,u,c,h,e=params
        l=np.tanh(multiply(z,w)+b)
        r=np.tanh(multiply(l,u)+c)
        dy=(multiply(r,h)+e-y[ids])/len(ids)
        dr=(multiply(dy,h.T))*(1-r*r)
        dl=(multiply(dr,u.T))*(1-l*l)
        lr=.003*(.1+.9*(1-t/1800))
        for i,g in enumerate((multiply(z.T,dl),dl.sum(0),multiply(l.T,dr),dr.sum(0),multiply(r.T,dy),dy.sum(0))):
            m[i]=.9*m[i]+.1*g
            v[i]=.999*v[i]+.001*g*g
            params[i]-=lr*m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-8)
            if monitor is not None:
                monitor.optimizer(t,g,m[i],v[i],params[i])
    if not all(np.isfinite(a).all() for a in params):
        raise FloatingPointError('Non-finite policy weights')
    return xm,xs,ym,ys,*params

def dataset(eid):
    folder=CACHE/eid
    path=folder/'demonstrations.npz'
    examples,records=[],[]
    for draw_id in range(-1,501):
        seed=None if draw_id<=0 else 10000+draw_id
        try:
            s,cmds,q,goal=draw(eid,seed)
        except ValueError as exc:
            if seed is None:
                raise
            records.append(dict(draw=draw_id,seed=seed,accepted=False,error=str(exc)))
            continue
        if draw_id<0:
            cmds=sc.baseline(s,source(eid),len(cmds),False)
        io=Interface(s,len(cmds),goal)
        samples=[]
        def teacher(i,d):
            obs,p=io.state(i,d)
            samples.append((obs,io.label(cmds[i],p)))
            return cmds[i]
        metrics=pv.verify(s,cmds,initial_q=q,settle=1.,feedback=teacher)
        accepted=draw_id<0 or (metrics['task_success'] and metrics['ik_success_rate']>=.98
                               and not metrics['self_collision_count'])
        records.append(dict(draw=draw_id,seed=seed,accepted=accepted,metrics=metrics))
        if draw_id==0:
            assert accepted,metrics
        if accepted:
            examples.append(tuple(map(np.stack,zip(*samples))))
        if len(examples)==27:
            break
    assert len(examples)==27
    dump(folder/'training.json',records)
    x,y=map(np.stack,zip(*examples))
    np.savez_compressed(path,x=x,y=y)
    print(eid,'dataset',len(records),flush=True)

def fit(job):
    eid,r,j=job
    folder=CACHE/eid
    path=folder/f'model_{r}_{j}.npz'
    with np.load(folder/'demonstrations.npz') as data:
        start=min(2,r)
        xy=[np.concatenate(data[k][start:start+COUNTS[r]]) for k in ('x','y')]
    weights=train(*xy,SEEDS[j])
    np.savez(path,*weights)

def test(job):
    eid,trial=job
    folder=CACHE/eid
    path=folder/f'test_{trial:02}.json'
    seed=50000+trial
    s,cmds,q,goal=draw(eid,seed)
    io=Interface(s,len(cmds),goal)
    rows=[]
    for r in range(4):
        for j in range(3):
            with np.load(folder/f'model_{r}_{j}.npz') as model:
                xm,xs,ym,ys,w,b,u,c,h,e=[model[k] for k in model.files]
            def policy(i,d):
                obs,p=io.state(i,d)
                l=np.tanh(np.clip((obs-xm)/xs,-4,4)@w+b)
                delta=ym+ys*(np.tanh(l@u+c)@h+e)
                if not np.isfinite(delta).all():
                    raise FloatingPointError('Non-finite action')
                return io.command(p+delta)
            trace=[]
            t0=perf_counter()
            metrics=pv.verify(s,[None]*len(cmds),initial_q=q,settle=1.,feedback=policy,
                              trace=trace,ik_options=dict(max_iter=12))
            d=s.data(trace[-1][1])
            if s.spec.precision:
                err=max(np.linalg.norm(d.site(f'tip{k}').xpos-goal-[x,0,0])
                        for k,x in enumerate((-.018,.018)))
            else:
                err=np.linalg.norm(d.body('payload').xpos-goal)
            rows.append(dict(wall_s=perf_counter()-t0,regime=r,seed=SEEDS[j],test_seed=seed,final_error_m=err,**metrics))
    dump(path,rows)
    return rows

def policies(pool,timings):
    t=perf_counter()
    list(pool.map(dataset,TASKS))
    timings['demonstrations_s']=perf_counter()-t
    t=perf_counter()
    list(pool.map(fit,[(eid,r,j) for eid in TASKS for r in range(4) for j in range(3)]))
    timings['fitting_s']=perf_counter()-t
    t=perf_counter()
    jobs=[(eid,i) for i in range(50) for eid in TASKS]
    results={eid:[] for eid in TASKS}
    for (eid,i),rows in zip(jobs,pool.map(test,jobs)):
        results[eid].extend(rows)
        if i%5==0 and eid==TASKS[-1]:
            print('tested through',i,flush=True)
    timings['closed_loop_s']=perf_counter()-t
    summary=[]
    for eid,data in results.items():
        for r,name in enumerate(REGIMES):
            sample=[m for m in data if m['regime']==r]
            rates=[np.mean([m['task_success'] for m in sample if m['seed']==s]) for s in SEEDS]
            summary.append(dict(episode_id=eid,task_family=ROWS[eid]['task_family'],
                embodiment=ROWS[eid]['primary_embodiment'],regime=name,training_episodes_count=COUNTS[r],
                mean_success_rate=np.mean(rates),std_across_seeds=np.std(rates),
                ik_feasibility=np.mean([m['ik_success_rate'] for m in sample]),
                mean_final_error=np.mean([m['final_error_m'] for m in sample]),rollouts=len(sample)))
    write('exp5_policy',summary)
    return summary
