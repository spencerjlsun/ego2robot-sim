"""Rigid tray grasp targets from paired registered walls or the outer annulus.

The Panda sites, links, collision shapes and finger joints are never changed.
All grasp offsets and distances are in metres, in the moving tray frame.
"""
import math
import colorsys
import numpy as np
from scipy.spatial.transform import Rotation

# The Panda finger stem is 58.4 mm from the hand and the native TCP is at
# 103 mm. The inner lower pad boxes span z = 2.4 to 8.4 mm from the TCP.
TIP=.0084
PATCH=.00325
GAP=.00022
PAD_HALF_WIDTH=.0085

def _box_walls(g):
    left,right=[],[]
    for i,a in enumerate(g['parts']):
        if a[0]!='box':continue
        r=np.asarray(a[4] if len(a)>4 and a[4] is not None else [0.,0.,0.])
        if np.max(abs(r[[0,2]]))>1.e-4 or abs(r[1])>25:continue
        x,y,z=map(float,a[1])
        w,b,h=map(float,a[2])
        if abs(x)<.038 or w>.050 or b<max(.044,w*3.) or h<.004:continue
        beta=float(np.sign(x)*r[1])
        tilt=math.radians(beta)
        edge=abs(x)+.5*h*math.sin(tilt)
        record=dict(index=i,r=abs(x),y=y,lo=edge-w/2,hi=edge+w/2,
                    half=b/2,top=z+h/2*math.cos(tilt),bottom=z-h/2*math.cos(tilt),tilt_deg=beta)
        (left if x<0 else right).append(record)
    if not left or not right:return None
    def score(x):
        # Prefer the upper lip at either extreme of the same tray.
        return (x['top'],x['half'],x['hi'])
    pair=[max([a for a in group if a['hi']>=max(b['hi'] for b in group)-.008],key=score)
          for group in (left,right)]
    ylo=max(a['y']-a['half'] for a in pair)+.015
    yhi=min(a['y']+a['half'] for a in pair)-.015
    if ylo>yhi:return None
    for wall in pair:
        wall['y']=float(np.clip(0.,ylo,yhi))
    # Molded compartments may rise nearly to the tray rim. Limit penetration
    # of the inner finger by the highest surface under its contact patch.
    for side,wall in zip((-1,1),pair):
        for j,part in enumerate(g['parts']):
            if j==wall['index'] or part[0]!='box':continue
            x,y,z=part[1];w,b,h=part[2]
            if abs(y-wall['y'])>b/2+.010:continue
            gap=wall['lo']-side*x-w/2
            depth=wall['top']-z-h/2
            # A nested stack can have a solid lid flush with the upper rim.
            if w>=1.5*wall['lo'] and b>=1.5*wall['half'] and -.003<=gap<=.010 and abs(depth)<.001:
                wall['flush_plate']=j
            if -.0001<=gap<=.013 and .001<=depth<TIP-PATCH+.0006:
                wall['accessible_depth']=min(wall.get('accessible_depth',.010),float(depth))
    return pair

def _ring_walls(g):
    bands=[]
    for i,a in enumerate(g['parts']):
        if a[0]!='ring' or min(a[2][:2])<.12:continue
        if len(a)>4 and a[4] is not None and np.max(abs(np.array(a[4])))>1.e-4:continue
        x,y,z=map(float,a[1])
        r,b,h=np.asarray(a[2],float)/2.
        t=float((a[5] if len(a)>5 else None) or .002)
        bands.append(dict(index=i,x=x,y=y,lo=r-t,hi=r,top=z+h,bottom=z-h,ry=b))
    if not bands:return None
    outside=max(bands,key=lambda a:a['hi'])
    bands=[a for a in bands if abs(a['x']-outside['x'])<.003 and abs(a['y']-outside['y'])<.003
           and a['hi']>=outside['lo'] and a['top']>=outside['top']-.001]
    inner=min(bands,key=lambda a:a['lo'])
    base=max((p[1][2]+p[2][2]/2 for p in g['parts'] if p[0] in ('cyl','cylinder') and
              p[2][0]/2>inner['lo']-.008 and p[2][0]/2<=outside['hi']+.002),default=outside['bottom'])
    if base>=outside['top']-.0002:return None
    # Account for the polygonal inner edge across the two lower pad corners.
    inset=(inner['lo']/inner['ry'])*math.tan(math.pi/48)*.0085
    return [dict(index=outside['index'],lo=inner['lo']-inset+s*outside['x'],
                 hi=outside['hi']+s*outside['x'],top=outside['top'],bottom=base,
                 y=outside['y'],rim_width=outside['hi']-inner['lo']) for s in (-1,1)]

def _merge_loads(g,walls):
    """Keep embedded cargo on the moving tray if a second annotation repeats it.

    Match chromatic components inside the rim by hue and physical scale.
    Plain walls and low-chroma supports cannot trigger a match. Preserve any
    genuinely separate secondary object, such as a glass on an empty platter.
    """
    if not g.get('fixtures'):return
    half=min(w['lo'] for w in walls)
    def feature(part):
        rgb=np.asarray(list(bytes.fromhex(part[3].lstrip('#')[:6])),float)/255.
        if np.ptp(rgb)<.155:return None
        return colorsys.rgb_to_hsv(*rgb)[0],max(part[2])
    cargo=[]
    for j,p in enumerate(g['parts']):
        if abs(p[1][0])>=half or max(p[2])>=2.*half:continue
        if (v:=feature(p)) is not None:cargo.append((j,*v))
    if not cargo:return
    def match(item):
        colors=[v for part in item['parts'] if (v:=feature(part)) is not None]
        pairs=[]
        for h,d in colors:
            candidates=[(min(abs(h-a),1.-abs(h-a)),j) for j,a,b in cargo
                        if .28<=d/b<=3.5]
            if candidates and min(candidates)[0]<.06:pairs.append(min(candidates)[1])
        return sorted(set(pairs))
    retained=[]
    for item in g['fixtures']:
        name=item.get('name','').lower()
        if not item.get('secondary') or 'secondary_contact' in g:
            retained.append(item)
            continue
        ids=match(item)
        load=any(w in name for w in ('sponge','tube','bottle','block','carried','contents','payload'))
        if len(ids)>=2 or (ids and load):
            g.setdefault('coalesced_loads',[]).append(dict(name=item['name'],
                    primary_part_ids=ids,rule='Embedded cargo takes precedence over a matching secondary track'))
        else:retained.append(item)
    g['fixtures']=retained

def adjust(g,raw=None,review=None):
    """Attach a contact model only to a rigid dual-arm tray with measurable sides."""
    if g.get('robot') not in ('dual_panda','mobile_bimanual'):return g
    label=' '.join(str(v) for v in (g.get('subject',''),g.get('title',''),
                    ((raw or {}).get('request') or {}).get('label',''))).lower()
    if not any(k in label for k in ('tray','platter','托盘','餐盘')):return g
    walls=_ring_walls(g) or _box_walls(g)
    if not walls:return g
    _merge_loads(g,walls)
    halfspan=np.mean([(a['hi']+a['lo'])*.5 for a in walls])
    angle=float(np.clip(np.rad2deg(np.arctan2(.111-halfspan,.084)),0.,35.))
    angle=max(angle,max(a.get('tilt_deg',0.) for a in walls))
    # No inside clearance for one jaw. Press the two hands against opposite
    # outer walls with both finger pads aligned along each wall.
    brace=all('flush_plate' in a and abs(a.get('tilt_deg',0.))<.01 for a in walls)
    if brace:angle=0.
    anchors=[];jaws=[]
    for side,a in zip((-1,1),walls):
        if brace:
            anchors.append([float(side*(a['hi']+PAD_HALF_WIDTH+GAP)),float(a['y']),float(a['top']-.004)])
            jaws.append(min(.024,a['half']*.5))
            continue
        beta=math.radians(a.get('tilt_deg',0.))
        relative=math.radians(angle)-beta
        c,s=math.cos(relative),math.sin(relative)
        thickness=a['hi']-a['lo']
        patch=max(PATCH,TIP-a.get('accessible_depth',.010)+.0006)
        gap=(thickness+2*GAP+(TIP-patch)*s)/c
        if not .001<gap<=.079:return g
        offset=(TIP+patch)*s/2
        length=(a['top']-a['bottom'])/math.cos(beta)
        over=max(patch*c-gap*s/2,-length+TIP*c+gap*s/2+.0002)
        if over-TIP*c+gap*s/2>=0:return g
        radius=(a['hi']+a['lo'])/2 + offset*math.cos(beta)+over*math.sin(beta)
        height=a['top']-offset*math.sin(beta)+over*math.cos(beta)
        anchors.append([float(side*radius),float(a['y']),float(height)])
        jaws.append(float(gap))
    g['rim_plan']=dict(walls=walls,grip_points=anchors,grip_widths=jaws,outward_deg=angle,
                       source='Measured walls of registered primary tray')
    if brace:g['rim_plan']['strategy']='opposed_outer_walls'
    g['native_module']='plans.rim'
    g['tcp_tolerance_m']=.00010
    # Leave room for a forearm to pass behind its hand on a deep yaw turn.
    turn=np.unwrap(np.deg2rad(np.asarray(g.get('object_keys',g['keys']))[:,4]))
    if np.ptp(turn)>math.pi/2:g['reach']=.50
    g['incline']=0.
    g['splay']=0.
    return g

def _assign(f,R,points,closure):
    """After a half-turn and release, approach the opposite symmetric rim.

    Rotate the ordering of the *grasp sites* only. The registered orientation
    and all component poses of the tray, including its contents, are retained.
    """
    if not np.allclose(points[0],points[1]*[-1,-1,1],atol=1.e-6):return R
    theta=np.unwrap(np.arctan2(R[:,0,0],-R[:,1,0]))-np.deg2rad(f.azimuth)
    if np.max(abs(theta))<np.pi/2:return R
    closed=closure>.68
    ix=np.flatnonzero(np.diff(np.r_[False,closed,False].astype(int))).reshape(-1,2)
    turn=np.zeros(len(theta))
    previous=None
    for first,last in ix:
        branch=round(np.median(theta[first:last])/np.pi)*np.pi
        if previous is None:turn[:first]=branch
        else:
            t=(f.X[previous:first]-f.X[previous])/(f.X[first]-f.X[previous])
            u=t*t*(3.-2.*t)
            # Interpolate the unoccupied wrist direction between dockings.
            a=theta[previous]-turn[previous]
            b=theta[first]-branch
            turn[previous:first]=theta[previous:first]-(a+u*(b-a))
        turn[first:]=branch
        previous=last-1
    return R@Rotation.from_euler('z',-turn).as_matrix()

def apply(f):
    """Call immediately before SceneFit assigns its native TCP arrays and finger widths."""
    plan=f.g.get('rim_plan')
    if not plan:return
    p,R=f.object()
    # Keep filtering in the source timeline so dense re-timing can lower speed.
    from agent.fit import interp
    from scipy.ndimage import gaussian_filter1d
    x=np.arange(f.g['start'],f.g['end']+1)
    cues=f.g.get('grip_keys')
    if cues is not None:
        level=np.array([interp(k,x)[:,0] for k in cues]).min(axis=0)
    else:level=interp(f.g['keys'],x)[:,4]
    filtered=gaussian_filter1d(level,max(1.,f.meta['fps']*.085),mode='nearest')
    intent=np.interp(f.X,x,filtered)
    active=np.tile(np.clip((intent-.08)/.86,0.,1.)[:,None],(1,2))
    f.closures=active**3*(10.+active*(-15.+6.*active))
    f.grip=f.closures.min(axis=1)
    released=1.-f.closures
    points=np.asarray(plan['grip_points'])
    R=_assign(f,R,points,intent)
    f.goals=p[:,None]+points@R.transpose(0,2,1)
    if plan.get('strategy')=='opposed_outer_walls':
        f.goals+=R[:,:,0][:,None,:]*np.array([-1,1])[None,:,None]*.018*released[:,:,None]
    f.goals[:,:,2]+=np.minimum(.043,f.g.get('approach_m',.043))*released**2
    f.goals[:,:,2]=np.maximum(f.floor+.0108,f.goals[:,:,2])
    widths=np.asarray(plan['grip_widths'])
    f.jaws=widths+np.minimum(.018,.08-widths)*released
    f.native=f.goals
    f.rim_R=R

def matrices(f,tau,splay,roll):
    if 'rim_plan' not in f.g:return None
    alpha=f.g['rim_plan']['outward_deg']
    rot=lambda axis,a:Rotation.from_euler(axis,a,degrees=True).as_matrix()
    yaw=0. if f.g['rim_plan'].get('strategy')=='opposed_outer_walls' else 90.
    axes=np.stack([rot('z',yaw)@rot('x',sign*alpha)@np.diag([1.,-1.,-1.])@rot('z',roll)
                  for sign in (-1.,1.)])
    return f.rim_R[:,None]@axes
