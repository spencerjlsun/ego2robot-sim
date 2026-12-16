"""Matched native Franka jaws on dual Panda arms.

The 103 mm hand site is the middle of the opposing pad faces. An approach
rotation around X moves the wrists outward. The final roll chooses which
pair of edges the physical local-Y finger joints can close across.
"""
from copy import deepcopy
import numpy as np
from .dual import IDS

def cup_paths(g,meta):
    from agent.fit import SceneFit
    # Pick each rim on diametrically opposed quadrants. The corresponding radial
    # closure is perpendicular to the wrist's tangential lateral approach.
    angle=24.
    a=np.deg2rad(angle);r=.034
    f=SceneFit(g,meta,np.linspace(g['start'],g['end'],65))
    def pads(rows,sign):
        shifted=[]
        for n,x,y,z,yaw,grip in rows:
            p=f.lift([x,y,z])+[-sign*r*np.cos(a),-sign*r*np.sin(a),-.003]
            u,v=f.project(p)
            shifted.append([n,float(u),float(v),z-.003,yaw,grip])
        return shifted
    left=pads(g['fixtures'][0]['keys'],-1)
    right=pads(g['object_keys'],1)
    right=[g['keys'][0],[182,.812,.238,.157,0,0]]+right[1:7]+g['keys'][-3:]
    g['goals_keys']=[left,right]
    g['keys']=right
    g['yaw_keys_per_arm']=[[[g['start'],angle]],[[g['start'],angle]]]

def tune(g,meta):
    g=deepcopy(g)
    i=IDS.index(g['eid'])
    # mount distance, sagittal approach, lateral approach, jaw roll,
    # physical clearance between pads. Native pad faces lie at joint travel.
    mounts=[
        (.736,4,32,90,.035),   # moulded tabs, short axis of tray
        (.72,0,49,90,.003),   # cup rim
        (.732,8,39,90,.011),  # plaid folds
        (.716,2,36,90,.026),  # formed pocket
        (.65,9,36,90,.012),   # doubled hem
        (.66,0,19,90,.039),   # near armrest, sideways
        (.66,9,0,0,.039),     # long armrests, pitch about pinch axis
        (.66,4,25,0,.019)]    # unlike rails at different heights
    d,t,s,r,w=mounts[i]
    g.update(base_separation=d,incline=t,splay=s,roll=r,size=w,reach=.48)
    if i==1:cup_paths(g,meta)
    if i==3:g['separation']=.084
    if i==5:g.update(grip_yaw=0,reach=.588,lateral=-.045)
    if i==6:
        g.update(reach=.514)
        # Fixed orange support in the full-scene view. Register it at the
        # final base pose after the native mounting correction.
        g['fixtures'][0]['at'][:2]=[.727259,.311581]
    if i==7:
        g['tcp_tolerance_m']=.000045
        g.pop('yaw_keys_per_arm',None)
        g['sizes']=[.019,.016]
    return g

def matrices(f,tilt,splay,roll):
    from agent.fit import rot,DOWN,B
    i=IDS.index(f.g['eid'])
    if i in (3,5):
        # Attach the pinch frame to the *object*, including its visible tilt.
        yaw=f.object()[1]@B.T
        return np.stack([yaw@rot(sign*splay,'x')@rot(-tilt,'y')@rot(roll)@DOWN for sign in [-1,1]],axis=1)
    if i==7:
        # Lower transverse rail is grasped front-to-back. Upper arch is grasped
        # across its local tangent. The two grippers have different rolls.
        left=rot(f.yaws)@rot(-splay,'x')@rot(-tilt,'y')@rot(roll+90)@DOWN
        right=rot(f.yaws-15)@rot(-tilt-12,'y')@rot(roll)@DOWN
        return np.stack([left,right],axis=1)
    return None
