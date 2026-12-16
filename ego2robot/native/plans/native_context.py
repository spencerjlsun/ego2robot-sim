"""Native wrist placement for the source-specific tool and service scenes.

In both robot assets the local site Y axis is the closing axis. Object X is
the intended pinch direction. The site Z axis points from wrist into the
grasp. Positive pitch retreats along the local handle (object minus Y).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .context import body, tube


def _rz(t):
    return Rotation.from_euler('z',t,degrees=True).as_matrix()

def _ry(t):
    return Rotation.from_euler('y',t,degrees=True).as_matrix()

def matrices(f,tilt,splay,roll):
    # Keep the scoop and wrist rigid relative to each other. Tilting about
    # the object's X axis leaves the two finger contacts invariant.
    g=f.g
    if g.get('eid')!='humyn_af7435b8-00240':return None
    from agent.fit import interp
    pitch=interp(g['tilt_keys'],f.X,1)[:,0]
    R=_rz(f.yaws)@_ry(-float(tilt)-pitch)@_rz(roll)@np.diag([1.,-1.,-1.])
    return R[:,None]

def _support(g):
    # The mobile platform parks under the front lip. Place the feet at
    # the rear and sides to clear the wheels and keep the tabletop fixed.
    for fixture in g.get('fixtures',[]):
        p=fixture['parts']
        if not fixture.get('fixed_world') or len(p)!=6:continue
        p[0][2][1]=.594
        p[1][2][1]=.554
        for leg in p[2:]:
            leg[1][1]=.032 if leg[1][1]<0 else .245
            leg[1][0]=np.sign(leg[1][0])*.297

def tune(g,meta):
    e=g['eid']
    if g.get('native_context'):return g
    g.update(native_context=True,splay=0,roll=0)
    if e=='gridai_04-00720':
        g.update(incline=29,reach=.51,lateral=.49,offset=[0,-.192,.1477])
        # Leave room behind the pad faces for the gripper palm.
        g['parts'][4]=tube([0,-.137,.104],[0,-.210,.162],.020,'#78796f')
        g['parts'][6]=tube([0,-.210,.162],[0,-.214,.165],.020,'#c4baa6')
    elif e=='axon_06-00029':
        # Engage a short cylindrical tab at the near end of the free edge.
        # The paper rolls about the tab while the native fingers straddle it.
        g.update(grip_local=[.108,-.169,0],incline=20,offset=[0,-.169,0],size=.016,reach=.639,lateral=.095)
        height=.021
        g['focus_z']+=height
        for label in ('keys','object_keys'):
            for row in g[label]:row[3]+=height
        g['fixtures'][0]['at'][2]+=height
        g['fixtures'][0]['parts'].append(body('box',[-.054,0,-.017], [.107,.299,.032],'#504e48'))
        g['parts'][-1]=tube([.108,-.184,0],[.108,-.141,0],.016,'#777873')
        g['parts'].append(body('box',[.103,-.146,0],[.014,.024,.003],'#95938b'))
        g['notes']+=' The free edge pivots about an end tab pinched by the native fingers.'
    elif e=='v6_whisk_batter':
        g.update(incline=19)
        stem=np.array([0.,-.093,.071]);axis=stem/np.linalg.norm(stem)
        g['parts'][-2]=tube(stem+axis*.010,stem+axis*.056,.021,'#565653')
        g['parts'][-1]=tube(stem+axis*.056,stem+axis*.059,.021,'#dbd9d3')
    elif e=='gridai_02-06750':
        g.update(incline=36,offset=[0,0,.064])
    elif e=='humyn_36258d50-01440':
        g.update(incline=53,reach=.49,lateral=.43)
        _support(g)
    elif e=='gridai_06-02220':
        g.update(incline=56,reach=.764,lateral=.01)
    elif e=='humyn_af7435b8-00240':
        g.update(incline=49,reach=.42,lateral=.36)
        _support(g)
        g['parts'][-4]=tube((0,-.022,0),(0,.031,0),.024,'#949894')
        g['parts'][-3]=tube((0,-.021,.011),(0,.023,.011),.004,'#d9dbd1')
        g['parts'][-1]=tube((0,-.025,0),(0,-.020,0),.024,'#b7b6ae')
    elif e=='galafinger_03-00000':
        g.update(incline=43,reach=.526,lateral=-.304,offset=[0,0,.003],rail=dict(first=364,last=454,axis=[1,0,0]))
        # Inset the cabinet below the rail to leave room for the mobile base.
        cabinet=g['fixtures'][0]['parts']
        for k,span in enumerate(((.316,.206),(.369,.227))):
            cabinet[k][1][1]=.039
            cabinet[k][2][:2]=span
    return g
