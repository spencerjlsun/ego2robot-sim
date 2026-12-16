"""Retarget eight station sequences to unmodified parallel jaws.

All displacements below are from the tracked workpoint to the measured pinch
section of the visible part. They do not change the arm or the fingertip site.
"""
from copy import deepcopy
from .station import rotseg,box,fix


def tune(g,meta):
    g=deepcopy(g)
    e=g['eid']
    if e in ['galafinger_00-00630','humyn_terminal-00150','humyn_54d4c08f-00000','axon_04-00090']:
        g['robot']='precision_panda'
    # Keep closing direction across the handle. Move rearward on long items to
    # stop the remaining tool tail occupying the same space as the palm.
    if e=='v6_open_drawer':
        g.update(incline=1,reach=.804,lateral=.273,rail=dict(first=18,last=66,axis=[0,-1,0]))
        # In the narrow drawer, open only 5 mm per jaw while the pads are
        # below the tray walls. Open fully once both fingers clear the lip.
        g['grip_keys']=[[[k[0],k[5]] for k in g['keys'] if k[0]<=165]+[[171,.72],[176,.72],[180,0.]]]
        g['parts'][1][1][1]=.014
        g['parts'][3][2][2]=.014
        g['notes']+=' The jaws release inside the tray, then fully open above its side walls.'
    elif e=='humyn_27c96099-01170':
        g.update(incline=49,offset=rotseg(.115,65),size=.022)
    elif e=='axon_05-00090':
        g.update(incline=42,offset=rotseg(.165,65),size=.059)
    elif e=='humyn_0fb53bfd-01050':
        g.update(incline=63,reach=.556,lateral=.212)
    elif e=='galafinger_00-00630':
        g.update(incline=57,offset=rotseg(.116,74),size=.018)
    elif e=='humyn_terminal-00150':
        g.update(incline=-38,reach=.254,lateral=-.197,offset=[0,0,.005])
        # Expose both sides above the thin carrier. The last few millimetres
        # of seating are below the contact band of the native finger pads.
        rack,second=g['fixtures'][:2]
        rack['at'][2]=.005
        rack['parts'][0][1][2]=-.001
        rack['parts'][0][2][2]=.004
        rack['parts'][1][1][2]=-.002
        for web in rack['parts'][2:10]:
            web[1][2]=0.
            web[2][2]=.003
        sections=[g['parts'],second['parts']]+[rack['parts'][i:i+6] for i in range(10,34,6)]
        for j,section in enumerate(sections):
            seated=j>=2
            for n,element in enumerate(section):
                if not n:element[2][2]=.018
                else:element[1][2]+=.00325
                if seated:element[1][2]+=.0055
        # Space the second insert across the visible stock so the first open
        # jaw can descend without enveloping a neighbouring loose block.
        for path in (g['keys'],second['keys']):
            for key in path:
                if abs(key[1]*960-455)<.01 and abs(key[2]*540-110)<.01:
                    key[1:3]=[525/960,103/540]
                elif key[0]==69:key[1]=506/960
        second['at'][:2]=[525/960,103/540]
        for item in (g['object_keys'][0],second['keys'][0]):
            g['fixtures'].append(fix(item[1],item[2],.001,item[4],[box((0,0,0),(.014,.014,.002),'#274669')],True))
        # Raise clear of the installed row before returning to the stock.
        g['keys'][-1]=[105,427/960,111/540,.062,11,0]
        g['notes']+=' The pads close on the exposed upper sidewalls above the carrier.'
    elif e=='humyn_54d4c08f-00000':
        g.update(incline=55,offset=[.047,-.122,.0896],size=.056)
    elif e=='axon_04-00090':
        g.update(incline=39,reach=.795,lateral=.133,roll=180,offset=rotseg(.119,62),size=.013)
    return g
