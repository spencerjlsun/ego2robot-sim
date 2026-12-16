"""Scene-specific tabletop proxies and contact-preserving robot waypoints."""
from dual import *

def mounts(x=.25,y=.58):
    return {'left':dict(translation_xyz=[x,y,0],yaw_deg=-90),'right':dict(translation_xyz=[x,-y,0],yaw_deg=90)}

def crate(world,center,depth=.222,width=.340,height=.090):
    # Decorative lattice with simple solid inner boundary for collision checking.
    body=new_object(world,'basket',center,free=False)
    blue=(110,160,175);rim=(148,188,196)
    l,b=depth/2,width/2
    geometry(body,'basket_floor',(0,0,.003),(l,b,.003),blue)
    for i,(long,short) in enumerate(((l,b),(b,l))):
        def axes(x,y,z):return (x,y,z) if i==0 else (y,x,z)
        for side in [-1,1]:
            tag='basket_%d_%s_'%(i,'m' if side<0 else 'p')
            geometry(body,tag+'wall',axes(side*(long-.003),0,height/2),axes(.003,short,height/2),blue,group=3)
            for j,z in enumerate(np.linspace(.006,height-.005,7)):
                geometry(body,tag+'grid_h'+str(j),axes(side*(long-.003),0,z),axes(.0025,short,.0018),blue,cosmetic=True)
            for j,q in enumerate(np.linspace(-short+.003,short-.003,round(short*145))):
                geometry(body,tag+'grid_v'+str(j),axes(side*(long-.003),q,height/2),axes(.0026,.0016,height/2),blue,cosmetic=True)
            geometry(body,tag+'rim',axes(side*(long-.003),0,height-.003),axes(.004,short,.004),rim,cosmetic=True)

def tray_objects(world,center):
    crate(world,(.57,0,0))
    c=(229,232,221);grip=(240,242,239)
    tray=new_object(world,'tray',center)
    geometry(tray,'bottom',(0,0,.003),(.07,.098,.003),c,mass=.084,solref=(.004,1))
    for s in [-1,1]:
        tag='a' if s>0 else 'b'
        geometry(tray,'long_'+tag,(s*.068,0,.021),(.002,.098,.017),c,mass=.013)
        geometry(tray,'side_'+tag,(0,s*.096,.021),(.066,.002,.017),c,mass=.01)
        geometry(tray,'ear_'+tag,(0,s*.108,.038),(.020,.012,.019),grip,mass=.011)
    # Both payloads are independent, free bodies. The grippers touch only the tray.
    sponge=new_object(world,'sponge',np.add(center,[0,.014,.025]))
    geometry(sponge,'yellow_foam',(0,0,0),(.051,.036,.019),(241,206,54),mass=.032,
             solref=(.005,1),friction=(.9,.001,.0001))
    geometry(sponge,'sponge_base',(0,0,-.016),(.0511,.0361,.0031),(48,120,108),cosmetic=True)
    tube=new_object(world,'tube',np.add(center,[0,-.052,.019]))
    geometry(tube,'tube_barrel',(0,0,0),(.013,.048),(37,159,162),'cylinder',mass=.029,
             euler=(0,math.pi/2,0),friction=(.85,.001,.0002),condim=6,solref=(.004,1))
    for j,dx in enumerate([-.039,.038]):
        geometry(tube,'cap_'+str(j),(dx,0,0),(.0131,.010),(225,233,220),'cylinder',cosmetic=True,euler=(0,math.pi/2,0))
    geometry(tube,'label',(0,0,.0125),(.015,.004,.0005),(230,241,235),cosmetic=True)

def tray_motion():
    def pose(x,z,g=.068,y=.108):return [[x,y,z,-90,g],[x,-y,z,90,g]]
    front=.30;back=.57;grip=.0376
    t=Timeline(*pose(.231,.198,y=.195),start=3200)
    t.go('approach',23,3215,*pose(front,.155))
    t.go('descend',22,3221,*pose(front,.038))
    t.go('grasp',17,3225,*pose(front,.038,grip))
    t.go('lift',25,3232,*pose(front,.184,grip))
    t.go('transfer',40,3243,*pose(back,.184,grip))
    t.go('lower',24,3251,*pose(back,.044,grip))
    t.go('release',17,3257,*pose(back,.044))
    t.go('retreat',26,3265,*pose(back,.182))
    t.go('return',39,3272,*pose(.28,.207,y=.205))
    return t

def cup_objects(w):
    for name,x,y,free in [('cups',.30,-.095,True),('neighbor',.405,.105,False)]:
        body=new_object(w,name,(x,y,.0275),free=free)
        rgb=(208,219,229) if free else (195,208,220)
        geometry(body,name+'_shell',(0,0,0),(.0275,.20),rgb,'cylinder',mass=.110,
                 euler=(-math.pi/2,0,0),friction=(.85,.001,.004),condim=6,solref=(.004,1))
        # Individual lips are visual only. The nested stack is a single free rigid body.
        for i,t in enumerate(np.linspace(-.197,.184,68)):
            geometry(body,f'{name}_rim{i}',(0,t,0),(.028,.00092),(235,241,245),'cylinder',
                     cosmetic=True,euler=(-math.pi/2,0,0))
        geometry(body,name+'_mouth',(0,-.2002,0),(.024,.0003),(124,141,155),'cylinder',
                     cosmetic=True,euler=(-math.pi/2,0,0))
        for j,t in enumerate([-.20,.199]):
            geometry(body,name+'_band'+str(j),(0,t,0),(.0281,.0013),(230,236,241),'cylinder',
                     cosmetic=True,euler=(-math.pi/2,0,0))
def cup_motion():
    def pose(x,y,z,g=.062):
        return [[x,y+.126,z,-90,g],[x,y-.126,z,90,g]]
    a=.30,-.095;b=.485,.105;hold=.0526
    t=Timeline(*pose(.258,-.052,.178),start=2456)
    t.go('approach',16,2460,*pose(*a,.144))
    t.go('descend',22,2468,*pose(*a,.0275))
    t.go('grasp',14,2474,*pose(*a,.0275,hold))
    t.go('lift',22,2485,*pose(*a,.141,hold))
    t.go('transfer',40,2505,*pose(*b,.141,hold))
    t.go('align',24,2518,*pose(*b,.0275,hold))
    t.go('release',14,2527,*pose(*b,.0275))
    t.go('retreat',24,2533,*pose(*b,.163))
    t.go('return',31,2540,*pose(.312,.026,.202))
    return t

def task(k):
    if k==1:return tray_motion(),mounts(),lambda world:tray_objects(world,[.30,0,0]),'obj_tray'
    return cup_motion(),mounts(),cup_objects,'obj_cups'
