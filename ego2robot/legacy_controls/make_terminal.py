"""Square twin-pin connector and channel receiver."""
from stock_fixture import stock_arm, MESH, DT, camera,cream,solid,el
from terminal_task import P,C,Z0,Z1,SIZE,L,PIN,SLOT,PITCH
import numpy as np
import math
GREEN=cream(26,159,100);WHITE=cream(230,233,225);BLUE=cream(50,90,125)
INK=cream(29,42,58); GOLD=cream(231,169,74); METAL=cream(160,175,184)
MODES=['direct','smoothed','corrected']
def model():
    root=stock_arm()
    root.find('compiler').set('meshdir',MESH)
    asset=root.find('asset'); world=root.find('worldbody')
    for item in list(asset):
        if item.get('name') in ['surface','peel']:asset.remove(item)
    for item in list(world):
        if item.tag in ('light',) or item.get('name')=='link0':continue
        world.remove(item)
    root.find('visual/quality').set('shadowsize','2048')
    root.find('option').set('timestep',str(DT))
    camera(world,'wide',(-.195,-1.49,1.175),(.302,.0,.292),31.0)
    camera(world,'detail',(.065,.001,.36),(.480,-.013,.066),23.)
    camera(world,'seat',(.418,-.333,.152),(.480,-.075,.060),18.)
    def box(parent,name,pos,full,color,vis=False,**kwargs):
        return solid(parent,name,pos,np.asarray(full)/2,color,visual=vis,solref=(.003,1),**kwargs)
    def obj(name,p,size,col,vis=False,**kw):return box(world,name,p,size,col,vis,**kw)
    obj('desk',(.320,0,-.022),(.990,1.20,.044),BLUE)
    obj('edges',(.32,0,-.063),(.970,1.19,.040),INK,True)
    obj('backwall',(1.5,0,.40),(.05,4,3),cream(63,82,97),True)
    obj('sidewall',(.1,1.60,.4),(5,.05,3.),cream(62,80,96),True)
    obj('room',(.2,0,-.80),(7,7,.10),cream(52,70,77),True)
    for s in (-1,1):
        obj('foot%d'%s,(.34,.55*s,-.43),(.88,.04,.72),INK,True)
        obj('stripe%d'%s,(.32,.58*s,.0001),(.98,.010,.0002),METAL,True)
    # Staging nest contacts the terminal shoulders. The suspended pins clear the base.
    obj('feeder_base',(*P[:2],.008),(.065,.063,.016),INK)
    for i in [-1,1]:
        obj('feeder_rail%d'%i,(P[0]+.017*i,P[1],.0225),(.011,.040,.013),METAL)
        obj('feeder_mark%d'%i,(P[0]+.027*i,P[1],.0162),(.002,.044,.0004),GOLD,True)
    # White strip. Open square channels formed by contiguous blocks. The two sockets
    # are empty space to a true depth of 12 mm, with 1 mm lateral clearance per side.
    base=Z1-.012
    obj('rack_base',(*C[:2],base/2),(.202,.041,base),WHITE)
    for i in [-1,1]:
        y=C[1]+i*(.0205+SLOT/2)/2
        obj('guide_y%d'%i,(C[0],y,base+.006),(.202,.0205-SLOT/2,.012),WHITE)
        lo=PITCH/2+SLOT/2
        obj('guide_x%d'%i,(C[0]+i*(lo+.101)/2,C[1],base+.006),(.101-lo,SLOT,.012),WHITE)
        obj('cavity%d'%i,(C[0]+i*PITCH/2,C[1],base+.00001),(SLOT,SLOT,.00002),INK,True)
        obj('rack_mount%d'%i,(C[0]+i*.078,C[1],.006),(.042,.096,.012),INK)
        for j in [-1,1]:
            solid(world,'screw%d%d'%(i,j),(C[0]+i*.078,C[1]+j*.036,.012),(.004,.001),METAL,'cylinder',visual=True)
            obj('slot%d%d'%(i,j),(C[0]+i*.078,C[1]+j*.036,.0131),(.004,.001,.0001),INK,True)
        for j in (1,2,3):
            obj('divider%d%d'%(i,j),(C[0]+i*(.040*j-.020),C[1],Z1+.004),(.002,.040,.008),WHITE)
    obj('guide_center',(C[0],C[1],base+.006),(PITCH-SLOT,SLOT,.012),WHITE)
    def detail(parent,p,tag):
        for i in (-1,1):
            center=p+np.array([i*PITCH/2,0,0])
            box(parent,tag+'face'+str(i),center+[0,0,.01315],(.015,.022,.0003),cream(72,187,128),True)
            solid(parent,tag+'socket'+str(i),center+[0,0,.0134],(.0048,.0002),INK,'cylinder',visual=True)
            solid(parent,tag+'head'+str(i),center+[0,0,.0137],(.0037,.0002),METAL,'cylinder',visual=True)
            box(parent,tag+'scoring'+str(i),center+[0,0,.01395],(.005,.001,.0002),INK,True,euler=(0,0,.59))
            box(parent,tag+'port'+str(i),center+[0,-.0121,0],(.007,.0002,.009),INK,True)
        box(parent,tag+'split',p+[-.01605,0,0],(.0001,.022,.002),cream(21,115,83),True)
    for i in [1,2]:
        p=C+np.array([.04*i,0,0]);obj('already%d'%i,p,SIZE,GREEN)
        detail(world,p,'seated%d'%i)
    for i in [-1,-2]:
        for j in (-1,1):
            obj('empty%d%d'%(i,j),(C[0]+.04*i+j*.008,C[1],Z1+.00001),(SLOT,SLOT,.00002),INK,True)
    # Parts staging and empty strips outside the manipulation area represent the workshop.
    obj('stock',(.686,.162,.009),(.162,.224,.018),INK)
    for i in range(3):
        for j in range(5):
            p=np.array([.641+i*.045,.09+j*.036,.031])
            obj('stock%d%d'%(i,j),p,SIZE,GREEN,True);detail(world,p,'aux%d%d'%(i,j))
    for i in range(4):
        obj('spare%d'%i,(.604,-.239-i*.059,.012),(.202,.039,.024),WHITE,True)
        for j in range(6):
            obj('rib%d%d'%(i,j),(.504+j*.04,-.239-i*.059,.029),(.002,.039,.010),WHITE,True)
    body=el(world,'body',name='terminal',pos=P)
    el(body,'freejoint',name='terminal_free')
    box(body,'housing',[0,0,0],SIZE,GREEN,mass=.024,friction=(.80,.004,.001),condim=6)
    for i in [-1,1]:
        tag='pin'+str(i)
        box(body,tag,(i*.008,0,-.013-L/2),(PIN,PIN,L),GOLD,mass=.00065,friction=(.55,.003,.001))
        el(body,'site',name=tag+'_end',pos=(i*.008,0,-.013-L),size='.0002',rgba=(0,0,0,0))
    detail(body,np.zeros(3),'active')
    return root
