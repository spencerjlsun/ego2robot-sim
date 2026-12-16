"""Appearance meshes are zero-mass visual decorations. Existing bodies and qpos are retained."""
import xml.etree.ElementTree as E
from materials import el,paint,scene
from plates import *
import mujoco as mj
def decor(p,t,xyz,size,col,**kwargs):
 return el(p,'geom',type=t,pos=xyz,size=size,group=2,mass=0,contype=0,conaffinity=0,rgba=paint(col),**kwargs)
def tub(a,w):
 # Tapered rounded tray with rolled rim, two pinching lands, textured sponge and label.
 b=w.find("body[@name='obj_tray']")
 for g in b.findall('geom'):
    if not g.get('name').startswith('ear'):g.set('group','4')
    else:g.set('rgba',paint([173,199,195]))
 V=[];F=[];N=48
 for i,(x,y,r,z) in enumerate([(56,84,20,0),(62,90,23,1),(66,94,25,5),(70,98,28,36),(71,99,29,37),(70,98,28,39),(68,96,26,39),(67,95,26,37),(63,91,23,7),(59,87,21,6)]):
    for j in range(N):
        ang=(j//12+(j%12)/11)*np.pi/2
        sx,sy=[(1,1),(-1,1),(-1,-1),(1,-1)][j//12]
        V.append([(sx*(x-r)+r*np.cos(ang))/1000,(sy*(y-r)+r*np.sin(ang))/1000,z/1000])
        if i:
            k=i*N+j;l=i*N+(j+1)%N
            F.extend([[k-N,l-N,k],[k,l-N,l]])
 for x,y,z in [(0,0,0),(0,0,.006)]:
    k=len(V);V.append([x,y,z])
    for j in range(N):
        F.append([k,(j+1)%N,j] if z==0 else [k,9*N+j,9*N+(j+1)%N])
 el(a,'mesh',name='tray_shell',vertex=V,face=F,inertia='shell',smoothnormal='true')
 el(b,'geom',type='mesh',mesh='tray_shell',rgba=paint([179,205,201]),group=2,mass=0,contype=0,conaffinity=0)
 for sign in [-1,1]:
    for i in [-1,1]:
        decor(b,'capsule',[0,sign*.105,.038+i*.016],[.003,.02],[180,209,206],euler=[0,np.pi/2,0])
    for i in range(9):
        decor(b,'box',[(i-4)*.00385,sign*.1202,.037],[.00056,.00025,.011],[130,168,164])
 s=w.find("body[@name='obj_sponge']")
 foam=s.find("geom[@name='yellow_foam']");foam.attrib.pop('rgba');foam.set('material','cellulose')
 el(a,'texture',name='pores',type='2d',file='pores.png')
 el(a,'material',name='cellulose',texture='pores',texrepeat=[1,1],specular=.06,shininess=.3)
 for sign in [-1,1]:
    for x in (-.020,.020):
        decor(b,'capsule',[x,sign*.108,.035],[.011,.010],[178,201,200])
 t=w.find("body[@name='obj_tube']")
 t.find("geom[@name='label']").set('rgba',paint([8,107,76]))
 for x in [-.029,.029]:
    decor(t,'cylinder',[x,0,0],[.01325,.0008],[34,115,104],euler=[0,np.pi/2,0])
 for j in range(7):
    decor(t,'box',[.001+j*.002,0,.01315],[.00047,.005,.00022],[213,222,199])
 decor(t,'box',[-.008,0,.01315],[.005,.003,.00031],[181,45,40])
 decor(t,'box',[-.008,0,.01358],[.002,.0018,.00021],[241,202,75])
def cup(a,w):
 el(a,'material',name='milk',specular=.73,shininess=.37,rgba=paint([187,203,205]))
 for n in ['cups','neighbor']:
    b=w.find("body[@name='obj_"+n+"']")
    for g in b.findall('geom'):
        name=g.get('name')
        if 'shell' in name:
            g.attrib.pop('rgba');g.set('material','milk');g.set('size','0.0262 0.179');g.set('pos','0 -.007 0')
        elif 'band' in name or 'mouth' in name:g.set('group','4')
        elif 'rim' in name:
            g.set('size','.02765 .00068')
            g.set('rgba',paint([212,225,226]))
            if float(g.get('pos').split()[1])>.171:g.set('group','4')
    # Nested sleeves, recessed mouth and a rounded lip at the last cup.
    for j in range(14):
        decor(b,'cylinder',[0,.172+.002*j,0],[.0253-.0006*j,.00118],[198,208,213],euler=[np.pi/2,0,0])
    for j in range(6):
        decor(b,'cylinder',[0,-.187-.002*j,0],[.0257+.00016*j,.0012],[167,182,186],euler=[np.pi/2,0,0])
    for j in range(5):
        decor(b,'cylinder',[0,-.198-.0004*j,0],[.026-.0025*j,.00023],np.array([174,189,190])-j*13,euler=[np.pi/2,0,0])
    decor(b,'cylinder',[0,-.1981,0],[.028,.00025],[222,237,239],euler=[np.pi/2,0,0])
def polish(a,w):
 h=w.find(".//body[@name='hand']")
 for g in h.findall('.//geom'):
    n=g.get('name','')
    if n=='tool_stem':g.set('size','.0028 .031')
    if n=='tool_shank':g.set('rgba',paint([19,94,184]))
    if n=='tool_band':g.set('rgba',paint([199,213,220]))
    if n=='ball':g.set('rgba',paint([201,153,101]))
 for j in range(8):
    decor(h,'cylinder',[0,0,.154+.00132*j],[.0143,.00037],[90,102,111])
 for j in range(16):
    theta=np.pi*j/8
    decor(h,'box',[.014*np.cos(theta),.014*np.sin(theta),.163],[.00056,.0009,.0029],[196,203,217],euler=[0,0,theta])
 for j in [-1,1]:
    for k in [-1,1]:
        for i in range(2):
            x=.485+.084*k
            for y in [j*.09,j*.238+.0795*(2*i-1)]:
                decor(w,'cylinder',[x,y,.1332],[.009,.0012],[100,114,121])
                decor(w,'cylinder',[x,y,.1345],[.005,.00025],[34,39,44])
                decor(w,'box',[x,y,.13485],[.0032,.0008,.0002],[96,104,107],euler=[0,0,j*k])
    for k in range(6):
        decor(w,'cylinder',[.485,j*.238,.13235+k*.00006],[.063-k*.0021,.00003],np.array([121,129,131])-k*16)
def build(case):
 if case=='tallcap':return scene(True)
 p=dict(tray=DUAL/'01',bundles=DUAL/'02',polish=POL)[case]
 t=E.parse(p/'scene.xml').getroot();a=t.find('asset');w=t.find('worldbody')
 t.find('compiler').set('meshdir',str(OUT/'expansion/panda/model/assets'))
 for l in list(a.findall('texture')):
    if l.get('type')=='skybox':a.remove(l)
 dict(tray=tub,bundles=cup,polish=polish)[case](a,w)
 for b in w.findall('.//body'):
    if b.get('name','').endswith('hand'):
        for s in [-1,1]:
            decor(b,'box',[s*.0198,0,.04],[.00072,.067,.014],[62,72,79])
            decor(b,'box',[s*.0206,0,.04],[.00033,.065,.012],[170,183,194])
            for u in [-1,1]:
                for v in [-1,1]:
                    decor(b,'cylinder',[s*.021,u*.06,.04+v*.008],[.0022,.00032],[39,47,53],euler=[0,np.pi/2,0])
 files={}
 if case=='tray':
    rng=np.random.default_rng(44)
    # Cellulose pores are fixed in mesh coordinates.
    pores=rng.normal(0,15,(224,224));pores[rng.random(pores.shape)>.936]-=76.
    tex=np.uint8(np.clip(np.array([53,182,208])+pores[...,None],0,255))
    files['pores.png']=cv.imencode('.png',tex)[1].tobytes()
 return mj.MjModel.from_xml_string(E.tostring(t,encoding='unicode'),assets=files)
