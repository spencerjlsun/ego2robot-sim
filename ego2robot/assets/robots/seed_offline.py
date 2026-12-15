"""One-time construction of the packaged offline mesh set from robosuite 1.4."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import trimesh as tm
import numpy as np


def seed(local):
    here = Path(__file__).resolve().parent
    ur, rq, al = [here / p / "assets" for p in
                  ("universal_robots_ur5e", "robotiq_2f85", "wonik_allegro")]
    for d in ur, rq, al:
        d.mkdir(exist_ok=False)
    root = ET.parse(ur.parent / "ur5e.xml.source")
    for f in (local / "robots/ur5e/obj_meshes").glob("*_vis/*.obj"):
        lines = f.read_text().splitlines()
        mat = next(x.split()[1].split('.')[0].lower().replace("grey","gray") for x in lines if x.startswith('usemtl'))
        prefix = f.name.split('_vis')[0]
        mesh = next(g.get('mesh') for g in root.findall(f".//geom[@material='{mat}']")
                    if g.get('mesh','').startswith(prefix))
        (ur / (mesh+'.obj')).write_text('\n'.join(x for x in lines if not x.startswith(('mtllib','usemtl')))+'\n')

    def rounded(size, pos):
        box = tm.creation.box(extents=size)
        r = min(size)*.16
        ball = tm.creation.icosphere(subdivisions=2, radius=r)
        cloud = np.concatenate([v + ball.vertices for v in box.vertices - np.sign(box.vertices)*r])
        return tm.convex.convex_hull(cloud).apply_translation(pos)

    src = local / 'grippers/meshes/robotiq_85_gripper'
    for name, part in zip(['driver','coupler','spring_link','follower'],
                          ['outer_knuckle','outer_finger','inner_knuckle','inner_finger']):
        tm.load(src / f'robotiq_arg2f_85_{part}_vis.stl').export(rq / (name+'.stl'))
    tm.load(src/'robotiq_gripper_coupling_vis.stl').export(rq/'base_mount.stl')
    tm.load(src/'robotiq_arg2f_base_link.stl').apply_scale(1000).export(rq/'base.stl')
    rounded([22,4,37.5],[0,-.6,18.75]).export(rq/'pad.stl')
    rounded([22,4,37.5],[0,-4.6,18.75]).export(rq/'silicone_pad.stl')

    root = ET.parse(al.parent / 'right_hand.xml.source')
    for body in root.findall('.//body'):
        vis, col = body.findall('geom')[:2]
        v = root.find(f".//default[@class='{vis.get('class')}']/geom")
        c = root.find(f".//default[@class='{col.get('class')}']/geom")
        file = al / (vis.get('mesh', v.get('mesh'))+'.stl')
        size, pos = [np.fromstring(c.get(k),sep=' ') for k in ('size','pos')]
        if len(size)==2:
            pos -= np.fromstring(v.get('pos'),sep=' ')
            part = tm.creation.capsule(radius=size[0],height=2*size[1]).apply_translation(pos)
        else:
            part = rounded(2*size, pos)
        part.export(file)


if __name__ == '__main__':
    seed(Path(sys.argv[1]))
