"""Install, link and compile assets. --require-upstream disallows offline substitutions."""
from pathlib import Path
import argparse
import json
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import mujoco as mj
from mjcf import load, attach, save

HERE = Path(__file__).resolve().parent
URL = 'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/'
SOURCES = {'universal_robots_ur5e':'ur5e.xml','robotiq_2f85':'2f85.xml','wonik_allegro':'right_hand.xml'}
OFFLINE = {'universal_robots_ur5e':'robosuite 1.4 UR5e OBJ',
           'robotiq_2f85':'robosuite 1.4 STL + fitted pads',
           'wonik_allegro':'rounded proxies derived from Menagerie collision shapes'}


def install(name, xml, strict):
    dest = HERE/name
    marker = dest/'.upstream'
    if marker.exists():
        return 'Menagerie'
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            d = Path(tmp)
            def get(file):
                path = d/file
                path.parent.mkdir(parents=True,exist_ok=True)
                with urllib.request.urlopen(URL+name+'/'+file,timeout=15) as stream:
                    path.write_bytes(stream.read())
            get(xml)
            get('LICENSE')
            root = ET.parse(d/xml)
            for mesh in root.findall('asset/mesh'):
                f = Path(mesh.get('file'))
                if f.name != str(f) or f.suffix not in ('.stl','.obj'):
                    raise ValueError(f)
                get('assets/'+f.name)
            mj.MjModel.from_xml_path(str(d/xml))
            shutil.copytree(d,dest,dirs_exist_ok=True)
            marker.write_text(URL+name+'/\n')
        return 'Menagerie'
    except OSError as e:
        if strict:
            raise
        print(f'{name}: download unavailable ({e}), using {OFFLINE[name]}')
        shutil.copyfile(dest/(xml+'.source'),dest/xml)
        return OFFLINE[name]


def link(arm, hand, filename):
    root = load(HERE/arm, relative_to=HERE)
    tool = load(HERE/hand, 'tool_', HERE)
    root.set('model',Path(filename).stem)
    root.find('option').attrib.update(cone='elliptic',impratio='10')
    wrist = root.find(".//body[@name='link7']")
    if filename == 'panda_allegro.xml':
        wrist.remove(wrist.find("body[@name='hand']"))
        for tag in ('tendon','equality'):
            root.remove(root.find(tag))
        acts = root.find('actuator')
        acts.remove(acts.find("general[@tendon]"))
        palm = attach(root,wrist,tool)
        palm.attrib.update(pos='0 0 .202',quat='.9238795 0 0 -.3826834')
        ET.SubElement(palm,'site',name='eef',pos='.055 0 .083',group='4')
    else:
        if wrist is None:
            wrist = root.find(".//body[@name='wrist_3_link']")
        site = wrist.find('site')
        mount = ET.SubElement(wrist,'body',name='flange',pos=site.get('pos'),
                              quat=site.get('quat','1 0 0 0'))
        body = attach(root,mount,tool)
        pinch = body.find(".//site[@name='tool_pinch']")
        if pinch is None:
            act = load(HERE/'panda/panda.xml','tool_').find("actuator/general[@tendon]")
            root.find('actuator').append(act)
            ET.SubElement(body,'site',name='eef',pos='0 0 .103',group='4')
        else:
            pinch.set('name','eef')
    save(root,HERE/filename)


def main(strict=False):
    provenance = {k:install(k,v,strict) for k,v in SOURCES.items()}
    (HERE/'provenance.json').write_text(json.dumps(dict(source=URL,meshes=provenance),indent=2)+'\n')
    link('iiwa14/iiwa14.xml','iiwa14/panda_hand_source.xml','iiwa_panda.xml')
    link('universal_robots_ur5e/ur5e.xml','robotiq_2f85/2f85.xml','ur5e_2f85.xml')
    link('panda/panda.xml','wonik_allegro/right_hand.xml','panda_allegro.xml')
    from ridgeback.platform_model import tree
    save(tree(),HERE/'ridgeback/ridgeback.xml')
    for path in sorted(HERE.rglob('*.xml')):
        model = mj.MjModel.from_xml_path(str(path))
        mj.mj_step(model,mj.MjData(model))
        print(path.relative_to(HERE),model.nq,model.nmesh)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-upstream',action='store_true')
    main(parser.parse_args().require_upstream)
