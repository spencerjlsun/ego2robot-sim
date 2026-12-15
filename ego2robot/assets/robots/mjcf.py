"""Small MJCF linker for these Menagerie models (radians, mesh assets)."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

REFS = 'name class childclass mesh material joint joint1 joint2 body1 body2 tendon site target'.split()


def load(path, prefix='', relative_to=None):
    path = Path(path)
    root = ET.parse(path).getroot()
    directory = path.parent / root.find('compiler').attrib.pop('meshdir', '')
    for mesh in root.findall('asset/mesh'):
        f = directory / mesh.get('file')
        mesh.attrib.setdefault('name', f.stem)
        mesh.set('file', os.path.relpath(f, relative_to) if relative_to else str(f.resolve()))
    for e in root.iter():
        for k in REFS:
            if k in e.attrib:
                e.set(k, prefix + e.get(k))
    for e in root.findall('keyframe'):
        root.remove(e)
    return root


def attach(root, parent, child):
    for tag in ('default', 'asset', 'actuator', 'tendon', 'equality', 'contact', 'sensor'):
        for group in child.findall(tag):
            dest = root.find(tag)
            if dest is None:
                dest = ET.SubElement(root,tag)
            dest.extend(group)
    body = child.find('worldbody/body')
    parent.append(body)
    return body


def save(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='unicode')
