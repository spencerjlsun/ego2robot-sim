"""Reconstruct the original control apparatus from source annotations and registered meshes."""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from datetime import datetime,timezone
from time import perf_counter
import xml.etree.ElementTree as ET
import mujoco as mj
from stock_fixture import ROOT,ROBOT
from dual_control import write
import make_cap,make_terminal,make_packing

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    t=perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    inputs=['cap/anchors.json','terminal/anchors.json','packing/events.json']
    hashes=json.loads((ROOT/'panda_mesh_sha256.json').read_text())
    for n,h in hashes.items():assert digest(ROBOT/'assets'/n)==h,n
    for name,tree in [('cap',make_cap.scene()),('terminal',make_terminal.model())]:
        path=ROOT/name/'scene.xml'
        ET.indent(tree)
        ET.ElementTree(tree).write(path,encoding='unicode')
        model=mj.MjModel.from_xml_path(str(path))
        print(name,model.nq,model.opt.timestep,flush=True)
    stats=make_packing.build()
    out=ROOT.parent/'results';out.mkdir(exist_ok=True)
    products=['cap/scene.xml','terminal/scene.xml','packing/scene.xml','packing/motion.json','packing/operations.json']
    write(out/'legacy_controls_generation.json',dict(
        inputs={f:digest(ROOT/f) for f in inputs},products={f:digest(ROOT/f) for f in products},
        panda_xml=digest(ROBOT/'panda.xml'),meshes=len(hashes),
        start_utc=start,end_utc=datetime.now(timezone.utc).isoformat(),wall_s=perf_counter()-t,
        api_usd=0,tokens=0,**stats))
if __name__=='__main__':main()
