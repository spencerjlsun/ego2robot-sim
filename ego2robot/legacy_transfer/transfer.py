# Replay and audit both archived SmartDeer transfer annotations offline.
import argparse,csv,json,sys,subprocess,tempfile
from pathlib import Path
def summarize(src,dst):
 a=json.loads((src/'summary.json').read_text())
 rows=list(csv.DictReader((src/'episodes.csv').open()))
 passed=[r for r in rows if r['simulation_passed']=='True']
 assert len(rows)==a['total']==2 and len(passed)==a['passed']
 for r in rows:
  review=json.loads((src/r['episode']/'review.json').read_text())
  assert review['gate_reproduced']
  if r in passed:
   assert review['maximum_fk_error_m']<1e-6 and abs(float(r['angle_deg'])-review['rotation_from_free_body_states_deg'])<.0001
  else:assert r['gate']=='manual_review_no_replay'
 out={k:a[k]for k in ['total','passed','eligible','manual_review']}
 out.update(wall_s=sum(float(r[k])for r in rows for k in ('cold_local_process_wall_s','independent_readback_wall_s')),frames=sum(int(x['robot_frames'])for x in passed),angle_deg=float(passed[0]['angle_deg']),confidences=[float(r['detached_confidence']) for r in rows],tokens=0,usd=0)
 (dst/'legacy_transfer.json').write_text(json.dumps(out,indent=2))
 (dst/'legacy_transfer.csv').write_bytes((src/'episodes.csv').read_bytes())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    root=Path(tempfile.mkdtemp(prefix='frozen_cap_',dir=args.out)).resolve()/'run'
    script=Path(__file__).resolve().with_name('run_once.py')
    subprocess.run([sys.executable,'-B',str(script),'--out',str(root)],check=True)
    summarize(root,args.out)
    print('Detailed replay',root)
