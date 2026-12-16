"""Package the native transfer stills and motion checks for the interactive page."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image
from study import check_public


def build(results, docs):
    data = docs/'data'
    data.mkdir(parents=True, exist_ok=True)
    dest = docs/'media/transfer'
    dest.mkdir(parents=True, exist_ok=True)
    source = results/'exp2_native_transfer.csv'
    summary = json.loads((results/'exp2_native_summary.json').read_text())
    check_public(source.read_text())
    with source.open()as stream:
        rows = list(csv.DictReader(stream))
    assert len(set((r['episode_id'],r['target_embodiment']) for r in rows)) == len(rows)
    assert len(rows)==summary['all_pairs']['n']
    digests={eid:hashlib.sha256((results/'native/episodes'/eid/'replay.npz').read_bytes()).hexdigest()for eid in summary['cohort']}
    assert all(digests[row['episode_id']]==row['replay_sha256']for row in rows)
    references = {}
    exported=set()
    for row in rows:
        eid, target = row['episode_id'], row['target_embodiment']
        if row['reference']=='True':
            references[eid]=target
        for key in ['motion_check','reference']:
            row[key]=row[key]=='True'
        for key in ['ik_rate','max_linear_m_s','ik_error_mm','max_angular_rad_s','max_arm_joint_rad_s']:
            row[key]=float(row[key])
        for key in ['still_index','source_frame','pad_exchange_deg','frames','ik_ok']:
            row[key]=int(row[key])
        for view in ('ego','wide'):
            stem = f'{eid}__{target}__{view}'
            original = results/'exp2_native_stills'/(stem+'.png')
            out = dest/(stem+'.webp')
            exported.add(out)
            if not out.exists() or out.stat().st_mtime < original.stat().st_mtime:
                with Image.open(original)as view_image:
                    view_image.convert('RGB').save(out, quality=91)
    assert len(references)*4 == len(rows)
    assert len(references)==summary['references']['n']
    assert sum(row['motion_check']for row in rows)==summary['all_pairs']['passed']
    for previous in set(dest.glob('*__*__*.webp'))-exported:
        previous.unlink()
    shutil.copyfile(source,data/source.name)
    (docs/'transfer.js').write_text('window.TRANSFERS='+json.dumps(rows,separators=(',',':'))+';\n')
    print(len(references),'native scenes,',len(rows),'target rows,',2*len(rows),'images verified')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--docs',type=Path,required=True)
    args=ap.parse_args()
    build(args.results,args.docs)
