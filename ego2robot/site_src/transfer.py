"""Package the native transfer stills and motion checks for the interactive page."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from PIL import Image


def build(results, docs):
    data = docs/'data'
    data.mkdir(parents=True, exist_ok=True)
    dest = docs/'media/transfer'
    dest.mkdir(parents=True, exist_ok=True)
    source = results/'exp2_native_transfer.csv'
    shutil.copyfile(source,data/source.name)
    rows = list(csv.DictReader(source.open()))
    assert len(set((r['episode_id'],r['target_embodiment']) for r in rows)) == len(rows)
    references = {}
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
            if not out.exists() or out.stat().st_mtime < original.stat().st_mtime:
                Image.open(original).convert('RGB').save(out, quality=91)
    assert len(references)*4 == len(rows)
    (docs/'transfer.js').write_text('window.TRANSFERS='+json.dumps(rows,separators=(',',':'))+';\n')
    print(len(references),'native scenes,',len(rows),'target rows,',2*len(rows),'images verified')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--docs',type=Path,required=True)
    args=ap.parse_args()
    build(args.results,args.docs)
