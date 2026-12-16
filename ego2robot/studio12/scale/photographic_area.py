"""Measure original image support using the renderers' pre-encoding masks."""
import argparse, csv, hashlib, json, os, statistics
from pathlib import Path

def summarize(rows):
    pct = [r['source_pct'] for r in rows]
    n = sum(r['frames'] for r in rows)
    return dict(trajectories=len(rows), frames=n, mean_pct=statistics.mean(pct),
                frame_weighted_pct=sum(r['frames'] * r['source_pct'] for r in rows)/n,
                min_pct=min(pct), median_pct=statistics.median(pct), max_pct=max(pct))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path(os.getenv('E2R_EXPANDED','motion')))
    parser.add_argument('--out',type=Path,default=Path('results/study12/scale'))
    args=parser.parse_args()
    manifest=json.loads((args.input/'manifest.json').read_text())
    rows=[]
    for t in manifest['tasks']:
        raw=(args.input/t['id']/'view_fit.json').read_bytes()
        frac=json.loads(raw).get('mean_source_fraction')
        selected=t['mode']=='New' and t['family'] in ('Two objects','Bottle','Loaded tray')
        if (frac is not None)!=selected:
            raise ValueError(f"Check render metadata for {t['id']}")
        if not selected:
            continue
        assert 0<=frac<=1
        rows.append(dict(id=t['id'], family=t['family'], frames=t['frames'],source_pct=100*frac,
                         view_fit_sha256=hashlib.sha256(raw).hexdigest()))
    assert len(rows)==48
    results=dict(
        measure='Unmasked reference image pixels in the registered view, before encoding. Excludes the renderer repair, foreground and added shadow masks.',
        unit='Average over frame pixels, then take the unweighted mean of trajectory averages. The pooled frame-weighted estimate is reported separately.',
        scope='New packing, bottle and tray trajectories with mask measurements. The eight archived replays and three cooking views lack a comparable mask.',
        all=summarize(rows),
        groups={g:summarize([r for r in rows if r['family']==g]) for g in ('Two objects','Bottle','Loaded tray')})
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'photographic_area.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'photographic_area.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results['all'])

if __name__=='__main__':
    main()
