"""Transcode each finished episode while the native renderer runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from time import sleep,perf_counter
import traceback
from encode import case_from,compact,digest,read_csv,write_csv


def ready(folder):
    flag=folder/'validation.json'
    try:
        stamp=flag.stat().st_mtime_ns
        watched=('task_analysis.json','eef_trajectory.json','eef_trajectory.csv','human.mp4','robot_reconstructed.mp4','wide.mp4')
        if any((folder/name).stat().st_mtime_ns>stamp for name in watched):return 0
        return stamp
    except FileNotFoundError:
        return 0


def prepare(folder,docs,raw,stamp,previous,force,videotoolbox):
    if stamp!=ready(folder):return None
    try:
        if previous and digest(folder/'validation.json')!=previous:force=True
        value=case_from((folder,docs,raw,True,force,videotoolbox))
    except Exception:
        if stamp!=ready(folder):return None
        raise
    return value if ready(folder)==stamp else None


def watch(root,docs,log,refresh,workers,videotoolbox):
    rows=read_csv(root/'corpus/manifest.csv')
    results={}
    stamps={}
    data=docs/'data'
    data.mkdir(parents=True,exist_ok=True)
    checks=data/'media-checks.csv'
    previous={r['episode_id']:r['validation_sha256']for r in read_csv(checks)}if checks.exists()else{}
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=workers)as pool:
        while len(results)<len(rows) or any(ready(root/'results/native/episodes'/k)!=s for k,s in stamps.items()):
            jobs={}
            for raw in rows:
                eid=raw['episode_id']
                folder=root/'results/native/episodes'/eid
                stamp=ready(folder)
                if not stamp or stamp==stamps.get(eid):continue
                jobs[pool.submit(prepare,folder,docs,raw,stamp,previous.get(eid),eid in refresh,videotoolbox)]=(eid,stamp)
            if not jobs:
                sleep(8)
                continue
            for job in as_completed(jobs):
                eid,stamp=jobs[job]
                try:
                    processed=job.result()
                except Exception:
                    print('Encoding error',eid,flush=True)
                    traceback.print_exc()
                    raise
                if not processed:continue
                results[eid]=processed
                stamps[eid]=stamp
                previous[eid]=processed[2]['validation_sha256']
                cases,credits,metrics=zip(*(results[x['episode_id']]for x in rows if x['episode_id']in results))
                write_csv(data/'media-credits.csv',credits)
                write_csv(checks,[{k:v for k,v in row.items()if k!='wall_s'}for row in metrics])
                if log:write_csv(log,metrics)
                tmp=docs/'cases.js.tmp'
                tmp.write_text('window.EPISODES='+compact(cases)+';\n')
                tmp.replace(docs/'cases.js')
                print(f'Prepared {len(results)}/{len(rows)}, {sum(x["video_bytes"] for x in metrics)/1e6:.2f} MB',flush=True)
    print(f'All encodes complete in {perf_counter()-start:.1f}s including time waiting for rendering.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--docs',type=Path)
    p.add_argument('--log',type=Path)
    p.add_argument('--refresh',nargs='*',default=[])
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--videotoolbox',action='store_true')
    args=p.parse_args()
    watch(args.root,args.docs or args.root/'release/docs',args.log,set(args.refresh),args.workers,args.videotoolbox)
