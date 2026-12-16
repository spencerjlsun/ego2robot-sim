"""Package the current run's registered clips, with no camera or frame interpolation.

Use --incremental while rendering. Final invocation without that flag verifies
manifest coverage, including every source hash and every compressed frame count.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter
from urllib.parse import parse_qs,urlparse
import cv2
from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe

from study import check_public,read_csv,write_csv
cv2.setNumThreads(1)
TRACKS={'human':'human.mp4','ego':'robot_reconstructed.mp4','wide':'wide.mp4'}
LICENSES={'CC-BY-4.0','Apache-2.0','Academic-Research','External-YouTube'}
YOUTUBE={'v6_whisk_batter':'Crouton Crackerjacks','v6_beat_eggs':'FunFoods'}
BOUNDS={'human':(896,640,840,25),'ego':(896,640,800,24),'wide':(832,540,560,24)}


def read(path):return json.loads(path.read_text())


def digest(path):
    with path.open('rb')as stream:
        checksum=sha256()
        while data:=stream.read(1<<20):checksum.update(data)
        return checksum.hexdigest()


def compact(obj):
    s=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    check_public(s)
    return s


def dimensions(src):
    cap=cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open {src.name}')
        return tuple(round(cap.get(k))for k in (3,4))
    finally:cap.release()


def transcode(src,dest,frames,fps,check,force,videotoolbox=False):
    movie=dest.with_suffix('.mp4')
    thumb=dest.with_suffix('.webp')
    w,h=dimensions(src)
    max_w,max_h,rate,crf=BOUNDS[dest.name]
    ratio=min(max_w/w,max_h/h,1.)
    dw,dh=[round(x*ratio/2)*2 for x in (w,h)]
    if force or not movie.exists() or movie.stat().st_mtime<src.stat().st_mtime:
        tmp=movie.with_suffix('.tmp.mp4')
        args=[get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-nostdin','-threads','1']
        source=['-i',str(src),'-an','-map_metadata','-1','-filter_threads','1','-vf',f'scale={dw}:{dh}:flags=lanczos,setsar=1']
        sink=['-threads','1','-pix_fmt','yuv420p','-g',str(round(fps)),
            '-bufsize',str(rate*2)+'k','-movflags','+faststart',str(tmp)]
        ok=False
        if videotoolbox:
            source_rate=src.stat().st_size*8*fps/(1000*frames)
            bitrate=min(rate,max(420,round(source_rate*1.35)))
            cmd=args+['-hwaccel','videotoolbox']+source+['-vcodec','h264_videotoolbox',
                '-b:v',str(bitrate)+'k','-maxrate',str(round(1.22*rate))+'k']+sink
            ok=subprocess.run(cmd).returncode==0
        if not ok:
            subprocess.run(args+source+['-vcodec','libx264','-preset','fast','-crf',str(crf),
                '-maxrate',str(rate)+'k']+sink,check=True)
        tmp.replace(movie)
    cap=cv2.VideoCapture(str(movie))
    try:
        assert int(cap.get(7))==frames and abs(cap.get(5)-fps)<1e-5,str(src)
        assert (round(cap.get(3)),round(cap.get(4)))==(dw,dh),str(movie)
        if check:
            count=0
            while cap.grab():count+=1
            assert count==frames,(movie,count,frames)
        if force or not thumb.exists() or thumb.stat().st_mtime<movie.stat().st_mtime:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(.48*frames))
            ok,bgr=cap.read()
            assert ok
            im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            im.thumbnail((720,540),Image.Resampling.LANCZOS)
            im.save(thumb,quality=85)
            if dest.name=='ego':
                im.thumbnail((246,144),Image.Resampling.LANCZOS)
                im.save(dest.parent/'tile.webp',quality=80)
    finally:cap.release()
    return dw,dh


def case_from(job):
    path,docs,raw,check,force,videotoolbox=job
    start=perf_counter()
    eid=raw['episode_id']
    assert re.fullmatch('[a-zA-Z0-9_-]+',eid)
    info=read(path/'task_analysis.json')
    stamp=digest(path/'validation.json')
    metrics=read(path/'validation.json')
    assert info['episode']==eid==metrics['eid']==path.name
    assert info['sha256']==raw['sha256'],f'{eid} source SHA-256 mismatch'
    assert info['robot']==metrics['robot']
    fps=metrics['fps']; n=metrics['frames']; arms=metrics['arms']
    assert 0<fps<=120 and n>1 and len(info['source_interval'])==2
    assert raw['license']in LICENSES and info['source']['license']==raw['license'],eid
    external=raw['license']=='External-YouTube'
    assert not (eid in YOUTUBE and not external)
    dest=docs/'media'/eid
    dest.mkdir(parents=True,exist_ok=True)
    if external:
        assert not list(dest.glob('human.*')),f'Unexpected external media for {eid}'
    dims={key:transcode(path/file,dest/key,n,fps,check,force,videotoolbox)for key,file in TRACKS.items()if not external or key!='human'}
    if not external:assert dims['ego']==dims['human']
    source=raw['source_dataset']
    link=raw['source_url']if raw['source_url'].startswith('https://')else''
    licensed=raw['license']
    start_frame=int(raw['source_start_frame'])
    start_sec=start_frame/float(raw['fps'])
    endpoint={}
    if external:
        source=YOUTUBE[eid]+' via YouCook2'
        yt_id=parse_qs(urlparse(link).query)['v'][0]
        assert re.fullmatch('[a-zA-Z0-9_-]{11}',yt_id)
        endpoint=dict(videoId=yt_id,offset=start_sec)
    records=read(path/'eef_trajectory.json')
    assert len(records)==n*arms
    archive=docs/'data'
    (archive/(eid+'.json')).write_text(compact(records))
    check_public((path/'eef_trajectory.csv').read_text())
    shutil.copyfile(path/'eef_trajectory.csv',archive/(eid+'.csv'))
    trace=[];phases=[];source_times=[]
    for index,row in enumerate(records):
        frame_index,arm_index=divmod(index,arms)
        assert (row['frame_idx'],row['arm'])==(frame_index,arm_index)
        assert abs(row['timestamp_s']-frame_index/fps)<.0001
        if row['phase']not in phases:phases.append(row['phase'])
        trace.append([*[round(1000*x)for x in row['pos_xyz_base']],int(row['contact_flag']),phases.index(row['phase'])])
        if arm_index==0:
            time=row.get('source_time_s',row['source_frame_idx']/info['source_fps'])
            source_times.append(round(1000*time))
    assert all(b>=a for a,b in zip(source_times,source_times[1:])),eid
    # An independent script per clip defers all nonvisible telemetry, including on file://.
    (dest/'trace.js').write_text('window.attachTrace('+compact([eid,trace,source_times])+');\n')
    first=start_frame+round(info['source_interval'][0])
    last=start_frame+round(info['source_interval'][1])
    if external:
        link='https://www.youtube.com/watch?v='+yt_id+'&t='+str(int(first/float(raw['fps'])))+'s'
    title=(info.get('title')or raw['task_label']).strip()
    action=info.get('action')or raw['task_label']
    item=dict(id=eid,title=title,action=action,subject=info.get('subject',''),family=raw['task_family'],
        robot=metrics['robot'],license=licensed,source=source,url=link.split('/resolve/')[0],dimensions=dims['ego'],
        components=info.get('component_count'),mechanism=info.get('mechanism'),
        frames=n,arms=arms,fps=fps,phases=phases,external=external,first=first,last=last,
        speed=metrics.get('max_speed_m_s'),error=metrics.get('native_error_mm'),base=metrics.get('base_path_m',0),**endpoint)
    change='Time-mapped, muted excerpt with robot imagery rendered in the original framing and a wide view.'
    if external:change='Linked source only. Robot reconstruction from registered imagery and object tracks.'
    credit=dict(episode_id=eid,title=title,source=source,source_url=link,license=licensed,
        first_frame=first,last_frame=last,source_fps=raw['fps'],adaptations=change)
    check=dict(episode_id=eid,source_sha256=info['sha256'],frames=n,arms=arms,hz=fps,tracks=len(dims),
        video_bytes=sum(f.stat().st_size for f in dest.glob('*.mp4')),wall_s=perf_counter()-start,
        trajectory_sha256=digest(archive/(eid+'.json')),trajectory_csv_sha256=digest(archive/(eid+'.csv')),
        validation_sha256=stamp)
    for view in TRACKS:
        check[view+'_sha256']=digest(dest/(view+'.mp4'))if view in dims else ''
    assert stamp==digest(path/'validation.json'),f'Concurrent render of {eid}. Rerun once validation is available.'
    print(eid,n,'frames',check['video_bytes'],'bytes',flush=True)
    return item,credit,check


def package(args):
    start=perf_counter()
    rows=read_csv(args.manifest)
    assert len(rows)==len({r['episode_id']for r in rows})
    refresh=set(args.refresh)
    if not refresh.issubset({r['episode_id']for r in rows}):raise ValueError('Unknown refresh episode')
    docs=args.docs
    archive=docs/'data'
    archive.mkdir(parents=True,exist_ok=True)
    checksum_file=archive/'media-checks.csv'
    cached={x['episode_id']:x['validation_sha256']for x in read_csv(checksum_file)}if checksum_file.exists()else{}
    jobs=[]
    for raw in rows:
        p=args.episodes/raw['episode_id']
        if not(p/'validation.json').exists():
            if args.incremental:continue
            raise FileNotFoundError(p/'validation.json')
        prior=cached.get(raw['episode_id'])
        changed=bool(prior and prior!=digest(p/'validation.json'))
        jobs.append((p,docs,raw,args.check,args.force or changed or raw['episode_id']in refresh,args.videotoolbox))
    if not jobs:return
    if not args.incremental:
        expected={r['episode_id']for r in rows}
        assert all(not f.is_dir()or f.name in expected or f.name=='transfer'for f in (docs/'media').glob('*'))
    with ThreadPoolExecutor(max_workers=max(1,args.workers))as pool:
        cases,credits,reports=zip(*pool.map(case_from,jobs))
    if not args.incremental:assert len(cases)==len(rows)
    write_csv(archive/'media-credits.csv',credits)
    if args.check and not args.incremental:
        write_csv(archive/'media-checks.csv',[{k:v for k,v in row.items()if k!='wall_s'}for row in reports])
    (docs/'cases.js').write_text('window.EPISODES='+compact(cases)+';\n')
    if args.log:
        write_csv(args.log,reports)
    print(len(cases),'episodes',sum(r['frames']for r in cases),'frames',
          sum(r['tracks']for r in reports),'video files',round(sum(r['video_bytes']for r in reports)/1e6,1),
          'MB',round(perf_counter()-start,2),'seconds')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--docs',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--videotoolbox',action='store_true',help='Use Apple H.264 acceleration when available.')
    p.add_argument('--check',action='store_true',help='Decode each encoded output to the final frame.')
    p.add_argument('--force',action='store_true',help='Re-encode even when media timestamps are current.')
    p.add_argument('--refresh',nargs='*',default=[],help='Force re-encoding of these episode IDs.')
    p.add_argument('--incremental',action='store_true',help='Process only episodes already complete.')
    p.add_argument('--log',type=Path,help='Optional per-episode packaging metrics.')
    package(p.parse_args())
