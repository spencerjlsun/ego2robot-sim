"""Package synchronized motion clips and per-arm traces for a static site."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import cv2
from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe

TRACKS = {'human': 'human.mp4', 'ego': 'robot_reconstructed.mp4', 'wide': 'wide.mp4'}
EXTERNAL = 'v6_whisk_batter'
PROFILES = ['-an', '-map_metadata', '-1', '-vcodec', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p',
            '-preset', 'fast', '-crf', '23', '-g', '20', '-movflags', '+faststart']


def read(path):
    return json.loads(path.read_text())


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def transcode(src, dest, frames, fps, check):
    movie = dest.with_suffix('.mp4')
    thumb = dest.with_suffix('.webp')
    if not movie.exists() or movie.stat().st_mtime < src.stat().st_mtime:
        tmp = movie.with_suffix('.tmp.mp4')
        subprocess.run([get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', '-threads', '1',
                        '-i', str(src), *PROFILES, str(tmp)], check=True)
        tmp.replace(movie)
    cap = cv2.VideoCapture(str(movie))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert count == frames and abs(cap.get(cv2.CAP_PROP_FPS)-fps) < 1e-5, str(src)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if check:
        i = 0
        while cap.grab():
            i += 1
        assert i == frames, (movie, i, frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(.48*count))
    ok, rgb = cap.read()
    assert ok
    Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).save(thumb, quality=90)
    cap.release()
    return width, height


def make_case(job):
    p, docs, raw, check = job
    info = read(p/'task_analysis.json')
    v = read(p/'validation.json')
    assert p.name == info['episode'] == v['eid']
    eid = p.name
    dest = docs/'media'/eid
    dest.mkdir(parents=True, exist_ok=True)
    src = info['source']
    if eid == EXTERNAL:
        assert src['license'] == 'External-YouTube'
        for ext in ('.mp4', '.webp'):
            (dest/('human'+ext)).unlink(missing_ok=True)
    else:
        assert src['license'] in ('CC-BY-4.0','Apache-2.0','Academic-Research'), src
    dims = {view: transcode(p/filename, dest/view, v['frames'], v['fps'], check)
            for view, filename in TRACKS.items() if eid != EXTERNAL or view != 'human'}
    if eid != EXTERNAL:
        assert dims['ego'] == dims['human']
    data = docs/'data'
    records = read(p/'eef_trajectory.json')
    assert len(records) == v['frames'] * v['arms']
    (data/(eid+'.json')).write_text(compact(records))
    shutil.copyfile(p/'eef_trajectory.csv', data/(eid+'.csv'))
    # A compact inline subset lets the frame inspector work from file://.
    trace = []
    phases = []
    for i, row in enumerate(records):
        assert (row['frame_idx'], row['arm']) == divmod(i, v['arms'])
        if row['phase'] not in phases:
            phases.append(row['phase'])
        trace.append([*map(lambda x: round(1000*x), row['pos_xyz_base']),
                      int(row['contact_flag']), phases.index(row['phase'])])
    url = src['url']
    source = src['source']
    assert not url or url.startswith('https://')
    if eid == EXTERNAL:
        source = 'Crouton Crackerjacks via YouCook2'
        url = 'https://www.youtube.com/watch?v=DHpQOhQhW3A&t=42s'
    case = dict(id=eid, title=info['title'], subject=info['subject'], action=info['action'],
                robot=info['robot'], family=src['family'], license=src['license'], source=source,
                url=url.split('/resolve/')[0], frames=v['frames'], fps=v['fps'], arms=v['arms'],
                phases=phases, trace=trace, dimensions=dims['ego'], base=v['base_path_m'],
                speed=v['max_speed_m_s'], error=v['native_error_mm'], external=eid==EXTERNAL)
    start = int(raw.get('source_start_frame') or 0)
    change = 'Time-mapped excerpt, muted and re-encoded. Robot reconstruction from registered imagery and object tracks.'
    if eid == EXTERNAL:
        change = 'Linked source only. Robot reconstruction from registered imagery and object tracks.'
    credit = dict(episode_id=eid, title=info['title'], source=source, source_url=url, license=src['license'],
                  first_frame=start+round(info['source_interval'][0]), last_frame=start+round(info['source_interval'][1]),
                  source_fps=info['source_fps'], adaptations=change)
    print(eid, dims['ego'], v['frames'], flush=True)
    return case, credit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episodes', required=True, type=Path)
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--docs', required=True, type=Path)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--check', action='store_true', help='Decode every output video through its last frame.')
    args = ap.parse_args()
    manifest = {r['episode_id']: r for r in csv.DictReader(args.manifest.open())}
    data = args.docs/'data'
    data.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in args.episodes.iterdir() if (p/'task_analysis.json').exists())
    assert clips
    jobs = [(p,args.docs,manifest[p.name],args.check) for p in clips]
    with ThreadPoolExecutor(max_workers=max(1,args.workers)) as pool:
        cases, credits = zip(*pool.map(make_case, jobs))
    with (data/'media-credits.csv').open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=credits[0].keys())
        out.writeheader()
        out.writerows(credits)
    (args.docs/'cases.js').write_text('window.EPISODES='+compact(cases)+';\n')
    print(f'{len(cases)} episodes, {sum(c["frames"] for c in cases)} frames')


if __name__ == '__main__':
    main()
