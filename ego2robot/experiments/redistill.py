"""Check that the source videos still yield the five frames that were interpreted."""
from run_exp1_scale import *
from agent.keyframe_distiller import distill
def one(row):
    eid=row['episode_id']
    meta=distill(ROOT/'corpus'/row['local_path'],RESULTS/'motion'/eid)
    original=read(EPISODES/eid/'motion.json')
    return dict(episode_id=eid,frames=meta['total_frames'],jitter_px=meta['jitter_px_rms'],residual_px=meta['homography_residual_px_rms'],keyframes=json.dumps(meta['distilled_frame_indices']),match=original['distilled_frame_indices']==meta['distilled_frame_indices'])
if __name__=='__main__':
    t=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv('WORKERS',1))) as pool:
        records=[]
        for a in pool.map(one,manifest()):
            records.append(a)
            print(len(records),a['episode_id'],a['match'],flush=True)
    with (RESULTS/'motion.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    dump(RESULTS/'motion.json',dict(wall_s=time.monotonic()-t,frames=sum(a['frames']for a in records),matching=sum(a['match']for a in records)))
