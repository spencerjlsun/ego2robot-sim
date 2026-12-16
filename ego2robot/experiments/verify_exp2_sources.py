"""Verify the V8 native inputs used for the stationary transfer sweep."""
import csv
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'results'
INDEX = RESULTS / 'exp2_native_input_sha256.json'

def source_hashes(src,episodes):
    names = ('replay.npz','scene_plan.json','motion_correction_log.json','task_analysis.json','plate.png')
    return {f'{ep}/{name}':hashlib.sha256((src/ep/name).read_bytes()).hexdigest()
            for ep in sorted(episodes) for name in names}

def check():
    with (RESULTS/'exp2_native_transfer.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    ids = set(r['episode_id'] for r in rows)
    assert len(rows)==80 and len(ids)==20
    expected = json.loads(INDEX.read_text())
    actual = source_hashes(RESULTS/'native/episodes', ids)
    diff = sorted(k for k,v in actual.items() if expected.get(k)!=v)
    assert actual==expected, f'Changed transfer inputs: {diff}. Re-run run_exp2_native_transfer.py.'
    assert all(actual[r['episode_id']+'/replay.npz']==r['replay_sha256'] for r in rows)
    result = dict(episodes=len(ids),pairs=len(rows),verified_sha256=len(actual),mismatches=len(diff))
    (RESULTS/'exp2_native_hash_check.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    print(check())
