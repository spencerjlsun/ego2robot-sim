"""Recompile one archived interpretation and its repair proposals with the source clip."""
import argparse
import json
import math
import subprocess
import sys

from verify_inputs import ROOT, check, inputs, load_csv

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',help='Source ID from corpus/manifest.csv')
    parser.add_argument('--native',action='store_true',help='Render and validate a registered 20 Hz scene')
    args = parser.parse_args()
    check()
    records = {r['episode_id']:r for r in load_csv('corpus/manifest.csv')}
    if args.episode not in records:
        parser.error('Unknown episode. Use an ID from corpus/manifest.csv.')
    row = records[args.episode]
    clip = ROOT/'corpus'/row['local_path']
    if not clip.is_file():
        parser.error(f'Build the source clip with corpus/build_corpus.py --episode {args.episode}')
    cases = {r['id']:r for r in json.loads((ROOT/'native/cases.json').read_text())}
    if args.native and args.episode not in cases:
        parser.error('This source has no registered scene. See native/cases.json.')
    sys.path.insert(0,str(ROOT/'experiments'))
    from run_exp1_scale import replay_episode, project
    raw = next(r for r in inputs() if r['id']==args.episode)
    replay_episode((row,raw))
    result = project(row)
    safe = {k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in result.items()}
    print(json.dumps(safe,indent=2,allow_nan=False),flush=True)
    if args.native:
        native = ROOT/'native'
        def execute(*args):
            subprocess.run([sys.executable,*args],cwd=native,check=True)
        if cases[args.episode]['family'] in ('articulated','precision'):
            execute('plans/station/plates.py',args.episode)
        execute('render.py','--workers','1','--tag',args.episode,args.episode)
        execute('-c',"""import sys
from object_tracks import objects
from validate import validate
from reproduce import test
eid = sys.argv[1]
print(objects(eid))
print(validate(eid))
if not test(eid)['match']:
    raise RuntimeError('Native readback differs from the registered plan')
""",args.episode)

if __name__=='__main__':
    main()
