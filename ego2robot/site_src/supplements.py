"""Match the project film cut list with the corpus and attach native audit summaries."""
from __future__ import annotations
import argparse
import ast
import re
from pathlib import Path
from study import check_public,read_csv,write_csv


def build(root,docs):
    data=docs/'data'
    corpus={r['episode_id']:r for r in read_csv(root/'corpus/manifest.csv')}
    script=ast.parse((root/'studio/film.py').read_text())
    cases=next(n.value for n in script.body if isinstance(n,ast.Assign)and any(getattr(t,'id','')=='cases' for t in n.targets))
    assert isinstance(cases,ast.Call)and cases.func.attr=='split'
    video_ids=ast.literal_eval(cases.func.value).split()
    still_ids=[]
    for n in ast.walk(script):
        if isinstance(n,ast.Constant)and isinstance(n.value,str)and re.fullmatch(r'[a-z0-9_]+-\d+__',n.value):
            eid=n.value[:-2]
            if eid not in still_ids:still_ids.append(eid)
    assert len(still_ids)==2 and len(set(video_ids+still_ids))==len(video_ids+still_ids)
    records=[]
    for eid in video_ids+still_ids:
        row=corpus[eid]
        assert row['license']!='External-YouTube'
        video=eid in video_ids
        url=row['source_url']
        source=row['source_dataset']if row['license']!='Academic-Research'else'Project recording'
        records.append(dict(episode_id=eid,credit_type='Source video' if video else 'Transfer stills',
            title=row['task_label'],source=source,source_url=url if url.startswith('https://')else'',
            license=row['license'],first_frame=row['source_start_frame'],last_frame=row['source_end_frame'],
            source_fps=row['fps'],source_sha256=row['sha256'],
            adaptations='Selected frames, cuts, scaling, graphics and registered robot imagery.' if video else
            'Wide views rendered for four robot assignments using this recording.'))
    records.append(dict(episode_id='',credit_type='Original score',title='Glass / Contact',source='Jianli Sun',
        adaptations='Composed in code for the Ego2Robot project film.'))
    write_csv(data/'film-credits.csv',records)
    for key in ('tray_contacts_summary','tool_contacts_summary'):
        p=root/'results/native'/(key+'.json')
        check_public(p.read_text())
        (data/p.name).write_bytes(p.read_bytes())
    print(len(video_ids),'film sources',len(still_ids),'transfer scenes, original score and contact audits verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--docs',type=Path)
    args=p.parse_args()
    build(args.root,args.docs or args.root/'release/docs')
