"""Build one static project page from a freshly packaged study directory."""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import re
import shutil
from pathlib import Path
from PIL import Image, ImageOps
from study import check_public

BASE = Path(__file__).resolve().parent
REPO = 'https://github.com/spencerjlsun/ego2robot-sim'
SUBTITLE = 'Object-Centric Replay of Human Video Across Robot Embodiments'
FAMILIES = ['mobile_bimanual','bimanual','internet_wild','precision','tabletop_rigid','articulated','dexterous','mobile_nav_manip']


def compact(obj):
    text=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    check_public(text)
    return text


def lineup(clips,featured,stats):
    by_id={c['id']:c for c in clips}
    missing=set(featured)-set(by_id)
    if missing:raise KeyError(f'Unknown featured episode {sorted(missing)}')
    scores=stats.get('episodes',{})
    def rank(c):
        record=scores.get(c['id'],{})
        return (not c['external'],record.get('motion_check',False),c['dimensions'][0]>c['dimensions'][1],
                record.get('strict_post',False),record.get('physics_post',False),c['frames']>=3*c['fps'])
    groups={family:sorted((c for c in clips if c['family']==family and c['id']not in featured),key=rank,reverse=True) for family in FAMILIES}
    ordered=[by_id[k]for k in dict.fromkeys(featured)]
    while any(groups.values()):
        for group in groups.values():
            if group:ordered.append(group.pop(0))
    assert len(ordered)==len(clips),'Unknown task family'
    return ordered


def path_art(cases,docs):
    """Isometric projections of two measured base-frame paths."""
    curves=[]
    for case in cases:
        raw=(docs/'media'/case['id']/'trace.js').read_text().strip()
        eid,trace,_=json.loads(raw.removeprefix('window.attachTrace(').removesuffix(');'))
        assert eid==case['id']
        pts=[(x*.86+y*.5,-x*.28+y*.43-z)for x,y,z,*_ in trace[::case['arms']]]
        xmin,ymin=map(min,zip(*pts));xmax,ymax=map(max,zip(*pts))
        if xmax-xmin<12 or ymax-ymin<10:continue
        scale=min(316/(xmax-xmin),160/(ymax-ymin))
        points=[(180+(x-.5*(xmax+xmin))*scale,140+(y-.5*(ymax+ymin))*scale)for x,y in pts]
        chain=' '.join(f'{x:.1f},{y:.1f}'for x,y in points)
        dots=''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5"/>'for x,y in points[::max(1,len(points)//14)])
        anchors=''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="#f6faf8" stroke="currentColor" stroke-width="2"/>'for x,y in [points[0],points[-1]])
        curves.append(f'<svg viewBox="0 0 360 280" fill="currentColor"><polyline points="{chain}" fill="none" stroke="currentColor" stroke-width="1.35"/>{dots}{anchors}</svg>')
        if len(curves)==2:break
    return ''.join(curves)


def cover_image(docs,cases):
    """Select two of the newly rendered pairs for link previews."""
    ordered=[x for x in cases if not x['external'] and x['dimensions'][0]>x['dimensions'][1]]
    if not ordered:ordered=[x for x in cases if not x['external']]
    if not ordered:return
    image=Image.new('RGB',(1200,630),'#0d2628')
    for row,clip in enumerate((ordered+ordered)[:2]):
        for col,track in enumerate(('human','ego')):
            path=docs/'media'/clip['id']/(track+'.webp')
            with Image.open(path)as tile:
                image.paste(ImageOps.fit(tile.convert('RGB'),(596,311)),(2+600*col,2+315*row))
    image.save(docs/'assets/social.jpg',quality=90)


def build(args):
    docs=args.docs
    assets=docs/'assets'
    data=docs/'data'
    source=data/'study.json'
    study=json.loads(source.read_text())if source.exists()else None
    ordered=json.loads((docs/'cases.js').read_text().split('=',1)[1].strip().rstrip(';'))
    initial=data/'featured.json'
    preferred=args.featured
    if preferred is None:preferred=json.loads(initial.read_text())if initial.exists()else[]
    clips=lineup(ordered,preferred,study or {})
    if args.featured is not None:initial.write_text(compact(preferred)+'\n')
    bib=docs/'citation.bib'
    citation=bib.read_text().strip()if bib.exists()else''
    if not args.preview:
        assert citation and study,'Missing citation.bib or data/study.json'
        assert len(clips)==len(study['episodes'])==study['motion_n']==study['n']
        assert {x['id']for x in clips}==set(study['episodes'])
        assert sum(x['frames']for x in clips)==study['motion_frames']
        assert sum(x['frames']*x['arms']for x in clips)==study['arm_samples']
        for name in ['data/exp3_traces.csv','Ego2Robot_Paper.pdf','film.mp4','data/film-credits.csv','data/usage.csv','data/manifest.csv',
                     'data/media-credits.csv','data/media-checks.csv',
                     'data/exp1_full_135.csv','data/exp2_cross_embodiment.csv','data/exp3_correction.csv',
                     'data/exp4_agent_ablation.csv','data/exp5_policy.csv','data/exp5_robustness.csv',
                     *[f'assets/fig{i}.webp'for i in range(1,8)]]:
            assert (docs/name).is_file(),name
        assert not (docs/'v6').exists(),'Do not include previous releases'
        if study.get('exp2_native'):
            targets=json.loads((docs/'transfer.js').read_text().split('=',1)[1].strip().rstrip(';'))
            assert len(targets)==study['exp2_native']['all_pairs']['n']
            assert sum(row['motion_check']for row in targets)==study['exp2_native']['all_pairs']['passed']
            expected={f"{row['episode_id']}__{row['target_embodiment']}__{v}.webp"for row in targets for v in ('ego','wide')}
            assert expected=={x.name for x in (docs/'media/transfer').glob('*.webp')}
        with (data/'media-checks.csv').open()as f:
            checks={x['episode_id']:x for x in csv.DictReader(f)}
        with (data/'manifest.csv').open()as f:
            hashes={x['episode_id']:x['sha256']for x in csv.DictReader(f)}
        assert set(checks)==set(study['episodes'])==set(hashes)
        for c in clips:
            p=docs/'media'/c['id']
            checks_row=checks[c['id']]
            record=study['episodes'][c['id']]
            if 'validation_sha256'in record:
                assert checks_row['validation_sha256']==record['validation_sha256'],f"Stale validation for {c['id']}"
            assert c['frames']==int(checks_row['frames'])and c['arms']==int(checks_row['arms'])
            assert int(checks_row['tracks'])==3-int(c['external'])
            assert checks_row['source_sha256']==hashes[c['id']]
            assert (p/'trace.js').is_file() and (p/'tile.webp').is_file()
            for track in ('human','ego','wide'):
                should_exist=track!='human'or not c['external']
                assert all((p/(track+'.'+ext)).exists()==should_exist for ext in ('mp4','webp')),p
                if should_exist:
                    assert hashlib.sha256((p/(track+'.mp4')).read_bytes()).hexdigest()==checks_row[track+'_sha256'],p
            for ext,key in (('json','trajectory_sha256'),('csv','trajectory_csv_sha256')):
                assert hashlib.sha256((data/(c['id']+'.'+ext)).read_bytes()).hexdigest()==checks_row[key],p
    shutil.copytree(BASE/'assets',assets,dirs_exist_ok=True)
    for name in ('404.html','mark.svg','site.css','site.js','results.js'):
        shutil.copyfile(BASE/name,docs/name)
    cover_image(docs,clips)
    (docs/'cases.js').write_text('window.EPISODES='+compact(clips)+';\n')
    if not(docs/'transfer.js').exists():
        (docs/'transfer.js').write_text('window.TRANSFERS=[];\n')
    plots={}
    if study and study.get('legacy'):
        for file,cols in [('route',('head_x_m','head_y_m','base_x_m','base_y_m')),('pickup',('time_s','speed_m_s','cups_on_tray'))]:
            path=data/('legacy_mobile_'+file+'.csv')
            if path.exists():
                with path.open()as f:plots[file]=[[round(float(r[k]),5)for k in cols]for r in csv.DictReader(f)]
        assert args.preview or len(plots)==2
    files=[x.name for x in data.iterdir()if x.is_file()and not x.name.startswith('.')]
    audits={}
    for key in ('tray','tool'):
        record=data/(key+'_contacts_summary.json')
        if record.is_file():audits[key]=json.loads(record.read_text())
    (docs/'study-data.js').write_text('window.STUDY='+compact(study)+';\nwindow.MOBILE_PLOTS='+compact(plots)+';\nwindow.DATA_FILES='+compact(sorted(files))+';\nwindow.CONTACTS='+compact(audits)+';\n')
    fig='''<figure><button class="figure" data-fig="2" aria-label="Enlarge the architecture diagram"><img src="assets/fig2.webp" alt="Architecture of the agent from video analysis to replay and verification" loading="lazy">{zoom}</button><figcaption>Fig. 2 &nbsp; Agent architecture</figcaption></figure>'''
    page=(BASE/'template.html').read_text()
    page=page.replace(SUBTITLE,'{{SUBTITLE}}').replace('{{SUBTITLE}}',html.escape(args.subtitle))
    page=page.replace('{{REPO}}',REPO).replace('{{PATHS}}',path_art(clips,docs)).replace('{{FIG2}}',fig).replace('{{ICONS}}',(BASE/'icons.svg').read_text())
    page=re.sub(r'\{([a-z]+)\}',r'<svg aria-hidden="true"><use href="#\1"/></svg>',page)
    page=page.replace('{{BIBTEX}}',html.escape(citation))
    assert '{{SUBTITLE}}'not in page
    (docs/'index.html').write_text(page)
    (docs/'.nojekyll').touch()
    print('Built',docs/'index.html',len(clips),'episodes.', 'Study embedded.'if study else'Preview only.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--docs',type=Path,required=True)
    ap.add_argument('--preview',action='store_true',help='Allow missing paper and metrics during development.')
    ap.add_argument('--featured',nargs='*',help='Preferred current episode IDs in order. Saved with the site.')
    ap.add_argument('--subtitle',default=SUBTITLE)
    build(ap.parse_args())
