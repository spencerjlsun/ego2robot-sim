"""Build a portable, file://-compatible project page from study outputs."""
import argparse
import csv
import html
import json
import re
import shutil
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
REPO = 'https://github.com/spencerjlsun/ego2robot-sim'
COVER = 'gridai_01-05756'


def path_art(cases):
    """Project two measured tool paths onto a decorative isometric reference grid."""
    curves = []
    for i, eid in enumerate(('hoyer_reorient-03780', 'humyn_0fb53bfd-01050')):
        xyz = next(c['trace'] for c in cases if c['id'] == eid)
        pts = [(x*.86+y*.5, -x*.28+y*.43-z) for x,y,z,*_ in xyz]
        xmin, ymin = map(min, zip(*pts))
        xmax, ymax = map(max, zip(*pts))
        scale = min(316/(xmax-xmin), 160/(ymax-ymin))
        points = [(180+(x-.5*(xmax+xmin))*scale,140+(y-.5*(ymax+ymin))*scale) for x,y in pts]
        chain = ' '.join(f'{x:.1f},{y:.1f}' for x,y in points)
        dots = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5"/>' for x,y in points[::8])
        anchors = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="#f6faf8" stroke="currentColor" stroke-width="2"/>' for x,y in [points[0],points[-1]])
        curves.append(f'<svg viewBox="0 0 360 280" fill="currentColor"><polyline points="{chain}" fill="none" stroke="currentColor" stroke-width="1.35"/>{dots}{anchors}</svg>')
    return ''.join(curves)


def cover_image(docs):
    """A two-row comparison card for link previews."""
    image = Image.new('RGB',(1200,630),'#0d2628')
    for row,eid in enumerate((COVER,'galafinger_04-02640')):
        for col,track in enumerate(('human','ego')):
            tile = Image.open(docs/f'media/{eid}/{track}.webp').convert('RGB')
            image.paste(ImageOps.fit(tile,(596,311)),(2+600*col,2+315*row))
    image.save(docs/'assets/social.jpg',quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--docs', type=Path, required=True)
    ap.add_argument('--preview', action='store_true', help='Allow missing paper, film or summary during development.')
    args = ap.parse_args()
    docs = args.docs
    cases = json.loads((docs/'cases.js').read_text().split('=',1)[1].strip().rstrip(';'))
    art = path_art(cases)
    shutil.copytree(ROOT/'assets', docs/'assets', dirs_exist_ok=True)
    for name in ('404.html','mark.svg','site.css','site.js','results.js'):
        shutil.copyfile(ROOT/name, docs/name)
    cover_image(docs)
    page = (ROOT/'template.html').read_text()
    source = docs/'data/study.json'
    study = json.loads(source.read_text()) if source.exists() else None
    bib = docs/'citation.bib'
    citation = bib.read_text().strip() if bib.exists() else ''
    if not args.preview:
        assert citation and study, 'Missing citation.bib or data/study.json'
        assert len(cases) == study['motion_n']
        assert sum(c['frames'] for c in cases) == study['motion_frames']
        for name in ['transfer.js','data/exp2_native_transfer.csv','data/native_scale.csv',
                     'data/exp2_cap_supplement.csv','data/exp3_traces.csv','data/native_sensitivity.csv','Ego2Robot_Paper.pdf','film.mp4','data/film-credits.csv','data/costs.csv','data/manifest.csv',
                     'data/exp1_full_135.csv','data/exp2_cross_embodiment.csv','data/exp3_correction.csv',
                     'data/exp4_agent_ablation.csv','data/exp5_policy.csv','data/exp5_robustness.csv',
                     *[f'assets/fig{i}.webp' for i in range(1,7)]]:
            assert (docs/name).is_file(), name
    (docs/'study-data.js').write_text('window.STUDY='+json.dumps(study, ensure_ascii=False, allow_nan=False, separators=(',',':'))+';\n')
    plots = {}
    if study and study.get('legacy'):
        for file,cols in [('route',('head_x_m','head_y_m','base_x_m','base_y_m')),
                          ('pickup',('time_s','speed_m_s','cups_on_tray'))]:
            path=docs/'data'/('legacy_mobile_'+file+'.csv')
            if path.exists():
                with path.open() as stream:
                    plots[file]=[[round(float(r[k]),5)for k in cols]for r in csv.DictReader(stream)]
        assert args.preview or len(plots)==2
    with (docs/'study-data.js').open('a') as f:
        f.write('window.MOBILE_PLOTS='+json.dumps(plots,separators=(',',':'))+';\n')
    figure2 = '''<figure><button class="figure" data-fig="2" aria-label="Enlarge the architecture diagram"><img src="assets/fig2.webp" alt="Architecture of the agent from video analysis to replay and verification" loading="lazy">{zoom}</button><figcaption>Fig. 2 &nbsp; Agent architecture</figcaption></figure>'''
    page = (page.replace('{{REPO}}',REPO).replace('{{PATHS}}',art).replace('{{FIG2}}',figure2)
                .replace('{{ICONS}}',(ROOT/'icons.svg').read_text()))
    page = re.sub(r'\{([a-z]+)\}',r'<svg aria-hidden="true"><use href="#\1"/></svg>',page)
    page = page.replace('{{BIBTEX}}',html.escape(citation))
    (docs/'index.html').write_text(page)
    (docs/'.nojekyll').touch()
    print('Built',docs/'index.html', 'with',len(cases),'cases.', 'Study embedded.' if study else 'Preview, awaiting study summary.')


if __name__ == '__main__':
    main()
