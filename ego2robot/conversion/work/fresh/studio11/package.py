"""Build a motion-only archive plus a curated code archive, and verify both."""
from catalog import *
import zipfile,re
base=R.parents[1];work=R/'studio11'
def code():
 paths=list(work.glob('*.py'))+list((work/'site').glob('*'))+[work/'PROTOCOL.md',work/'REPRODUCE.md']
 for parent,modules in [
  (R/'studio10','observations pack_trial photo pack_photo transfer'),
  (R.parent/'v6/workcells','materials plates details'),
  (P/'research/13_youtube','whisk'),(P/'research/14_transfer','frozen'),(P/'research/10_bimanual','twist'),
  (P/'expansion/09_dual','dual tasks run source render'),(P/'expansion/panda','scene planning export'),(P/'suite/panda','replay planning scene'),(P/'expansion/08_long','cell trajectory'),(A,'dual replay')]:
  paths.extend(parent/(x+'.py')for x in modules.split())
 paths.extend([L/'bottle/lineage.py',R.parent/'showcase/tallcap/notes.json',P/'research/13_youtube/A/scene.xml',P/'research/13_youtube/B/scene.xml',P/'research/13_youtube/oak.png',P/'expansion/panda/01_sort_fruit/scene.xml'])
 paths.extend(L/(n+'.jobs')for n in ['both','pick','misc','extra'])
 paths.extend((E/'proposals').glob('*.json'))
 with zipfile.ZipFile(S/'Source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as f:
  for q in paths:
   assert q.is_file(),q
   if q.suffix=='.py':compile(q.read_text(),str(q),'exec')
   f.write(q,q.relative_to(base))
  f.writestr('REPRODUCE.md',(work/'REPRODUCE.md').read_text())
def bundle():
 for k in kitchen:
  ar=S/k/'training.npz'
  if ar.exists():
   assert ar.read_bytes()==(E/'episodes'/k/'training.npz').read_bytes()
   ar.unlink()
 for r in ['start','mid','rev']:
  shutil.copy2(L/'pick/revision'/(r+'.jpg'),G/('revision_'+r+'.jpg'))
 runtime=[]
 for x in read(S/'manifest.json')['tasks']:
  k=x['id'];p=S/k
  if (p/'summary.json').exists():sec=read(p/'summary.json')['elapsed_s'];scope='accepted solve and render'
  else:sec=read(p/'substeps.json').get('wall_s');scope='controller replay only' if sec else 'reference verification grouped in batch wall clock'
  receipts=[r for r in csv.DictReader((G/'generation_receipts.csv').open())if r['episode_id'] in x['sources']and r['parsed']=='True']
  runtime.append(dict(id=k,mode=x['mode'],video_s=x['time_s'],accepted_processing_s=sec,scope=scope,program_keys='|'.join(z['episode_id']for z in receipts),shared_source=k in ('batter_in','batter_out')))
 table(G/'processing.csv',runtime)
 with zipfile.ZipFile(S/'Motion.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as f:
  for q in sorted(S.rglob('*')):
   if not q.is_file()or q.name.startswith('.')or q.name=='SHA256SUMS'or q.suffix in ['.mp4','.jpg','.html','.css','.js','.pyc','.zip']or q.name in ['plate.png','donor_mask.png']:continue
   f.write(q,q.relative_to(S))
def check():
 danger=re.compile(rb'api[.]pages|Bearer [A-Za-z0-9._~-]{12,}|sk-[A-Za-z0-9_]{14,}|/[U]sers/[^/]+/|TOS_ACCESS_KEY[_]SECRET',re.I)
 for name in ['Motion','Source']:
  with zipfile.ZipFile(S/(name+'.zip'))as f:
   assert f.testzip()is None
   for it in f.infolist():
    if Path(it.filename).suffix in ['.txt','.csv','.md','.js','.json','.xml','.py','.html']:
     assert not danger.search(f.read(it)),it.filename
   print(name,len(f.infolist()))
 if (S/'Ego2Robot.mp4').exists():
  chapters=read(S/'chapters.json');m=read(S/'manifest.json')
  assert [c['id']for c in chapters]==[v['id']for v in m['tasks']]
  assert abs(chapters[-1]['end_s']-m['seconds'])<.001
  assert all((S/name).is_file()for name in re.findall(r'href="([^"]+)"',(S/'index.html').read_text()) if not name.startswith(('#','data:')))
  with (S/'SHA256SUMS').open('w')as f:
   for q in sorted(S.rglob('*')):
    if not q.is_file()or q.name.startswith('.')or q.name=='SHA256SUMS':continue
    f.write(hashlib.sha256(q.read_bytes()).hexdigest()+'  '+str(q.relative_to(S))+'\n')
if __name__=='__main__':code();bundle();check()
