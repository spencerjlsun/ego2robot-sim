from film import *
import hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_map():
 return {k+'/'+path:sha(S/k/path)for k in cases for path in ['wide.mp4','robot_reconstructed.mp4','human.mp4']}|{cases[9]+'/plate.png':sha(S/cases[9]/'plate.png')}
if __name__=='__main__':
 if len(sys.argv)>1:
  (D/'input_hashes.json').write_text(json.dumps(source_map(),indent=2))
 else:
  assert source_map()==json.loads((D/'input_hashes.json').read_text())
  for p in [D/'Ego2Robot.mp4',V/'release/docs/film.mp4']:
   v=cv.VideoCapture(str(p));n=0
   assert int(v.get(5))==25
   while True:
    ok,b=v.read()
    if not ok:break
    if n>12 and n<3724:assert b[::15,::15].std()>5
    if n==3660:
     for j,url in enumerate([site,repo]):
      r=cv.resize(b,(W,H));y=77+j*474
      assert cv.QRCodeDetector().detectAndDecode(r[y:y+315,1445:1760])[0]==url
    n+=1
   assert n==3750
   print(p.name,n,sha(p))
