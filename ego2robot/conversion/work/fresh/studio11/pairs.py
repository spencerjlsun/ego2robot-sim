"""Encode matched RGB pairs and measure left-stream agreement against the corpus."""
from consolidate import *
def video(p):return cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
def resize(a):return cv.resize(a,(128,96),interpolation=cv.INTER_AREA)
def make(k):
 out=S/k;h=out/'human.mp4';r=out/'robot_reconstructed.mp4';pair=out/'comparison_orig_vs_robot.mp4';qa=out/'video_check.json'
 if not (out/'task_analysis.json').exists():return
 if qa.exists() and qa.stat().st_mtime>max(h.stat().st_mtime,r.stat().st_mtime) and pair.exists():return
 v=read(out/'task_analysis.json');n=v['frames'];hz=v['hz']
 z=np.load(out/'motion.npz');rawidx=z['source_frame_idx'];rawp=R/'corpus/clips'/(v['sources'][0]+'.mp4')
 if k=='polish':rawp=P/'expansion/08_long/source/ego_source.mp4'
 raw=video(rawp);a=video(h);b=video(r)
 assert all(f.isOpened() for f in (a,b,raw))
 assert abs(a.get(5)-hz)<.01 and abs(b.get(5)-hz)<.01
 w0,h0=int(b.get(3)),int(b.get(4));w=2*round(min(720/w0,540/h0)*w0/2);height=2*round(w*h0/w0/2)
 assert abs(a.get(3)/a.get(4)-w0/h0)<.02
 ix=-1;err=[];frame=v['poster'];samples=[0,n//4,n//2,3*n//4,n-1]
 pairs=[]
 for i in range(n):
  while ix<rawidx[i]:
   ok,im=raw.read();assert ok;ix+=1
  ok,left=a.read();assert ok;ok,right=b.read();assert ok
  err.append(float(cv.absdiff(resize(im),resize(left)).mean()))
  if i==frame or i in samples:
   shot=np.hstack([cv.resize(x,(w,height),interpolation=cv.INTER_AREA)for x in (left,right)])
   if i==frame:
    cv.imwrite(str(out/'pair.jpg'),shot,[1,92])
    cv.imwrite(str(out/'thumb.jpg'),cv.resize(shot,(640,round(320*height/w)),interpolation=cv.INTER_AREA),[1,89])
   if i in samples:pairs.append(cv.resize(shot,(520,round(260*height/w)),interpolation=cv.INTER_AREA))
 assert not a.grab()and not b.grab()
 for f in (a,b,raw):f.release()
 cv.imwrite(str(out/'review.jpg'),np.vstack(pairs),[1,90])
 cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-threads','1','-i',str(h),'-threads','1','-i',str(r),'-filter_complex_threads','1','-filter_complex',f'[0:v]scale={w}:{height}:flags=bicubic,setsar=1[l];[1:v]scale={w}:{height}:flags=bicubic,setsar=1[r];[l][r]hstack=inputs=2','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','2','-preset','veryfast','-crf','18','-movflags','+faststart',str(pair)]
 subprocess.run(cmd,check=True)
 f=video(pair);count=0;assert abs(f.get(5)-hz)<.001
 while f.grab():count+=1
 f.release();assert count==n
 write(qa,dict(id=k,frames_read=n,paired_count=count,hz=hz,source_vs_synced_mean_8bit=np.mean(err),source_vs_synced_max_8bit=max(err),worst_frame=int(np.argmax(err)),compare_size=[128,96],source_file='full continuous original' if k=='polish'else v['sources'][0],width=w0,height=h0))
 print(k,'mae',round(np.mean(err),2),round(max(err),2),n,flush=True)
def safe(k):
 try:make(k)
 except Exception:
  import traceback;print('FAILED',k,flush=True);traceback.print_exc()
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(safe,sys.argv[1:]or sorted(t.parent.name for t in S.glob('*/task_analysis.json'))))
