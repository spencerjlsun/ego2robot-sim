"""Match archived left panels to robot time from the actual frame indices."""
from pairs import *
def sync(k):
 p=S/k;data=read(p/'task_analysis.json')
 r=video(P/'expansion/08_long/source/ego_source.mp4' if k=='polish'else R/'corpus/clips'/(data['sources'][0]+'.mp4'))
 w,h=[int(r.get(i))for i in (3,4)];q=p/'retimed.mp4'
 stream=imageio_ffmpeg.write_frames(str(q),(w,h),pix_fmt_in='bgr24',pix_fmt_out='yuv420p',fps=data['hz'],codec='libx264',macro_block_size=1,quality=None,output_params=['-threads','2','-crf','16','-preset','veryfast','-movflags','+faststart'])
 stream.send(None);i=-1
 for j in np.load(p/'motion.npz')['source_frame_idx']:
  while i<j:ok,img=r.read();assert ok;i+=1
  stream.send(img)
 stream.close();r.release();q.replace(p/'human.mp4')
 make(k)
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(sync,sys.argv[1:]))
