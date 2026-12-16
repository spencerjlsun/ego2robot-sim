"""Extract two contiguous clips, keep reference frames and build camera-locked plates.
Run with no arguments to recompute the plates offline. To re-extract pass
--input1 recording1.mp4 --input2 file-004.mp4 or use --fetch TEMP_DIRECTORY.
"""
from pathlib import Path
import time,hashlib,subprocess,sys,json,argparse
import cv2 as cv,numpy as np,imageio_ffmpeg as ff
cv.setNumThreads(2)
ROOT=Path(__file__).resolve().parent
sets=[
 ('HoyerChou/EgocentricVideos','81efb2a752042805b26e6e24b0d36cc4a1c226b6','2026-01-05_19-57-25-bimanual-place.mp4','Apache-2.0',3200,3272,3200),
 ('galafinger/factory-egocentric-sample','f242f19cd53d63b6ea8eb161780d7d1887f179e5','videos/observation.images.head_left/chunk-000/file-004.mp4','CC BY 4.0',2456,2540,2583)]
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as z:
  for q in iter(lambda:z.read(1<<20),b''):h.update(q)
 return h.hexdigest()
def plate(k,im):
 # Fill only the selected region of the working surface. Keep source edges and lettering.
 mask=np.zeros((720,1280),np.uint8)
 def fill(p):cv.fillPoly(mask,[np.int32(p)*2],255)
 if k==1:
  fill([[251,48],[431,48],[453,133],[423,173],[386,187],[399,226],[398,286],[356,310],[276,306],[246,273],[251,210],[271,174],[248,135]])
 else:
  fill([[38,247],[53,216],[251,182],[274,219],[256,272],[195,281],[104,287],[45,273]])
  fill([[119,360],[160,330],[236,284],[296,291],[316,317],[298,360]])
  fill([[352,320],[361,299],[381,273],[393,254],[429,247],[450,260],[476,285],[554,349],[562,360],[406,360]])
 # Low frequency inpainting plus high-frequency sensor grain from a clean worktop patch
 q=cv.resize(im,(320,180),interpolation=cv.INTER_AREA)
 m=cv.resize(mask,(320,180),interpolation=cv.INTER_NEAREST)
 repaired=cv.inpaint(q,cv.dilate(m,np.ones((3,3),np.uint8)),4,cv.INPAINT_NS)
 repaired=cv.GaussianBlur(cv.resize(repaired,(1280,720),interpolation=cv.INTER_CUBIC),(0,0),6).astype(np.float32)
 if k==1:
  # Cover cast shadows of the original basket with a continuous pale work surface.
  y,x=np.mgrid[0:720,0:1280];gradient=1.0-.00022*(x-664)+.019*np.cos((y-265)/140)
  repaired=gradient[:,:,None]*np.array([195.,192.,157.])
  cv.fillConvexPoly(mask,np.int32([[251,43],[430,43],[457,219],[443,312],[244,313],[233,226]])*2,255)
 if k==2:
  # Remove the operator sleeve against the near conveyor edge.
  q=cv.resize(im,(320,180),interpolation=cv.INTER_AREA)
  fill([[345,302],[392,252],[442,251],[531,322],[582,360],[408,360]])
  mm=cv.resize(mask,(320,180),interpolation=cv.INTER_NEAREST)
  repaired=cv.GaussianBlur(cv.resize(cv.inpaint(q,mm,4,cv.INPAINT_NS),(1280,720),interpolation=cv.INTER_CUBIC),(0,0),4).astype(np.float32)
 repaired+=np.random.default_rng(1).normal(0,1.3,(720,1280,1))
 a=cv.GaussianBlur(mask,(31,31),6).astype(np.float32)[:,:,None]/255
 return np.uint8(np.clip(im*(1-a)+repaired*a,0,255)),mask
def run(k,src=None,temp=None):
 h,rev,f,license,a,b,ref=sets[k-1]
 url=f'https://huggingface.co/datasets/{h}/resolve/{rev}/{f}'
 folder=ROOT/f'{k:02d}'/'source';folder.mkdir(parents=True,exist_ok=True)
 if temp:
  src=Path(temp)/Path(f).name;src.parent.mkdir(exist_ok=True,parents=True)
  subprocess.run(['curl','-fL','--retry','3',url,'-o',str(src)],check=True)
 tic=time.perf_counter()
 if src:
  cap=cv.VideoCapture(str(src));assert cap.get(5)==30
  enc=ff.write_frames(str(folder/'clip.mp4'),(1280,720),fps=30,macro_block_size=1,codec='libx264',pix_fmt_in='bgr24',output_params=['-crf','14','-threads','2','-movflags','+faststart']);enc.send(None)
  cap.set(1,a)
  for i in range(a,b+1):
   ok,im=cap.read();assert ok
   enc.send(cv.resize(im,(1280,720),interpolation=cv.INTER_AREA))
  enc.close()
  cap.set(1,ref);im=cv.resize(cap.read()[1],(1280,720),interpolation=cv.INTER_AREA)
  cv.imwrite(str(folder/'reference.png'),im)
  report=dict(dataset=h,url=url,license=license,sha256_original=sha(src),original_hw=[int(cap.get(4)),int(cap.get(3))],fps=30,original_frames=int(cap.get(7)),start_frame=a,end_frame_inclusive=b,reference_frame=ref,clip_sha256=sha(folder/'clip.mp4'),extraction_s=time.perf_counter()-tic)
  cap.release()
 else:
  report=json.loads((folder/'source.json').read_text());im=cv.imread(str(folder/'reference.png'))
 t=time.perf_counter()
 bg,m=plate(k,im);cv.imwrite(str(folder/'background.png'),bg);cv.imwrite(str(folder/'repair.png'),m)
 v=cv.VideoCapture(str(folder/'clip.mp4'));n=0
 while v.grab():n+=1
 assert n==b-a+1 and v.get(5)==30 and sha(folder/'clip.mp4')==report['clip_sha256']
 report.update(plate_and_check_s=time.perf_counter()-t,repair_fraction=float((m>0).mean()),clip_frames=n)
 (folder/'source.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input1');p.add_argument('--input2');p.add_argument('--fetch')
 args=p.parse_args();run(1,args.input1,args.fetch);run(2,args.input2,args.fetch)
