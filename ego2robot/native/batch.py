"""Start individual clips as their source, registration and second review become available."""
from render import *
from concurrent.futures import ProcessPoolExecutor
import traceback
def job(k):
 try:
  t=time.time();m=render(k)
  write(OUT/('run_'+k+'.json'),dict(episodes=[k],start_unix=t,wall_s=time.time()-t))
  return True
 except Exception:
  print('ERROR',k,flush=True);traceback.print_exc();return False
def main():
 p=argparse.ArgumentParser();p.add_argument('ids',nargs='*');p.add_argument('--workers',type=int,default=2);p.add_argument('--watch',action='store_true');args=p.parse_args()
 wait=set(args.ids or [k for k in CASES if not (OUT/'episodes'/k/'validation.json').is_file()])
 # Start the fixed transfer subset first so the transfer study can proceed independently.
 priority=set(read(ROOT/'inputs/exp2_native_ids.json'))
 with ProcessPoolExecutor(args.workers)as pool:
  jobs={}
  while wait or jobs:
   for task in list(jobs):
    if task.done():task.result();del jobs[task]
   ready=[k for k in wait if (ROOT/'results/exp1_episodes'/k/'result.json').exists()and (ROOT/'results/inference/review'/(k+'.json')).exists()]
   if not ready and not args.watch:break
   for k in sorted(ready,key=lambda k:(k not in priority,k not in ("hoyer_tray-05640","gridai_05-01290"),(ROOT/"results/inference/review"/(k+".json")).stat().st_mtime)):
    if len(jobs)>=args.workers:break
    wait.remove(k);jobs[pool.submit(job,k)]=k
   time.sleep(2.)
if __name__=='__main__':main()
