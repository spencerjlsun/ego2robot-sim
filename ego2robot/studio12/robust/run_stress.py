from stress import *
if __name__=='__main__':
 OUT.mkdir(exist_ok=True,parents=True)
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=1);p.add_argument('--mode',choices=['fixed','shifted'],default='fixed')
 p.add_argument('--ids',type=int,nargs='+',default=[k+f for k in range(8)for f in [8,0,16]]);p.add_argument('--name',default='default')
 a=p.parse_args()
 start=now();t=time.monotonic();jobs=[(k,a.mode)for k in a.ids]
 record=dict(start=start,mode=a.mode,workers=a.workers,ids=a.ids)
 log=OUT/f'stress_runtime_{a.mode}_{a.name}.json';write(log,record)
 if a.workers==1:
  for j in jobs:collect(j)
 else:
  with ProcessPoolExecutor(a.workers)as pool:
   for f in as_completed([pool.submit(collect,j)for j in jobs]):f.result()
 record.update(end=now(),wall_s=time.monotonic()-t)
 write(log,record)
