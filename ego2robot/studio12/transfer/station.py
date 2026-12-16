"""Matched static IIWA installation sweep, at the source clock.
Translations move each base rearwards along its local X axis.
No object, camera, hand or desired world TCP trajectory is moved.
"""
from measure import *
DISTANCES=(0.,.05,.10,.15,.20)
def relocate(c,distance):
 mounts=json.loads(c.cal)
 for i,m in enumerate(mounts):
  delta=np.array(m['R_world_from_base'])[:,0]*distance
  c.base[i]-=delta
  m['t_world_from_base_m']=c.base[i].tolist()
 c.cal=json.dumps(mounts)
def run(args):
 source,out,k,save=args
 t=time.perf_counter();rows=[]
 for setback in DISTANCES:
  c=Clip(source/k)
  relocate(c,setback)
  c.use('iiwa')
  options=[evaluate(c,[180]*c.na)]
  if not options[0][0]['motion_pass']:options.append(evaluate(c,[0]*c.na))
  row,obs,rot,turns,branch=min(options,key=lambda v:score(v[0]))
  rows.append(dict(**info(c),setback_m=setback,pad_deg=turns[0],**row))
  if save and setback==.15:
   np.savez_compressed(out/'states'/f'{c.k}_iiwa_150.npz',qpos=obs[0],pad_deg=turns[0])
 print(k,round(time.perf_counter()-t,2),''.join(str(int(v['motion_pass']))for v in rows),flush=True)
 return rows
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--source',type=Path,default=SOURCE)
 p.add_argument('--out',type=Path,default=ROOT/'results/study12/transfer')
 p.add_argument('--workers',type=int,default=3)
 p.add_argument('--save',action='store_true')
 args=p.parse_args();source=args.source;out=args.out
 keys=sorted(v['id']for v in read(source/'manifest.json')['tasks'])
 if args.save:(out/'states').mkdir(exist_ok=True)
 t=time.time()
 with ProcessPoolExecutor(max_workers=args.workers)as pool:
  results=list(pool.map(run,[(source,out,k,args.save)for k in keys]))
 rows=sum(results,[])
 base={r['id']:r for r in csv.DictReader((out/'transfer.csv').open())if r['protocol']=='fixed'and r['robot']=='iiwa'}
 for r in rows:
  if not r['setback_m']:
   b=base[r['id']]
   assert r['motion_pass']==(b['motion_pass']=='True') and abs(r['max_tcp_mm']-float(b['max_tcp_mm']))<1e-8,(r,b)
 report=dict(start_epoch=t,end_epoch=time.time(),wall_s=time.time()-t,workers=args.workers,
     protocol='Static setback along each base negative X axis. World targets, object paths, finger schedules, orientation plane and frame times stay fixed. Both arms, if present, receive the same setback along their own X axes. One constant 180-degree pad exchange is allowed for each sequence.',stations=[])
 for i,dist in enumerate(DISTANCES):
  sub=[r for r in rows if r['setback_m']==dist]
  report['stations'].append(dict(setback_m=dist,**group(sub),
    by_family={k:group([r for r in sub if r['category']==k])for k in sorted(set(r['category']for r in sub))},
    gains=sum((not a[0]['motion_pass'])and a[i]['motion_pass']for a in results),
    losses=sum(a[0]['motion_pass']and(not a[i]['motion_pass'])for a in results)))
 report['any_station']=sum(any(r['motion_pass']for r in a)for a in results)
 table(out/'station.csv',rows);write(out/'station.json',report)
 print('IIWA stations',[(h['setback_m'],h['passed'])for h in report['stations']],report['wall_s'])
if __name__=='__main__':main()
