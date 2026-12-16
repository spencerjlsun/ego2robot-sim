"""Rebuild both outcome gates directly from the two simulation states."""
from pathlib import Path
import json,csv,sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from run_exp1_scale import faults,read,manifest,EPISODES,RESULTS
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def headline():
 data=[];actions=[]
 for row in manifest():
  eid=row['episode_id'];d=EPISODES/eid;a=read(d/'result.json');h=read(d/'history.json')
  assert h[0]['metrics']==a['initial'] and [v for v in h if v['accepted']][-1]['metrics']==a['final']
  actions.extend(h[1:])
  info=dict(episode_id=eid,family=row['task_family'],robot=a['embodiment'],predicate=a['predicate'])
  for k,j in [('initial','pre'),('final','post')]:
   info['strict_'+j]=int(not faults(a[k]));info['physics_'+j]=int(a[k]['task_success'])
  data.append(info)
 with (RESULTS/'paired.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
 calls=rows(ROOT/'ledger/costs.csv');additional=rows(ROOT/'experiments/exp4_costs.csv')
 assert len(set(a['call_id']for a in calls+additional))==len(calls+additional)
 out=dict(n=len(data),rounds=len(actions),accepted=sum(a['accepted']for a in actions),**{k:sum(x[k]for x in data)for k in ['strict_pre','strict_post','physics_pre','physics_post']})
 for name,group in [('',calls),('total_',calls+additional)]:
  for k,j in [('est_cost_usd','usd'),('total_tokens','tokens'),('uncached_input_tokens','uncached'),('cached_input_tokens','cached'),('output_tokens','generated'),('elapsed_s','api_s')]:
   n=sum(float(c[k] or 0)for c in group)
   out[name+j]=int(n) if n==int(n) else round(n,8)
  assert abs((8*out[name+'uncached']+.4*out[name+'cached']+40*out[name+'generated'])/1e6-out[name+'usd'])<.00001
  out[name+'attempts']=len(group);out[name+'metered']=sum(bool(x['total_tokens'])for x in group)
 for k in ['physics','strict']:
  out[k+'_paired']=[int(sum(r[k+'_pre']==i and r[k+'_post']==j for r in data))for i,j in [(0,0),(0,1),(1,0),(1,1)]]
 out.update(native_scale=read(RESULTS/'native_scale.json'),exp2_native=read(RESULTS/'exp2_native_summary.json'),extra_tokens=0,extra_usd=0)
 return out
if __name__=='__main__':
 a=headline()
 (RESULTS/'headline.json').write_text(json.dumps(a,indent=2))
 print({k:v for k,v in a.items()if not isinstance(v,dict)})
