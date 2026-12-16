"""Evaluate endpoints and uninterrupted contact separately, then aggregate by clip."""
from stress import *
from collections import Counter
def evaluate(s,item):
 q=item['q'];v=item['v'];f=item['force'].reshape(s.steps,s.arm,2)
 st=item['stats'];sup=item['support'];d=s.ph;n=s.n
 assert np.isfinite(q).all() and np.isfinite(v).all() and q.shape==s.z['qpos'].shape
 target=[];force=[];events={}
 frame=lambda name:np.flatnonzero(d==name)
 def grip(lo,hi,a):
  pad=f[lo*32:hi*32+1,a].min(1)
  force.append(pad)
 def geo(i):
  b=9*s.arm+7*i;j=9*s.arm+6*i
  return q[:,b:b+3],Rot.from_quat(np.roll(q[:,b+3:b+7],-1,axis=1)).as_matrix(),v[:,j:j+6]
 def norm(z):return np.linalg.norm(z,axis=-1)
 if s.family=='pick':
  cx=s.m.body('obj_bin').pos[:2];half=s.m.geom('bin_bottom').size[:2]-.003
  for i,label in enumerate(['sponge','tube']):
   arm=s.targets.index('obj_'+label);p,R,w=geo(i)
   grip(frame('lift')[0]-1,frame(label+'_release')[0]-1,arm)
   extent=np.abs(R)@np.array([.051,.036,.019]) if i==0 else .048*np.abs(R[:,:,0])+.013*np.sqrt(np.maximum(0,1-R[:,:,0]**2))
   pos=p[-12:];bound=extent[-12:]
   events[label+'_inside']=(half-np.abs(pos[:,:2]-cx)-bound[:,:2]).min()>-.001
   events[label+'_support']=np.all(sup[-12:,i]&1)
   events[label+'_final_side']=p[0,1]*p[-1,1]>0
   events[label+'_settled']=norm(w[-12:,:3]).max()<.01 and norm(w[-12:,3:]).max()<.1
   events[label+'_lifted']=np.min(p[frame(label+'_transfer'),2]-extent[frame(label+'_transfer'),2])>2*s.m.geom('bin_x0').size[2]+.01
   target.append(norm(p[-1]-s.z['qpos'][-1,18+i*7:21+i*7]))
 elif s.family=='reorient':
  p,R,w=geo(0);carry=np.where(np.isin(d,['lift','carry','turn','lower']))[0]
  grip(carry[0],carry[-1],0)
  events=dict(upright=R[-12:,2,2].min()>.999,inside=abs(p[-1,0]-.521)<.053 and abs(p[-1,1])<.103,
    seated=np.all(sup[-12:,0]&1) and abs(p[-1,2]-.004)<.001,lifted=p[:,2].max()>.113,stable=norm(p[-12:]-p[-1]).max()<.0005)
  target.append(norm(p[-1]-s.z['qpos'][-1,9:12]))
 else:
  p,R,w=geo(0);yaw=np.degrees(np.arctan2(R[:,1,0],R[:,0,0]))
  events=dict(upright=R[:,2,2].min()>np.cos(np.deg2rad(8)),settled=norm(w[-8:,:3]).max()<.01)
  for key in ['transfer','return']:
   t=frame(key)
   if not len(t):continue
   for a in range(2):grip(t[0],t[-1],a)
   events[key+'_raised']=p[t,2].min()>.092
  def resting(name,indices,i,flag):
   x,y,angle=s.plan['poses'][i];delta=norm(p[indices,:2]-[x,y])
   events[name+'_pose']=delta.max()<.009 and np.abs(yaw[indices]-angle).max()<4
   events[name+'_support']=np.all(sup[indices,0]&flag)
   target.append(delta.max())
  resting('desk',frame('withdraw')[-11:],1,2)
  if s.plan['trip']:resting('basket',slice(-12,None),2,1)
  for i,name in [(1,'sponge'),(2,'tube')]:
   y,_,_=geo(i);local=np.einsum('nij,ni->nj',R,y-p)
   events[name+'_retained']=(abs(local[:,:2])<np.array([.058,.077])).all() and (local[:,2]>.012).all() and (local[:,2]<.038).all()
   events[name+'_supported']=np.all(sup[-8:,i]&4)
 events['released']=f[-8*32:].max()<.01
 active=np.concatenate(force);ok=all(events.values())
 diagnostics=dict(continuous=(active>.01).all(),overlap=st[0]<=.003,allowed=st[1]==0,kinematic=bool(item.get('kinematic',True)))
 return dict(task=int(ok),continuous=int(diagnostics['continuous']),strict=int(ok and all(diagnostics.values())),loaded_contact_fraction=np.mean(active>.01),min_pad_N=active.min(),peak_overlap_mm=st[0]*1000,unexpected_robot_contacts=int(st[1]),max_endpoint_error_mm=1000*max(target),failure='|'.join(k for k,v in {**events,**diagnostics}.items()if not v))
def recalc(out,ids,mode,allow_partial=False):
 rows=[];parity=[]
 for index in ids:
  k=choose()[index];p=out/'raw'/mode/k
  if not (p/('29.npz'if mode=='fixed'else '04.npz')).exists() and allow_partial:continue
  s=Scene(k);par=read(p/'parity.json')
  assert par['sha256']==s.digest and par['qpos_max_delta']<1e-5
  if mode=='fixed':
   with np.load(p/'nominal.npz')as f:
    nom=evaluate(s,f)
    if not nom['strict']:raise ValueError((k,'nominal fail',nom))
    par.update(nominal_pass=nom['task'],nominal_strict=nom['strict'])
  parity.append(par)
  for j,(delta,mass,friction)in enumerate(draws(s,5000+index)):
   if mode=='shifted'and j>=5:break
   with np.load(p/('%02d.npz'%j))as f:
    assert np.array_equal(f['dx'],delta) and f['mass']==mass and f['friction']==friction
    q=evaluate(s,f)
    rows.append(dict(id=k,family=s.family,mode=mode,seed=5000+index,draw=j,dx_mm=1000*delta[0,0],dy_mm=1000*delta[0,1],second_dx_mm=1000*delta[1,0]if s.family=='pick'else None,second_dy_mm=1000*delta[1,1]if s.family=='pick'else None,mass_scale=mass,friction_scale=friction,**q,rollout_s=float(f['elapsed_s']),max_fk_error_mm=float(f.get('max_fk_error_mm',0)),max_fk_error_rad=float(f.get('max_fk_error_rad',0)),max_joint_rad_s=float(f.get('max_joint_rad_s',abs(s.cmd[1][:,:7*s.arm]).max()))))
  print(k,sum(r['task']for r in rows[-30:]),sum(r['strict']for r in rows[-30:]),flush=True)
 return rows,parity
def summarize(records):
 rows=[]
 for mode in sorted(set(r['mode']for r in records)):
  selected=[r for r in records if r['mode']==mode]
  for family in ['all']+FAMILIES:
   subset=[r for r in selected if family=='all'or r['family']==family]
   if not subset:continue
   rows.append(dict(mode=mode,family=family,clips=len(set(r['id']for r in subset)),trials=len(subset),task=sum(r['task']for r in subset),strict=sum(r['strict']for r in subset),continuous=sum(r['continuous']for r in subset),within_overlap=sum(r['peak_overlap_mm']<=3 for r in subset),no_unexpected=sum(r['unexpected_robot_contacts']==0 for r in subset),mean_contact_fraction=np.mean([r['loaded_contact_fraction']for r in subset])))
 return rows
def paired(records):
 keep={r['id']for r in records if r['mode']=='shifted'}
 ids=sorted(keep);group={}
 for mode in ['fixed','shifted']:
  val=[r for r in records if r['mode']==mode and r['id']in keep and r['draw']<5]
  val.sort(key=lambda x:(x['id'],x['draw']));group[mode]=val
 a,b=group.values()
 assert len(a)==len(b)==len(keep)*5
 assert all((u['id'],u['draw'],u['mass_scale'],u['friction_scale'])==(v['id'],v['draw'],v['mass_scale'],v['friction_scale']) for u,v in zip(a,b))
 draws=np.random.default_rng(20261216).integers(0,len(ids),(10000,len(ids)));results=[]
 for target in ['task','strict','continuous']:
  diff=np.array([v[target]-u[target]for u,v in zip(a,b)]).reshape(len(ids),5)
  means=diff.mean(axis=1)[draws].mean(axis=1)*100
  lo,hi=np.quantile(means,[.025,.975])
  results.append(dict(metric=target,clips=len(ids),draws=len(a),fixed=sum(x[target]for x in a),shifted=sum(x[target]for x in b),gains=int((diff==1).sum()),losses=int((diff==-1).sum()),delta_pp=100*diff.mean(),lo_pp=lo,hi_pp=hi,bootstrap='10,000 paired resamples by clip, conditional on these recordings'))
 return results
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--partial',action='store_true');a.add_argument('--shifted',nargs='*',type=int);args=a.parse_args()
 rows,parity=recalc(OUT,range(24),'fixed',args.partial)
 summary=dict(parity=parity)
 if args.shifted is not None:
  e,p=recalc(OUT,args.shifted or range(24),'shifted',args.partial)
  if e:rows+=e;summary.update(comparison=paired(rows),shifted_parity=p)
 summary.update(groups=summarize(rows))
 if rows:
  ending='_preview' if args.partial else ''
  table(OUT/('exp5_stress_trials'+ending+'.csv'),rows);table(OUT/('exp5_robustness'+ending+'.csv'),summary['groups'])
  if 'comparison'in summary:table(OUT/('stress_paired'+ending+'.csv'),summary['comparison'])
  write(OUT/('stress_summary'+ending+'.json'),summary)
 print(summary['groups'],summary.get('comparison'))
