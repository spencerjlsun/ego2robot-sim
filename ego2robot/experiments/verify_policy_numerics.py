"""Replay all Adam updates on the stored examples, with numerical instrumentation."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter
from bench import RESULTS, write, dump, np
import policy

class Monitor:
    """Count BLAS status events separately from non-finite tensor values."""
    def __init__(self):
        self.products=0
        self.gradient_tensors=0
        self.references=0
        self.max_error=0.
        self.max_abs_product=0.
        self.max_abs_gradient=0.
        self.max_abs_weight=0.
        self.flags=Counter()
    def status(self,message,flag):
        self.flags[message]+=1
    def multiply(self,a,b):
        product=np.matmul(a,b)
        assert np.isfinite(product).all()
        self.max_abs_product=max(self.max_abs_product,float(np.max(np.abs(product))))
        # Check all products on three updates and every sampled inference.
        if self.products//8 in (0,899,1799) or a.ndim==1:
            ref=np.einsum('...i,ij->...j',a,b,optimize=False)
            assert np.allclose(product,ref,rtol=1e-11,atol=1e-11)
            self.max_error=max(self.max_error,float(np.abs(product-ref).max()))
            self.references+=1
        self.products+=1
        return product
    def optimizer(self,t,gradient,first,second,weight):
        assert all(np.isfinite(a).all() for a in (gradient,first,second,weight))
        assert second.min()>=0.
        self.max_abs_gradient=max(self.max_abs_gradient,float(abs(gradient).max()))
        self.max_abs_weight=max(self.max_abs_weight,float(abs(weight).max()))
        self.gradient_tensors+=1

def check(eid,index,j):
    folder=policy.CACHE/eid
    with np.load(folder/'demonstrations.npz') as data:
        start=min(2,index)
        x,y=[np.concatenate(data[k][start:start+policy.COUNTS[index]]) for k in ('x','y')]
    seed=policy.SEEDS[j]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    monitor=Monitor()
    previous=np.seterrcall(monitor.status)
    try:
        with np.errstate(over='call',invalid='call',divide='call'):
            output=policy.train(x,y,seed,monitor)
            assert monitor.products==1800*8 and monitor.gradient_tensors==1800*6
            with np.load(folder/f'model_{index}_{j}.npz') as saved:
                assert len(saved.files)==len(output)==10
                assert all(np.array_equal(saved[k],a) for k,a in zip(saved.files,output))
            xm,xs,ym,ys,w,b,u,c,h,e=output
            assert min(xs)>=.035 and min(ys)>=1e-5
            for z in x[np.linspace(0,len(x)-1,20,dtype=int)]:
                act=monitor.multiply
                l=np.tanh(act(np.clip((z-xm)/xs,-4,4),w)+b)
                delta=ym+ys*(act(np.tanh(act(l,u)+c),h)+e)
                assert np.isfinite(delta).all()
    finally:
        np.seterrcall(previous)
    assert monitor.references==84
    return dict(episode_id=eid,regime=index,training_seed=seed,identical_model=True,
                updates=1800,gradient_tensors=monitor.gradient_tensors,
                training_products=1800*8,inference_products=60,independent_checks=monitor.references,
                max_abs_gradient=monitor.max_abs_gradient,max_abs_product=monitor.max_abs_product,
                max_abs_weight=monitor.max_abs_weight,max_reference_discrepancy=monitor.max_error,
                reported_blas_flags=sum(monitor.flags.values()),nonfinite_tensors=0)

def main():
    if not __debug__:
        raise RuntimeError('Run verification without Python optimization.')
    start=perf_counter()
    t0=datetime.now(timezone.utc).isoformat()
    rows=[]
    for eid in policy.TASKS:
        for r in range(4):
            for j in range(3):
                rows.append(check(eid,r,j))
        print(eid,len(rows),round(perf_counter()-start,2),flush=True)
    assert len(rows)==60
    write('exp5_numerical_checks',rows)
    out=dict(models=len(rows),numpy=np.__version__,start_utc=t0,end_utc=datetime.now(timezone.utc).isoformat(),
             api_usd=0,tokens=0,wall_s=perf_counter()-start,identical_models=sum(r['identical_model'] for r in rows),
             comparison='All saved tensors must match exactly. Independent unoptimized einsum checks cover '
             'all matrix products on updates 1, 900 and 1800, plus 20 policy evaluations per model.')
    for k in ('updates','gradient_tensors','training_products','inference_products','independent_checks',
              'reported_blas_flags','nonfinite_tensors'):
        out[k]=sum(r[k] for r in rows)
    for k in ('max_abs_gradient','max_abs_product','max_abs_weight','max_reference_discrepancy'):
        out[k]=max(r[k] for r in rows)
    dump(RESULTS/'exp5_numerical_checks.json',out)
    print(out)

if __name__=='__main__':
    main()
