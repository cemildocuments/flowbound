"""Packet-space search and one-sided smoothing over the full flow monitor."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import beta
from flowbound.core import *
from run_experiments import load

def read_model(ds,tau,seed):
    d=np.load(f'results/models/{ds}_{tau}_{seed}_standard.npz')
    return tuple(d[k] for k in ['feature','threshold','left','right','leaf']),int(d['alarm'])

def sample_attacks(t,rng,B,draws):
    p=len(t)-1;delays=np.zeros((draws,p),np.int64);g=np.diff(t)
    if p==0:return delays
    for k in range(draws):
        if k%3==0:
            weights=rng.exponential(size=p);delays[k]=np.floor(B*weights/weights.sum()).astype(np.int64)
        else:
            m=min(p,int(rng.integers(1, min(p,8)+1)))
            chosen=rng.choice(p,m,replace=False)
            w=rng.exponential(size=m);delays[k,chosen]=np.floor(B*w/w.sum()).astype(np.int64)
    delays[0]=0  # The unmodified transcript is always in the threat set.
    return delays

def evaluate(r,ds,tau,seed,cfg,model,alarm):
    rs=int.from_bytes(hashlib.sha256((r['id']+str(seed)).encode()).digest()[:8],'little');rng=np.random.default_rng(rs)
    t,l=r['times'],r['lengths'];rec={'dataset':ds,'tau':tau,'seed':seed,'id':r['id'],'label':r['label'],'category':r['category'],'packets':len(t),'search':{},'smoothing':{}}
    if r['label']:
        for ratio in [0.1,0.5,1,2,4]:
            B=int(ratio*tau);d=sample_attacks(t,rng,B,cfg['random_search_draws'])
            begin=time.perf_counter();det=monitor_batch(t,l,d,tau,alarm,*model)
            rec['search'][str(ratio)]={'evaded':int(np.any(det==0)),'seconds':time.perf_counter()-begin,'draws':len(d)}
    for ratio in cfg['smoothing_scales_timeout_ratios']:
        scale=ratio*tau;d=np.floor(rng.exponential(scale,size=(cfg['smoothing_draws'],len(t)-1))).astype(np.int64)
        begin=time.perf_counter();det=monitor_batch(t,l,d,tau,alarm,*model);elapsed=time.perf_counter()-begin
        count=int(det.sum());N=len(det);lower=float(beta.ppf(cfg['smoothing_alpha'],count,N-count+1)) if count else 0.
        R=scale*np.log(.5/(1-lower)) if lower>.5 else 0.
        # Strict integer budget: certificate holds for B < R.
        rec['smoothing'][str(ratio)]={'positive':count,'draws':N,'lower':lower,'certified_budget_max':int(np.ceil(R)-1) if R>0 else -1,'majority':int(count>N/2),'seconds':elapsed}
    return rec

def main():
    cfg=json.loads(Path('configs/main.json').read_text());begin=time.perf_counter()
    # Reference seed and two prespecified exporter regimes; all test records.
    for ds in cfg['datasets']:
        records=[r for r in load(ds) if r['split']=='test']
        for tau in [100000,cfg['primary_timeout_us']]:
            seed=17;model,alarm=read_model(ds,tau,seed)
            evaluate(records[0],ds,tau,seed,cfg,model,alarm)
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=cfg['workers']) as ex:
                out=list(ex.map(lambda r:evaluate(r,ds,tau,seed,cfg,model,alarm),records))
            Path(f'results/baselines_{ds}_{tau}.jsonl').write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in out)+'\n')
            print(ds,tau,len(out),'seconds',time.perf_counter()-start,flush=True)
    Path('results/baseline_run.json').write_text(json.dumps({'wall_seconds':time.perf_counter()-begin,'workers':cfg['workers'],'samples_per_certificate':cfg['smoothing_draws'],'confidence':1-cfg['smoothing_alpha']},indent=2))
if __name__=='__main__':main()
