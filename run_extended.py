"""Detector-size sensitivity, serial/parallel latency, and exact MPS scoring checks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import json,time,resource,platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from run_experiments import load,fit,evaluate_record
from run_baselines import read_model
from flowbound.core import *

def main():
 cfg=json.loads(Path('configs/main.json').read_text());rows=load('TIISSRC23');test=[r for r in rows if r['split']=='test'];out={'sensitivity':[],'scaling':[],'workers':[],'serial':[]}
 for tau in [100000,5000000]:
  for trees,depth in [(16,4),(32,6),(64,8)]:
   model,alarm,meta=fit(rows,tau,17,cfg,trees=trees,depth=depth)
   with ThreadPoolExecutor(8) as pool: rr=list(pool.map(lambda r:evaluate_record(r,tau,alarm,model,'TIISSRC23',17,f't{trees}d{depth}'),test))
   mal=[r for r in rr if r['label']];ben=[r for r in rr if not r['label']]
   out['sensitivity'].append({'tau':tau,'trees':trees,'depth':depth,'tpr':np.mean([r['clean'] for r in mal]),'fpr':np.mean([r['clean'] for r in ben]),'certified':np.mean([r['radius']>tau for r in mal]),'fixed':np.mean([r['fixed_radius']>tau for r in mal]),'split':np.mean([r['split_radius']>tau for r in mal])})
 for ds in cfg['datasets']:
  tt=[r for r in load(ds) if r['split']=='test']
  for tau in [100000,5000000]:
   model,alarm=read_model(ds,tau,17);certify(tt[0]['times'],tt[0]['lengths'],tau,alarm,model)
   timings=[]
   for r in tt:
    st=time.perf_counter_ns();certify(r['times'],r['lengths'],tau,alarm,model);timings.append((time.perf_counter_ns()-st)/1e6)
   out['serial'].append({'dataset':ds,'tau':tau,'n':len(tt),'median_ms':float(np.median(timings)),'p95_ms':float(np.quantile(timings,.95)),'total_seconds':sum(timings)/1000})
 model,alarm=read_model('TIISSRC23',100000,17)
 for workers in [1,2,4,8,12]:
  elapsed=[]
  for rep in range(3):
   st=time.perf_counter()
   with ThreadPoolExecutor(workers) as pool: list(pool.map(lambda r:certify(r['times'],r['lengths'],100000,alarm,model),test))
   elapsed.append(time.perf_counter()-st)
  out['workers'].append({'workers':workers,'seconds':elapsed,'median_seconds':float(np.median(elapsed))})
 base=next(r for r in sorted(test,key=lambda r:r['id']) if len(r['times'])==100 and r['label'])
 for n in [25,50,100,200,400,800]:
  lengths=np.resize(base['lengths'],n);gaps=np.resize(np.diff(base['times']),n-1);gaps=np.minimum(gaps,99999);times=np.r_[0,np.cumsum(gaps)]
  elapsed=[]
  for _ in range(7):
   st=time.perf_counter();result=certify(times,lengths,100000,alarm,model);elapsed.append(time.perf_counter()-st)
  out['scaling'].append({'n':n,'median_ms':1000*float(np.median(elapsed)),'min_ms':1000*min(elapsed),'max_ms':1000*max(elapsed),'radius':result['radius'],'source':base['id']})
 # GPU is tested on an exactly equivalent batched integer scoring task.
 try:
  import torch
  torch.set_num_threads(8);N=131072
  X0=np.array([segment_features(r['lengths'],0,len(r['lengths'])-1,int(r['times'][-1])) for r in test]);X=np.tile(X0,(int(np.ceil(N/len(X0))),1))[:N].copy()
  score_batch(X[:2],*model);st=time.perf_counter();cpu=score_batch(X,*model);cpu_seconds=time.perf_counter()-st
  M=[torch.as_tensor(a,device='mps',dtype=torch.int64) for a in model];XX=torch.as_tensor(X,device='mps',dtype=torch.int64)
  def score_gpu():
   chunks=[]
   for xx in XX.split(16384):
    fs,th,le,ri,va=M;ts=torch.arange(fs.shape[0],device='mps')[None,:];nodes=torch.zeros((len(xx),fs.shape[0]),dtype=torch.int64,device='mps');rs=torch.arange(len(xx),device='mps')[:,None]
    for _ in range(7):
     ff=fs[ts,nodes];go=xx[rs,torch.clamp(ff,min=0)]<=th[ts,nodes];nxt=torch.where(go,le[ts,nodes],ri[ts,nodes]);nodes=torch.where(ff>=0,nxt,nodes)
    chunks.append(va[ts,nodes].sum(dim=1))
   return torch.cat(chunks)
  score_gpu();torch.mps.synchronize();st=time.perf_counter();gpu=score_gpu();torch.mps.synchronize();gpu_seconds=time.perf_counter()-st
  diffs=int(np.count_nonzero(cpu!=gpu.cpu().numpy()));assert diffs==0
  out['mps']={'records':N,'integer_discrepancies':diffs,'cpu_seconds':cpu_seconds,'mps_seconds':gpu_seconds,'torch':torch.__version__,'max_allocated_bytes':int(torch.mps.driver_allocated_memory()),'task':'batched integer forest scoring, excluding transfer'}
 except Exception as e:out['mps']={'available':False,'reason':str(e)}
 out['peak_rss_bytes']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);out['platform']=platform.platform()
 Path('results/extended.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
