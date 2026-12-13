"""Offline TANTRA-based timing-prediction comparison on saved public arrays.

Reimplementation of the published 32-unit LSTM, 8-unit ReLU, sigmoid output
architecture; window three, Adam 0.001, MSE. The input normalization,
validation checkpoint selection, and noncompressing budget projection below are
explicit adaptations for the benchmark's integer completion-delay threat set.
No network transmission is performed.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from run_experiments import load
from flowbound.core import apply_delay,monitor
OUT=Path('results/revision_learned');OUT.mkdir(exist_ok=True)
BUDGETS=[10000,50000,100000,200000,500000,1000000]
class Predictor(nn.Module):
 def __init__(self):
  super().__init__();self.lstm=nn.LSTM(3,32,batch_first=True);self.out=nn.Sequential(nn.Linear(32,8),nn.ReLU(),nn.Linear(8,1),nn.Sigmoid())
 def forward(self,x):return self.out(self.lstm(x)[0][:,-1]).squeeze(-1)
def windows(rows,gscale,lscale):
 X=[];y=[]
 for r in rows:
  gaps=np.r_[0,np.diff(r['times'])];l=np.abs(r['lengths'])
  features=np.c_[np.r_[0,gaps[:-1]]/gscale,np.r_[l[0],l[:-1]]/lscale,l/lscale]
  for k in range(1,len(l)):
   w=features[max(0,k-2):k+1];w=np.pad(w,((3-len(w),0),(0,0)))
   X.append(w);y.append(gaps[k]/gscale)
 return torch.tensor(np.array(X),dtype=torch.float32),torch.tensor(y,dtype=torch.float32)
def predict_all(net,rows,device,gscale,lscale):
 # Sequential prediction uses previously generated gaps, not future timestamps.
 nmax=max(len(r['times']) for r in rows);out=np.zeros((len(rows),nmax));history=np.zeros((len(rows),3,3),np.float32)
 lengths=np.zeros((len(rows),nmax));gaps=np.zeros_like(lengths)
 for i,r in enumerate(rows):lengths[i,:len(r['times'])]=np.abs(r['lengths']);gaps[i,1:len(r['times'])]=np.diff(r['times'])
 with torch.no_grad():
  for k in range(nmax):
   previous=np.zeros(len(rows)) if k==0 else out[:,k-1]
   current=np.c_[previous/gscale,lengths[:,max(0,k-1)]/lscale,lengths[:,k]/lscale]
   history[:,:-1]=history[:,1:];history[:,-1]=current
   value=net(torch.tensor(history,device=device)).cpu().numpy()*gscale
   out[:,k]=np.maximum(gaps[:,k],value) if k else 0
 return out

def main():
 torch.set_num_threads(2);rows=load('TIISSRC23');train=[r for r in rows if r['split']=='train' and not r['label']];valid=[r for r in rows if r['split']=='valid' and not r['label']];test=[r for r in rows if r['split']=='test']
 gscale=float(max(np.diff(r['times']).max() for r in train));lscale=float(max(np.abs(r['lengths']).max() for r in train))
 X,Y=windows(train,gscale,lscale);VX,VY=windows(valid,gscale,lscale)
 device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');X=X.to(device);Y=Y.to(device);VX=VX.to(device);VY=VY.to(device)
 manifests=[];results=[]
 for seed in [17,29,43]:
  torch.manual_seed(seed);np.random.seed(seed);net=Predictor().to(device);opt=torch.optim.Adam(net.parameters(),lr=.001);best=float('inf');best_state=None;history=[];st=time.perf_counter()
  for epoch in range(30):
   net.train();perm=torch.randperm(len(X));losses=[]
   for ids in perm.split(2048):
    opt.zero_grad();loss=((net(X[ids])-Y[ids])**2).mean();loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
   net.eval()
   with torch.no_grad():vl=float(((net(VX)-VY)**2).mean().cpu())
   history.append({'epoch':epoch+1,'train_mse':float(np.mean(losses)),'validation_mse':vl})
   if vl<best:best=vl;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_epoch=epoch+1
  train_s=time.perf_counter()-st;net.load_state_dict(best_state);net.eval();torch.save(best_state,OUT/f'lstm_{seed}.pt')
  st=time.perf_counter();proposed=predict_all(net,test,device,gscale,lscale);prediction_s=time.perf_counter()-st
  for tau in [100000,5000000]:
   z=np.load(Path('results/revision/models')/f'TIISSRC23_s0_rf_17_refit_{tau}.npz');model=tuple(z[k] for k in ['feature','threshold','left','right','leaf']);K=int(z['alarm'])
   st=time.perf_counter()
   for i,r in enumerate(test):
    ng=len(r['times'])-1;desired=np.maximum(0,proposed[i,1:ng+1]-np.diff(r['times']));total=float(desired.sum());clean=int(monitor(r['times'],r['lengths'],tau,K,*model)[0])
    for B in BUDGETS:
     ds=np.floor(desired*min(1.,B/total)).astype(np.int64) if total else np.zeros(ng,np.int64)
     assert ds.sum()<=B and np.all(ds>=0)
     alarm=int(monitor(apply_delay(r['times'],ds),r['lengths'],tau,K,*model)[0])
     results.append({'id':r['id'],'group':r['group'],'label':r['label'],'seed':seed,'tau':tau,'budget_us':B,'clean':clean,'remains_detected':int(clean and alarm),'delay_us':int(ds.sum())})
   print('timing predictor',seed,tau,'evaluated',len(test),flush=True)
  manifests.append({'seed':seed,'device':str(device),'training_seconds':train_s,'prediction_seconds':prediction_s,'training_windows':len(X),'validation_windows':len(VX),'best_epoch':best_epoch,'gap_scale_us':gscale,'length_scale':lscale,'epochs':history})
 (OUT/'records.jsonl').write_text('\n'.join(json.dumps(x) for x in results)+'\n');(OUT/'training.json').write_text(json.dumps(manifests,indent=2));print('Done',len(results),flush=True)
if __name__=='__main__':main()
