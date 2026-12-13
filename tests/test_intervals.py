"""Independent integer-cell checks, including negative and equality thresholds."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from flowbound.core import earliest_benign,INF

def features(ll,D):
 a=[abs(int(x)) for x in ll];m=len(a);A=sum(a)
 return [m,A,min(a),max(a),A//m,sum(x>0 for x in ll),sum(max(0,int(x)) for x in ll),sum(x*x for x in a)//m,D,D//max(1,m-1),m*1000000//(D+1),A*1000000//(D+1)]
def score(x,model):
 fs,th,le,ri,va=model;out=0
 for t in range(len(fs)):
  k=0
  while fs[t,k]>=0:k=int(le[t,k] if x[fs[t,k]]<=th[t,k] else ri[t,k])
  out+=int(va[t,k])
 return out

def main():
 rng=np.random.default_rng(64201);checked=0;start=time.perf_counter()
 for case in range(1000):
  n=int(rng.integers(1,11));ll=rng.integers(-1500,1501,n);lo=int(rng.integers(0,33));hi=int(rng.integers(lo,257));nt=3;nodes=15
  fs=np.full((nt,nodes),-2,np.int64);th=np.zeros_like(fs);le=np.zeros_like(fs);ri=np.zeros_like(fs);va=rng.integers(0,65536,size=fs.shape,dtype=np.int64)
  for t in range(nt):
   for k in range(7):
    f=int(rng.integers(0,12));fs[t,k]=f;th[t,k]=features(ll,int(rng.integers(0,257)))[f]+int(rng.integers(-1,2));le[t,k]=2*k+1;ri[t,k]=2*k+2
    if case%11==0 and k==0:th[t,k]=-1
  model=(fs,th,le,ri,va);alarm=int(rng.integers(1,3*65535+1));expected=int(INF)
  for D in range(lo,hi+1):
   checked+=1
   if score(features(ll,D),model)<alarm:expected=D;break
  actual=int(earliest_benign(np.array(features(ll,lo),np.int64),lo,hi,alarm,*model));assert actual==expected,(case,actual,expected)
 out={'cases':1000,'duration_points':checked,'discrepancies':0,'seed':64201,'seconds':time.perf_counter()-start};Path('results/interval_checks.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
