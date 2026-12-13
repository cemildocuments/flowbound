"""Exhaustive independent tests of masked delays and stable-partition jitter slack."""
import sys,json,time,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_exact import compositions,python_monitor
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import segment_features,pack_forest,certify,apply_delay,INF
from flowbound.extensions import certify_constrained

def main():
 rng=np.random.default_rng(7013);X=[];ys=[]
 for _ in range(1200):
  n=int(rng.integers(1,6));l=rng.integers(-8,9,n);d=int(rng.integers(0,25));x=segment_features(l,0,n-1,d);X.append(x);ys.append(int((x[0]>=3 and d<10) or (x[4]>5 and d>8) or x[5]==1))
 model=pack_forest(RandomForestClassifier(n_estimators=5,max_depth=4,random_state=17).fit(X,ys));count=0;schedules=0;jitters=0;st=time.perf_counter()
 for case in range(320):
  n=int(rng.integers(1,5));l=rng.integers(-8,9,n);t=np.r_[0,np.cumsum(rng.integers(0,5,n-1))].astype(np.int64);tau=int(rng.integers(2,7));K=int(rng.integers(1,5*65535+1));allowed=rng.integers(0,2,n-1).astype(bool)
  for J in [0,1]:
   got=certify_constrained(t,l,tau,K,model,allowed,J,True);observed=None
   for budget in range(7):
    for ds in compositions(budget,n-1):
     ds=np.array(ds,np.int64)
     if np.any(ds[~allowed]):continue
     schedules+=1;altered=apply_delay(t,ds);g=np.diff(altered)
     if np.any((g<tau)&(g+J>=tau)):continue
     okay=True
     for eta in itertools.product(range(J+1),repeat=n-1):
      jitters+=1
      if python_monitor(apply_delay(altered,np.array(eta,np.int64)),l,tau,K,model):okay=False;break
     if okay:observed=budget;break
    if observed is not None:break
   assert got['radius']==observed if observed is not None else got['radius']>6,(case,J,got,observed)
   if got['radius']<INF:
    altered=apply_delay(t,np.array(got['delays'],np.int64))
    for eta in itertools.product(range(J+1),repeat=n-1):assert not python_monitor(apply_delay(altered,np.array(eta,np.int64)),l,tau,K,model)
   count+=1
  unrestricted=certify_constrained(t,l,tau,K,model)
  assert unrestricted['radius']==certify(t,l,tau,K,model)['radius']
 out={'cases':count,'budget_ticks':6,'nominal_schedules':schedules,'jitter_schedules':jitters,'discrepancies':0,'seconds':time.perf_counter()-st}
 p=Path('results/revision');p.mkdir(parents=True,exist_ok=True);(p/'extension_checks.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
