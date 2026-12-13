"""Independent exhaustive checks of certificate optimality and witness validity."""
import sys,json,time,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import *

def compositions(total,parts):
    if parts==0:
        if total==0:yield ()
    elif parts==1:yield (total,)
    else:
        for v in range(total+1):
            for rest in compositions(total-v,parts-1):yield (v,)+rest

def python_monitor(times,lengths,tau,alarm,model):
    starts=[0]+[i for i in range(1,len(times)) if times[i]-times[i-1]>=tau]+[len(times)]
    fs,th,le,ri,va=model
    for a,b in zip(starts[:-1],starts[1:]):
        ll=[int(x) for x in lengths[a:b]];ab=[abs(x) for x in ll];n=len(ll)
        x=[n,sum(ab),min(ab),max(ab),sum(ab)//n,sum(x>0 for x in ll),sum(x for x in ll if x>0),sum(x*x for x in ab)//n,int(times[b-1]-times[a])]
        x += [x[8]//max(1,n-1),n*1000000//(x[8]+1),sum(ab)*1000000//(x[8]+1)]
        count=0
        for t in range(len(fs)):
            k=0
            while fs[t,k]>=0:k=int(le[t,k] if x[fs[t,k]]<=th[t,k] else ri[t,k])
            count+=int(va[t,k])
        if count>=alarm:return True
    return False

def main(cases=1600,budget=8):
    rng=np.random.default_rng(31991);X=[];y=[]
    for _ in range(3000):
        n=int(rng.integers(1,8));ll=rng.integers(-8,9,n,dtype=np.int64);tt=np.cumsum(rng.integers(0,7,n,dtype=np.int64));tt-=tt[0]
        x=segment_features(ll,0,n-1,int(tt[-1]));X.append(x)
        y.append(int((x[0]>=3 and x[8]<12) or (x[4]>5 and x[8]>8) or (x[5]==1 and x[1]<10)))
    clf=RandomForestClassifier(n_estimators=7,max_depth=5,random_state=9).fit(X,y);model=pack_forest(clf)
    checked=0;feasible=0;begin=time.perf_counter()
    for case in range(cases):
        n=int(rng.integers(1,7));ll=rng.integers(-8,9,n,dtype=np.int64);tt=np.cumsum(rng.integers(0,7,n,dtype=np.int64));tt-=tt[0];tau=int(rng.integers(2,8));alarm=int(rng.integers(1,7*65535+1))
        c=certify(tt,ll,tau,alarm,model,True);observed=None
        for b in range(budget+1):
            for ds in compositions(b,n-1):
                altered=tt+np.r_[0,np.cumsum(ds,dtype=np.int64)] if n>1 else tt
                checked+=1
                if not python_monitor(altered,ll,tau,alarm,model):observed=b;break
            if observed is not None:break
        assert (observed==c['radius']) if observed is not None else (c['radius']>budget),(case,c,observed)
        assert c['radius']<=c['fixed_radius'] and c['radius']<=c['split_radius']
        if c['radius']<INF:
            feasible+=1
            assert not python_monitor(apply_delay(tt,np.array(c['delays'],np.int64)),ll,tau,alarm,model)
    out={'cases':cases,'exhaustive_schedules':checked,'finite_witnesses':feasible,'discrepancies':0,'budget_ticks':budget,'seed':31991,'seconds':time.perf_counter()-begin}
    Path('results').mkdir(exist_ok=True);Path('results/exhaustive_checks.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
