"""Check the independent MILP against exhaustive schedules and FLOWBOUND."""
import sys,json,time,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import segment_features,pack_forest,certify,INF
from flowbound.milp import solve_joint
from test_exact import compositions,python_monitor

def main(cases=120,budget=8):
    rng=np.random.default_rng(18473);X=[];y=[]
    for _ in range(1400):
        n=int(rng.integers(1,8));ll=rng.integers(-8,9,n,dtype=np.int64);tt=np.cumsum(rng.integers(0,7,n,dtype=np.int64));tt-=tt[0]
        x=segment_features(ll,0,n-1,int(tt[-1]));X.append(x)
        y.append(int((x[0]>=3 and x[8]<12) or (x[4]>5 and x[8]>8) or (x[5]==1 and x[1]<10)))
    clf=RandomForestClassifier(n_estimators=7,max_depth=5,random_state=9).fit(X,y);model=pack_forest(clf)
    count=0;finite=0;begin=time.perf_counter()
    for case in range(cases):
        n=int(rng.integers(1,7));ll=rng.integers(-8,9,n,dtype=np.int64);tt=np.cumsum(rng.integers(0,7,n,dtype=np.int64));tt-=tt[0];tau=int(rng.integers(2,8));alarm=int(rng.integers(1,7*65535+1))
        c=certify(tt,ll,tau,alarm,model,True);m=solve_joint(tt,ll,tau,alarm,model,time_limit=5)
        assert m['optimal'],(case,m)
        mr=INF if m['infeasible'] else m['radius']
        assert mr==c['radius'],(case,c,m)
        found=None
        for b in range(budget+1):
            for ds in compositions(b,n-1):
                count+=1;altered=tt+np.r_[0,np.cumsum(ds,dtype=np.int64)] if n>1 else tt
                if not python_monitor(altered,ll,tau,alarm,model):found=b;break
            if found is not None:break
        assert mr==found if found is not None else mr>budget,(case,m,found)
        if mr<INF:finite+=1
    out={'cases':cases,'exhaustive_schedules':count,'finite_optima':finite,'discrepancies':0,'budget_ticks':budget,'seed':18473,'seconds':time.perf_counter()-begin}
    Path('results').mkdir(exist_ok=True);Path('results/revision_solver_tests.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
