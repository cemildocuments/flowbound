"""Independent exhaustive checks for the non-duration-reducible max-gap extension."""
from pathlib import Path
import sys,json,time,itertools,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import pack_forest,certify,INF
from flowbound.maxgap import certify_maxgap,monitor_maxgap,segment_features_maxgap

def features(tt,ll):
    ll=[int(v) for v in ll];tt=[int(v) for v in tt];aa=[abs(v) for v in ll];n=len(ll);d=tt[-1]-tt[0]
    return [n,sum(aa),min(aa),max(aa),sum(aa)//n,sum(v>0 for v in ll),sum(v for v in ll if v>0),sum(v*v for v in ll)//n,d,d//max(1,n-1),n*1000000//(d+1),sum(aa)*1000000//(d+1),max([b-a for a,b in zip(tt,tt[1:])],default=0)]

def cuts(tt,tau):return [0]+[i for i in range(1,len(tt)) if tt[i]-tt[i-1]>=tau]+[len(tt)]

def python_monitor(tt,ll,tau,alarm,model):
    fs,th,le,ri,va=model;partition=cuts(tt,tau)
    for a,b in zip(partition,partition[1:]):
        x=features(tt[a:b],ll[a:b]);score=0
        for tree in range(len(fs)):
            node=0
            while fs[tree,node]>=0:
                node=int(le[tree,node] if x[fs[tree,node]]<=th[tree,node] else ri[tree,node])
            score+=int(va[tree,node])
        if score>=alarm:return True
    return False

def compositions(total,parts):
    if parts==0:
        if total==0:yield ()
    elif parts==1:yield (total,)
    else:
        for first in range(total+1):
            for rest in compositions(total-first,parts-1):yield (first,)+rest

def main(cases=600,budget=8):
    rng=np.random.default_rng(440071);started=time.perf_counter();X=[];y=[]
    for _ in range(4000):
        n=int(rng.integers(1,8));ll=rng.integers(-8,9,n);tt=np.r_[0,np.cumsum(rng.integers(0,8,max(0,n-1)))].astype(np.int64)
        x=features(tt,ll);X.append(x);y.append(int((x[12]>=4 and x[8]<18) or (x[12]<=2 and x[0]>=3) or (x[4]>5 and x[8]>12)))
    clf=RandomForestClassifier(n_estimators=5,max_depth=5,random_state=91).fit(X,y);model=pack_forest(clf)
    assert np.count_nonzero(model[0]==12)>0
    checked=0;finite=0;fixed_checked=0
    for case in range(cases):
        n=int(rng.integers(1,7));ll=rng.integers(-8,9,n,dtype=np.int64);tt=np.r_[0,np.cumsum(rng.integers(0,7,max(0,n-1)))].astype(np.int64)
        tau=int(rng.integers(1,8));alarm=int(rng.integers(1,5*65535+1));initial_partition=cuts(tt,tau)
        cert=certify_maxgap(tt,ll,tau,alarm,model,True);observed=None;fixed=None
        assert monitor_maxgap(tt,ll,tau,alarm,*model)[0]==python_monitor(tt,ll,tau,alarm,model)
        assert np.array_equal(segment_features_maxgap(tt,ll,0,n-1),features(tt,ll))
        for cost in range(budget+1):
            for ds in compositions(cost,n-1):
                altered=tt+np.r_[0,np.cumsum(ds,dtype=np.int64)] if n>1 else tt
                checked+=1
                if not python_monitor(altered,ll,tau,alarm,model):
                    if observed is None:observed=cost
                    if fixed is None and cuts(altered,tau)==initial_partition:fixed=cost
            if observed is not None and fixed is not None:break
        assert (observed==cert['radius']) if observed is not None else cert['radius']>budget,(case,cert,observed)
        assert (fixed==cert['fixed_radius']) if fixed is not None else cert['fixed_radius']>budget,(case,cert,fixed)
        fixed_checked+=1
        assert cert['radius']<=cert['fixed_radius'] and cert['radius']<=cert['split_radius']
        if cert['radius']<INF:
            finite+=1;altered=tt+np.r_[0,np.cumsum(cert['delays'],dtype=np.int64)] if n>1 else tt
            assert not python_monitor(altered,ll,tau,alarm,model)
    # Check the segment characterization independently, including equality cells.
    interval_cases=0;gap_vectors=0
    for _ in range(600):
        q=int(rng.integers(1,5));g=rng.integers(0,5,q);m0=int(max(g));d=int(sum(g));h=int(rng.integers(0,7));l=int(rng.integers(0,8))
        actual=set()
        for yy in itertools.product(*[range(int(v),h+1) for v in g]):
            gap_vectors+=1
            if max(yy)>=l:actual.add(sum(yy))
        expected=set(range(d+max(0,l-m0),q*h+1)) if h>=max(m0,l) else set()
        assert actual==expected,(g,l,h,actual,expected);interval_cases+=1
    # A 12-feature forest embedded in 13 dimensions must retain all three optima.
    base=RandomForestClassifier(n_estimators=5,max_depth=4,random_state=21).fit(np.array(X)[:,:12],y);base_model=pack_forest(base)
    regression=100
    for _ in range(regression):
        n=int(rng.integers(1,10));tt=np.r_[0,np.cumsum(rng.integers(0,7,max(0,n-1)))].astype(np.int64);ll=rng.integers(-8,9,n,dtype=np.int64);tau=int(rng.integers(1,10));alarm=int(rng.integers(1,5*65535+1))
        original=certify(tt,ll,tau,alarm,base_model,True);extended=certify_maxgap(tt,ll,tau,alarm,base_model,True)
        assert all(original[key]==extended[key] for key in ['radius','fixed_radius','split_radius'])
    out={'cases':cases,'budget_ticks':budget,'exhaustive_schedules':checked,'fixed_partition_cases':fixed_checked,'finite_witnesses':finite,'interval_cases':interval_cases,'interval_gap_vectors':gap_vectors,'embedded_12_feature_regressions':regression,'trained_maximum_gap_nodes':int(np.count_nonzero(model[0]==12)),'discrepancies':0,'seconds':time.perf_counter()-started,'seed':440071}
    folder=Path('results/editorial');folder.mkdir(parents=True,exist_ok=True);(folder/'maxgap_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=600);p.add_argument('--budget',type=int,default=8);a=p.parse_args();main(a.cases,a.budget)
