"""Independent exhaustive release-schedule checks for buffered certification."""
import sys,json,time,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import INF,segment_features,pack_forest,certify
from flowbound.buffering import certify_buffered
from test_exact import python_monitor


def schedules_with_end(releases,end):
    n=len(releases)
    if n==1:
        if end==0:yield [0]
        return
    def recur(i,prefix):
        if i==n-1:
            if end>=max(prefix[-1],int(releases[i])):yield prefix+[end]
            return
        for value in range(max(prefix[-1],int(releases[i])),end+1):
            yield from recur(i+1,prefix+[value])
    yield from recur(1,[0])


def main(cases=640,budget=5):
    rng=np.random.default_rng(719384);X=[];y=[]
    for _ in range(2500):
        n=int(rng.integers(1,7));lengths=rng.integers(-8,9,n,dtype=np.int64)
        duration=int(rng.integers(0,24));x=segment_features(lengths,0,n-1,duration)
        X.append(x);y.append(int((n>=3 and duration<10) or (x[4]>5 and duration>7) or (x[5]==1 and x[1]<10)))
    model=pack_forest(RandomForestClassifier(n_estimators=7,max_depth=5,random_state=91).fit(X,y))
    count=0;finite=0;zero_clean=0;positive_full=0;positive_fixed=0;begin=time.perf_counter()
    for case in range(cases):
        n=int(rng.integers(1,6));lengths=rng.integers(-8,9,n,dtype=np.int64)
        times=np.r_[0,np.cumsum(rng.integers(0,4,n-1,dtype=np.int64))]
        tau=int(rng.integers(1,6));alarm=int(rng.integers(1,7*65535+1))
        result=certify_buffered(times,lengths,tau,alarm,model,True)
        positive_full+=0<result['buffered_radius']<INF
        positive_fixed+=0<result['buffered_fixed_radius']<INF
        observed=None;observed_fixed=None;original_cuts=np.diff(times)>=tau
        for cost in range(budget+1):
            for altered in schedules_with_end(times,int(times[-1])+cost):
                count+=1
                if not python_monitor(altered,lengths,tau,alarm,model):
                    if observed is None:observed=cost
                    if observed_fixed is None and np.array_equal(np.diff(altered)>=tau,original_cuts):observed_fixed=cost
            if observed is not None and observed_fixed is not None:break
        for observed_value,key in [(observed,'buffered_radius'),(observed_fixed,'buffered_fixed_radius')]:
            assert result[key]==observed_value if observed_value is not None else result[key]>budget,(case,key,result,observed_value)
        gap=certify(times,lengths,tau,alarm,model)
        assert result['buffered_radius']<=gap['radius']
        assert result['buffered_fixed_radius']<=gap['fixed_radius']
        for key in ['buffered','buffered_fixed']:
            if key+'_times' in result:
                finite+=1;altered=result[key+'_times']
                assert not python_monitor(altered,lengths,tau,alarm,model)
        zero_clean+=result['buffered_radius']==0 and python_monitor(times,lengths,tau,alarm,model)
    # A zero-budget evasion that merges an original cut: [0,1,4] -> [0,2,4].
    # All one-/two-packet records alarm; the merged three-packet record is benign.
    feature=np.array([[0,-2,-2]],np.int64);threshold=np.array([[2,0,0]],np.int64)
    left=np.array([[1,0,0]],np.int64);right=np.array([[2,0,0]],np.int64);leaf=np.array([[0,65535,0]],np.int64)
    example_model=(feature,threshold,left,right,leaf)
    example=certify_buffered(np.array([0,1,4]),np.array([1,1,1]),3,32768,example_model,True)
    assert example['buffered_radius']==0 and example['buffered_fixed_radius']==INF
    assert certify(np.array([0,1,4]),np.array([1,1,1]),3,32768,example_model)['radius']==INF
    # Anchored-first-segment traps: a freely delayed start would be unsound.
    # The only benign record must contain all packets and have D<=limit.
    anchor_checks=0
    for releases,timeout,limit in [([0,1],10,0),([0,10,10],10,10)]:
        n=len(releases)
        f=np.array([[0,-2,8,-2,-2]],np.int64)
        th=np.array([[n-1,0,limit,0,0]],np.int64)
        le=np.array([[1,0,3,0,0]],np.int64);ri=np.array([[2,0,4,0,0]],np.int64)
        va=np.array([[0,65535,0,0,65535]],np.int64)
        trapped=certify_buffered(np.array(releases),np.ones(n,np.int64),timeout,32768,(f,th,le,ri,va),True)
        assert trapped['buffered_radius']==INF and trapped['buffered_fixed_radius']==INF
        anchor_checks+=1
    out={'cases':cases,'exhaustive_ordered_release_schedules':count,'verified_finite_witnesses':finite,
         'clean_detected_zero_cost_evasions':int(zero_clean),'discrepancies':0,'budget_ticks':budget,
         'seed':719384,'seconds':time.perf_counter()-begin,'zero_cost_merge_example':example,
         'anchored_first_segment_regressions':anchor_checks,
         'positive_finite_full_optima':int(positive_full),'positive_finite_fixed_optima':int(positive_fixed)}
    dest=Path('results/editorial');dest.mkdir(parents=True,exist_ok=True)
    (dest/'buffering_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
