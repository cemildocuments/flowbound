"""Matched 12/13-feature experiments for exact maximum-interarrival-gap certification."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import argparse,hashlib,json,platform,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import pack_forest,score_batch,INF
from flowbound.maxgap import certify_maxgap,monitor_maxgap,segment_features_maxgap,FEATURES_MAXGAP
from run_experiments import load

OUT=Path('results/editorial');OUT.mkdir(parents=True,exist_ok=True)
MODELS=OUT/'maxgap_models';MODELS.mkdir(exist_ok=True)
BUDGETS=[10000,50000,100000,200000,500000,1000000]

def assign(rows,split):
    if split==0:return [dict(r) for r in rows]
    assignments={}
    for category in sorted(set(r['category'] for r in rows)):
        groups=sorted(set(r['group'] for r in rows if r['category']==category),key=lambda g:hashlib.sha256((f'flowbound-revision-split-{split}:'+g).encode()).hexdigest())
        nt=max(1,round(.2*len(groups)));nv=max(1,round(.15*len(groups)))
        for i,g in enumerate(groups):assignments[g]='test' if i<nt else 'valid' if i<nt+nv else 'train'
    return [dict(r,split=assignments[r['group']]) for r in rows]

def fit(rows,tau,seed):
    X=[];y=[];w=[]
    for row in rows:
        if row['split']!='train':continue
        tt,ll=row['times'],row['lengths'];cuts=np.r_[0,np.where(np.diff(tt)>=tau)[0]+1,len(tt)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            X.append(segment_features_maxgap(tt,ll,int(a),int(b-1)));y.append(row['label']);w.append(1/(len(cuts)-1))
    X=np.asarray(X);y=np.asarray(y)
    started=time.perf_counter()
    clf=RandomForestClassifier(n_estimators=32,max_depth=6,min_samples_leaf=5,class_weight='balanced',random_state=seed,n_jobs=1).fit(X,y,sample_weight=w)
    model=pack_forest(clf);fitting=time.perf_counter()-started
    valid=np.array([monitor_maxgap(r['times'],r['lengths'],tau,1,*model)[1] for r in rows if r['split']=='valid' and not r['label']])
    alarm=int(np.sort(valid)[::-1][int(np.floor(.01*len(valid)))])+1
    test_features=[]
    for row in rows:
        if row['split']!='test':continue
        tt,ll=row['times'],row['lengths'];cuts=np.r_[0,np.where(np.diff(tt)>=tau)[0]+1,len(tt)]
        for a,b in zip(cuts[:-1],cuts[1:]):test_features.append(segment_features_maxgap(tt,ll,int(a),int(b-1)))
    test_features=np.asarray(test_features);integer=score_batch(test_features,*model);unit=1/(32*65535);original=clf.predict_proba(test_features)[:,1]
    fidelity={'records':len(test_features),'label_disagreements':int(np.sum((original>=alarm*unit)!=(integer>=alarm))),'max_score_error':float(np.max(abs(original-integer*unit))),'kendall_tau_b':float(kendalltau(original,integer).statistic)}
    return model,alarm,{'training_records':len(X),'training_seconds':fitting,'validation_benign':len(valid),'validation_fpr':float(np.mean(valid>=alarm)),'alarm':alarm,'maximum_gap_nodes':int(np.count_nonzero(model[0]==12)),'maximum_gap_trees':int(np.sum(np.any(model[0]==12,axis=1))),'maximum_gap_feature_importance':float(clf.feature_importances_[12]),'fidelity':fidelity}

def evaluate_record(row,tau,alarm,model):
    clean,score=monitor_maxgap(row['times'],row['lengths'],tau,alarm,*model)
    started=time.perf_counter()
    if clean:
        cert=certify_maxgap(row['times'],row['lengths'],tau,alarm,model,include_witness=bool(row['label']))
    else:
        cert={'radius':0,'fixed_radius':0,'split_radius':0,'maximum_gap_cells':None,'swept_segment_cells':0}
    elapsed=time.perf_counter()-started
    assert (cert['radius']>0)==bool(clean)
    return {'id':row['id'],'group':row['group'],'category':row['category'],'label':row['label'],'packets':len(row['times']),'clean':int(clean),'score':int(score),'seconds':elapsed,'zero_cost_shortcut':not bool(clean),**cert}

def baseline_records(dataset,split,tau,seed):
    revision=Path('results/revision')/f'{dataset}_s{split}_rf_{seed}_refit_{tau}.jsonl'
    original=Path('recorded_results')/f'{dataset}_{tau}_{seed}_standard.jsonl'
    path=revision if revision.exists() else original
    if not path.exists():raise FileNotFoundError(path)
    return path,[json.loads(line) for line in path.read_text().splitlines()]

def summary(records):
    malicious=[r for r in records if r['label']];benign=[r for r in records if not r['label']];detected=[r for r in records if r['clean']]
    return {'records':len(records),'malicious':len(malicious),'benign':len(benign),'clean_detected':sum(r['clean'] for r in malicious),'false_positives':sum(r['clean'] for r in benign),'infinite_malicious':sum(r['radius']>=INF for r in malicious),
      'curves':{str(b):{key:sum(r[key]>b for r in malicious) for key in ['radius','fixed_radius','split_radius']} for b in BUDGETS},
      'detected_runtime_ms':{'n':len(detected),'median':float(np.median([r['seconds'] for r in detected])*1000) if detected else None,'p95':float(np.quantile([r['seconds'] for r in detected],.95)*1000) if detected else None},
      'categories':{category:{'n':sum(r['category']==category for r in records),'clean':sum(r['clean'] for r in records if r['category']==category),'certified_100ms':sum(r['radius']>100000 for r in records if r['category']==category)} for category in sorted(set(r['category'] for r in records))}}

def run(dataset,split,tau,seed,workers,force=False):
    key=f'maxgap_{dataset}_s{split}_rf_{seed}_{tau}';target=OUT/(key+'.jsonl');summary_path=OUT/(key+'.summary.json')
    if not force and target.exists() and summary_path.exists():return json.loads(summary_path.read_text())
    rows=assign(load(dataset),split);test=[r for r in rows if r['split']=='test']
    model,alarm,meta=fit(rows,tau,seed)
    np.savez_compressed(MODELS/(key+'.npz'),feature=model[0],threshold=model[1],left=model[2],right=model[3],leaf=model[4],alarm=alarm)
    # Warm JIT compilation before runtime measurements, including witness creation.
    warm=next(r for r in test if r['label']);certify_maxgap(warm['times'],warm['lengths'],tau,alarm,model,True)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:records=list(pool.map(lambda r:evaluate_record(r,tau,alarm,model),test))
    elapsed=time.perf_counter()-started
    target.write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in records)+'\n')
    baseline_path,baseline=baseline_records(dataset,split,tau,seed)
    assert {r['id'] for r in records}=={r['id'] for r in baseline}
    original_by_id={r['id']:r for r in baseline};paired={}
    for budget in BUDGETS:
        changes=[int(r['radius']>budget)-int(original_by_id[r['id']]['radius']>budget) for r in records if r['label']]
        paired[str(budget)]={'newly_certified':sum(v==1 for v in changes),'lost_certificates':sum(v==-1 for v in changes)}
    result={'key':key,'dataset':dataset,'split':split,'timeout_us':tau,'seed':seed,'feature_count':13,'workers':workers,'batch_seconds':elapsed,**meta,
      'baseline_path':str(baseline_path),'baseline_sha256':hashlib.sha256(baseline_path.read_bytes()).hexdigest(),'thirteen_feature':summary(records),'twelve_feature':summary(baseline),'paired_certificate_changes':paired,
      'finite_detected_malicious_witnesses_replayed':sum(r['label'] and r['clean'] and r['radius']<INF for r in records)}
    summary_path.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
    print(json.dumps({'key':key,'seconds':round(elapsed,2),'maxgap_nodes':meta['maximum_gap_nodes'],'TPR':result['thirteen_feature']['clean_detected'],'malicious':result['thirteen_feature']['malicious'],'FP':result['thirteen_feature']['false_positives'],'CDR100ms':result['thirteen_feature']['curves']['100000']['radius'],'CDR12':result['twelve_feature']['curves']['100000']['radius'],'median_detected_ms':result['thirteen_feature']['detected_runtime_ms']['median']}),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--force',action='store_true');parser.add_argument('--phase',choices=['pilot','main','splits','all'],default='all');args=parser.parse_args()
    configurations=[]
    if args.phase=='pilot':configurations=[('TIISSRC23',0,100000,17)]
    if args.phase in ['main','all']:configurations=[(dataset,0,tau,seed) for dataset in ['TIISSRC23','CICDOH20'] for tau in [100000,5000000] for seed in [17,29,43]]
    if args.phase in ['splits','all']:configurations.extend(('TIISSRC23',split,tau,17) for split in range(1,5) for tau in [100000,5000000])
    protocol={'feature_names':FEATURES_MAXGAP,'maximum_gap_definition':'Maximum internal interarrival gap; singleton=0.','training':'Same grouped assignments, fragment weights, 32 trees, depth6, minimumleaf5, balancedclasses, and validation1%FPR calibration as 12-feature reference.','budgets_us':BUDGETS,'configurations':configurations,'seed_policy':'Three forest seeds on original split; one forest seed on four further grouped assignments.','runtime':'Warm JIT; threaded evaluations; clean-zero shortcut excluded from detected-runtime statistics. Descriptive runtime under concurrent workload, not controlled speedup.','platform':platform.platform(),'source_sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ['flowbound/maxgap.py','run_maxgap.py','tests/test_maxgap.py']}}
    (OUT/('maxgap_protocol_'+args.phase+'.json')).write_text(json.dumps(protocol,indent=2)+'\n')
    results=[run(*configuration,args.workers,args.force) for configuration in configurations]
    (OUT/('maxgap_summary_'+args.phase+'.json')).write_text(json.dumps(results,indent=2,default=lambda value:value.item())+'\n')

if __name__=='__main__':main()
