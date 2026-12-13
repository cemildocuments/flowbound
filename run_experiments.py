"""Fit grouped-cohort detectors and evaluate exact, fixed-flow and cut-only radii."""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,time,hashlib,argparse,platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flowbound.core import *

def load(ds):
    rows=json.loads((Path('data/processed')/(ds+'.json')).read_text())
    for r in rows:r['times']=np.array(r['times'],np.int64);r['lengths']=np.array(r['lengths'],np.int64)
    return rows

def training_set(rows,tau,augment=False,seed=17):
    X=[];ys=[];weights=[];rng=np.random.default_rng(seed)
    for r in rows:
        if r['split']!='train':continue
        tt,ll=r['times'],r['lengths'];cuts=np.r_[0,np.where(np.diff(tt)>=tau)[0]+1,len(tt)]
        for i,j in zip(cuts[:-1],cuts[1:]):
            X.append(segment_features(ll,int(i),int(j-1),int(tt[j-1]-tt[i])));ys.append(r['label']);weights.append(1/(len(cuts)-1))
        if augment:
            for _ in range(3):
                i=int(rng.integers(0,len(tt)));j=int(rng.integers(i,len(tt)))
                d=int(tt[j]-tt[i]);X.append(segment_features(ll,i,j,d));ys.append(r['label']);weights.append(1/3)
    return np.array(X),np.array(ys),np.array(weights)

def fit(rows,tau,seed,cfg,augment=False,trees=None,depth=None):
    X,y,w=training_set(rows,tau,augment,seed)
    clf=RandomForestClassifier(n_estimators=trees or cfg['trees'],max_depth=depth or cfg['max_depth'],min_samples_leaf=cfg['min_samples_leaf'],class_weight='balanced',random_state=seed,n_jobs=1).fit(X,y,sample_weight=w)
    model=pack_forest(clf)
    benign=[monitor(r['times'],r['lengths'],tau,1,*model)[1] for r in rows if r['split']=='valid' and r['label']==0]
    alarm=int(np.sort(benign)[::-1][int(np.floor(cfg['target_validation_fpr']*len(benign)))])+1
    return model,alarm,{'training_flows':len(y),'validation_benign':len(benign),'validation_fpr':float(np.mean(np.array(benign)>=alarm)),'alarm_score':alarm,'trees':len(model[0]),'depth':depth or cfg['max_depth']}

def evaluate_record(r,tau,alarm,model,ds,seed,variant):
    clean,score=monitor(r['times'],r['lengths'],tau,alarm,*model)
    begin=time.perf_counter();cert=certify(r['times'],r['lengths'],tau,alarm,model,include_witness=bool(clean and r['label']))
    elapsed=time.perf_counter()-begin
    assert (cert['radius']>0)==bool(clean)
    return {'dataset':ds,'seed':seed,'variant':variant,'tau':tau,'id':r['id'],'group':r['group'],'connection':r['connection'],'category':r['category'],'label':r['label'],'packets':len(r['times']),'clean':int(clean),'score':int(score),'seconds':elapsed,**cert}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int);args=ap.parse_args()
    cfg=json.loads(Path('configs/main.json').read_text());workers=args.workers or cfg['workers'];Path('results/models').mkdir(parents=True,exist_ok=True)
    manifest={'config_sha256':hashlib.sha256(Path('configs/main.json').read_bytes()).hexdigest(),'started':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'platform':platform.platform(),'workers':workers};Path('results/run_manifest.json').write_text(json.dumps(manifest,indent=2))
    allsumm=[];begin=time.perf_counter()
    for ds in cfg['datasets']:
        rows=load(ds)
        for tau in ([cfg['primary_timeout_us']] if args.pilot else cfg['timeouts_us']):
            for seed in ([17] if args.pilot else cfg['seeds']):
                for variant in ['standard']:
                    model,alarm,meta=fit(rows,tau,seed,cfg)
                    key=f'{ds}_{tau}_{seed}_{variant}';np.savez_compressed('results/models/'+key+'.npz',feature=model[0],threshold=model[1],left=model[2],right=model[3],leaf=model[4],alarm=alarm)
                    selected=[r for r in rows if r['split']==('valid' if args.pilot else 'test')]
                    if args.pilot:selected=selected[:30]
                    # Warm compilation before timed parallel evaluation.
                    evaluate_record(selected[0],tau,alarm,model,ds,seed,variant)
                    start=time.perf_counter()
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results=list(pool.map(lambda r:evaluate_record(r,tau,alarm,model,ds,seed,variant),selected))
                    elapsed=time.perf_counter()-start
                    target=Path('results')/('pilot_'+key+'.jsonl' if args.pilot else key+'.jsonl')
                    target.write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in results)+'\n')
                    mal=[r for r in results if r['label']];ben=[r for r in results if not r['label']]
                    summary={'dataset':ds,'tau':tau,'seed':seed,'variant':variant,**meta,'records':len(results),'batch_seconds':elapsed,'test_tpr':np.mean([r['clean'] for r in mal]) if mal else None,'test_fpr':np.mean([r['clean'] for r in ben]) if ben else None,'median_ms':1000*np.median([r['seconds'] for r in results]),'p95_ms':1000*np.quantile([r['seconds'] for r in results],.95),'curves':{str(b):{method:np.mean([r[method]>int(b*tau) for r in mal]) if mal else None for method in ['radius','fixed_radius','split_radius']} for b in cfg['budget_timeout_ratios']}}
                    allsumm.append(summary);print(json.dumps(summary),flush=True)
                    Path('results/'+('pilot_summary.json' if args.pilot else 'main_summary.json')).write_text(json.dumps(allsumm,indent=2))
    manifest['finished']=time.strftime('%Y-%m-%dT%H:%M:%S%z');manifest['wall_seconds']=time.perf_counter()-begin;Path('results/run_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
