"""Matched static, duration-derived and full-feature ablation.

Uses the original grouped split, original RF training protocol and threshold
calibration. Selected-feature tree indices are remapped to the canonical 12
features, so the exact core is unchanged. Full-feature recorded results are
reused only after refitted arrays and thresholds match their saved model.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
 os.environ.setdefault(key,'1')
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import kendalltau
from run_experiments import load,training_set,evaluate_record
from flowbound.core import INF,FEATURES,pack_forest,monitor,apply_delay,score_batch,segment_features

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/editorial'
BUDGETS=[0,10000,50000,100000,200000,500000,1000000,5000000]
ARMS={'full':list(range(12)),'static_only':list(range(8)),'duration_derived_only':list(range(8,12))}

def readl(p):return [json.loads(s) for s in p.read_text().splitlines()]
def category_counts(records):
 result={}
 for c in sorted(set(r['category'] for r in records)):
  rr=[r for r in records if r['category']==c]
  result[str(c)]={'transcripts':len(rr),'malicious':bool(rr[0]['label']),'groups':len(set(r['group'] for r in rr)),'clean_detected':sum(r['clean'] for r in rr),'curves':{str(b):{'certified':sum(r['radius']>b for r in rr),'fixed_certified':sum(r['fixed_radius']>b for r in rr),'cut_only_certified':sum(r['split_radius']>b for r in rr)} for b in BUDGETS}}
 return result

def summarize_existing():
 records=readl(OUT/'feature_ablation_records.jsonl')
 summaries=json.loads((OUT/'feature_ablation_summary.json').read_text())
 for s in summaries:s['categories']=category_counts([r for r in records if r['ablation_key']==s['key']])
 (OUT/'feature_ablation_summary.json').write_text(json.dumps(summaries,indent=2))
 p=OUT/'feature_ablation_protocol.json';protocol=json.loads(p.read_text());protocol['category_postprocessing']={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'operation':'derive per-category counts from existing checked per-transcript records; no fitting, tuning or record changes'};p.write_text(json.dumps(protocol,indent=2))
 print('Derived per-category counts for',len(summaries),'configurations.')
def fit(rows,tau,seed,columns):
 X,y,w=training_set(rows,tau,False,seed)
 start=time.perf_counter()
 clf=RandomForestClassifier(n_estimators=32,max_depth=6,min_samples_leaf=5,class_weight='balanced',random_state=seed,n_jobs=1).fit(X[:,columns],y,sample_weight=w)
 packed=list(pack_forest(clf));index=packed[0].copy();mask=index>=0;index[mask]=np.array(columns,dtype=np.int64)[index[mask]];packed[0]=index;packed=tuple(packed)
 fit_seconds=time.perf_counter()-start
 validation=[monitor(r['times'],r['lengths'],tau,1,*packed)[1] for r in rows if r['split']=='valid' and not r['label']]
 alarm=int(np.sort(validation)[::-1][int(np.floor(.01*len(validation)))])+1
 test_features=[]
 for r in rows:
  if r['split']!='test':continue
  cuts=np.r_[0,np.where(np.diff(r['times'])>=tau)[0]+1,len(r['times'])]
  for i,j in zip(cuts[:-1],cuts[1:]):test_features.append(segment_features(r['lengths'],int(i),int(j-1),int(r['times'][j-1]-r['times'][i])))
 test_features=np.array(test_features);scores=score_batch(test_features,*packed);original=clf.predict_proba(test_features[:,columns])[:,1];decoded=scores/(32*65535)
 meta={'training_records':len(X),'training_seconds':fit_seconds,'validation_benign':len(validation),'validation_fpr':float(np.mean(np.array(validation)>=alarm)),'alarm':alarm,'columns':columns,'feature_names':[FEATURES[c] for c in columns],
 'fidelity':{'test_exported_records':len(scores),'label_disagreements':int(np.sum((original>=alarm/(32*65535))!=(scores>=alarm))),'max_probability_error':float(np.max(np.abs(original-decoded))),'kendall_tau_b':float(kendalltau(original,scores).statistic)}}
 return packed,alarm,meta

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--summarize-only',action='store_true',help='Derive category counts from existing checked records, without fitting or evaluation.');args=ap.parse_args()
 if args.summarize_only:summarize_existing();return
 if not 1<=args.workers<=4:raise ValueError('Use between one and four workers.')
 os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True);models=OUT/'feature_models';models.mkdir(exist_ok=True)
 all_records=[];summaries=[];sources={};checks={'full_model_matches':0,'clean_decisions_replayed':0,'witnesses_replayed':0,'static_fixed_identity_checks':0,'static_cut_identity_checks':0}
 for ds in ['CICDOH20','TIISSRC23']:
  source=ROOT/'data/processed'/f'{ds}.json';sources[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
  rows=load(ds);test=[r for r in rows if r['split']=='test'];lookup={r['id']:r for r in test}
  for tau in [100000,5000000]:
   for seed in [17,29,43]:
    for arm,columns in ARMS.items():
     key=f'{ds}_{tau}_{seed}_{arm}';model,alarm,meta=fit(rows,tau,seed,columns)
     np.savez_compressed(models/(key+'.npz'),feature=model[0],threshold=model[1],left=model[2],right=model[3],leaf=model[4],alarm=alarm)
     (models/(key+'.json')).write_text(json.dumps(meta,indent=2))
     st=time.perf_counter()
     if arm=='full':
      old=ROOT/'recorded_results'/f'{ds}_{tau}_{seed}_standard.jsonl';old_model=ROOT/'recorded_results/models'/f'{ds}_{tau}_{seed}_standard.npz';z=np.load(old_model)
      assert int(z['alarm'])==alarm
      for name,a in zip(['feature','threshold','left','right','leaf'],model):assert np.array_equal(a,z[name]),(key,name)
      records=readl(old);checks['full_model_matches']+=1
      for p in [old,old_model]:sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
      reused=True
     else:
      evaluate_record(test[0],tau,alarm,model,ds,seed,arm)
      with ThreadPoolExecutor(args.workers) as pool:records=list(pool.map(lambda r:evaluate_record(r,tau,alarm,model,ds,seed,arm),test))
      reused=False
     seconds=time.perf_counter()-st
     for r in records:
      x=lookup[r['id']];clean,score=monitor(x['times'],x['lengths'],tau,alarm,*model);assert int(clean)==r['clean'] and int(score)==r['score'];checks['clean_decisions_replayed']+=1
      assert r['radius']<=r['fixed_radius'] and r['radius']<=r['split_radius']
      if arm=='static_only':
       assert r['fixed_radius']==(int(INF) if clean else 0);checks['static_fixed_identity_checks']+=1
       assert r['radius']==r['split_radius'];checks['static_cut_identity_checks']+=1
      if 'delays' in r:
       delay=np.array(r['delays'],np.int64);assert np.all(delay>=0) and delay.sum()==r['radius'];assert not monitor(apply_delay(x['times'],delay),x['lengths'],tau,alarm,*model)[0];checks['witnesses_replayed']+=1
      r.update(feature_arm=arm,ablation_key=key,reused_full_record=reused);all_records.append(r)
     mal=[r for r in records if r['label']];ben=[r for r in records if not r['label']];detected=sum(r['clean'] for r in mal)
     summary={'key':key,'dataset':ds,'tau_us':tau,'seed':seed,'arm':arm,'malicious':len(mal),'benign':len(ben),'clean_detected':detected,'false_positives':sum(r['clean'] for r in ben),'tpr':detected/len(mal),'fpr':sum(r['clean'] for r in ben)/len(ben),'evaluation_wall_seconds':seconds,'reused_full_record':reused,**meta,
     'curves':{str(b):{'certified':sum(r['radius']>b for r in mal),'fixed_certified':sum(r['fixed_radius']>b for r in mal),'cut_only_certified':sum(r['split_radius']>b for r in mal),'conditional_cdr':sum(r['radius']>b for r in mal)/detected if detected else None} for b in BUDGETS}}
     summary['categories']=category_counts(records)
     summaries.append(summary);print(key,'TPR',round(summary['tpr'],4),'FPR',round(summary['fpr'],4),'CDR100ms',summary['curves']['100000']['certified'],flush=True)
 (OUT/'feature_ablation_records.jsonl').write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in all_records)+'\n')
 (OUT/'feature_ablation_summary.json').write_text(json.dumps(summaries,indent=2))
 protocol={'datasets':['CICDOH20','TIISSRC23'],'split':'original capture/connection-group assignment; unchanged train/valid/test IDs','timeouts_us':[100000,5000000],'seeds':[17,29,43],'arms':ARMS,'budgets_us':BUDGETS,'workers':args.workers,'forest':{'trees':32,'max_depth':6,'min_samples_leaf':5,'class_weight':'balanced','max_features':'sqrt of selected feature count'},'training_weight':'existing fragment count reciprocal; total weight one per transcript; no augmentation','calibration':'same validation benign transcript-max-score order statistic at 1% target, threshold one integer above descending score indexed floor(.01*n)','full_reuse':'all12 full model arrays+thresholds refitted and matched before reusing recorded outputs','duration_arm_caveat':'packet/byte rates retain indirect count/byte information; not a pure timing-information ablation','checks':checks,'source_sha256':sources,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python':sys.version,'platform':platform.platform()}
 (OUT/'feature_ablation_protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
