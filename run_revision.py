"""Model controls: absolute budgets, masks, defence, and repeated grouped splits."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import json,time,hashlib,platform,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from run_experiments import load,training_set,evaluate_record
from flowbound.core import *
from flowbound.extensions import certify_constrained

TAUS=[100000,150000,200000,250000,300000,500000,750000,1000000,5000000,15000000,30000000,60000000,120000000]
BUDGETS=[10000,50000,100000,200000,500000,1000000]
OUT=Path('results/revision');OUT.mkdir(parents=True,exist_ok=True)
FORCE=False
(OUT/'models').mkdir(exist_ok=True)

def assign(rows,split):
    if split==0:return [dict(r) for r in rows]
    assignments={}
    for cat in sorted(set(r['category'] for r in rows)):
        groups=sorted(set(r['group'] for r in rows if r['category']==cat),key=lambda s:hashlib.sha256((f'flowbound-revision-split-{split}:'+s).encode()).hexdigest())
        ne=max(1,round(.2*len(groups)));nv=max(1,round(.15*len(groups)))
        for i,g in enumerate(groups):assignments[g]='test' if i<ne else 'valid' if i<ne+nv else 'train'
    return [dict(r,split=assignments[r['group']]) for r in rows]

def pack_gradient(clf):
    trees=clf.estimators_.ravel();nn=max(t.tree_.node_count for t in trees);nt=len(trees)
    fs=np.full((nt,nn),-2,np.int64);th=np.zeros_like(fs);le=np.zeros_like(fs);ri=np.zeros_like(fs);va=np.zeros_like(fs)
    mins=np.array([np.min(t.tree_.value[t.tree_.feature<0,0,0]*clf.learning_rate) for t in trees])
    width=max(np.ptp(t.tree_.value[t.tree_.feature<0,0,0]*clf.learning_rate) for t in trees)
    unit=width/65535 if width>0 else 1.
    for i,tree in enumerate(trees):
        t=tree.tree_;n=t.node_count;fs[i,:n]=t.feature;th[i,:n]=np.floor(t.threshold).astype(np.int64);le[i,:n]=t.children_left;ri[i,:n]=t.children_right
        va[i,:n]=np.rint((t.value[:,0,0]*clf.learning_rate-mins[i])/unit).astype(np.int64)
    prior=float(clf._raw_predict_init(np.zeros((1,12)))[0,0]);offset=prior+float(mins.sum())
    return (fs,th,le,ri,va),unit,offset

def fit_revision(rows,tau,seed,family='rf',augment=False):
    X,y,w=training_set(rows,tau,augment,seed)
    if family=='rf':
        clf=RandomForestClassifier(n_estimators=32,max_depth=6,min_samples_leaf=5,class_weight='balanced',random_state=seed,n_jobs=1).fit(X,y,sample_weight=w)
        model=pack_forest(clf);unit=1/(32*65535);offset=0.
    else:
        w=w*np.where(y==1,len(y)/(2*np.sum(y==1)),len(y)/(2*np.sum(y==0)))
        clf=GradientBoostingClassifier(n_estimators=64,max_depth=3,min_samples_leaf=5,learning_rate=.1,random_state=seed).fit(X,y,sample_weight=w)
        model,unit,offset=pack_gradient(clf)
    vs=[monitor(r['times'],r['lengths'],tau,1,*model)[1] for r in rows if r['split']=='valid' and not r['label']]
    alarm=int(np.sort(vs)[::-1][int(np.floor(.01*len(vs)))])+1
    feats=[]
    for r in rows:
        if r['split']!='test':continue
        cuts=np.r_[0,np.where(np.diff(r['times'])>=tau)[0]+1,len(r['times'])]
        for i,j in zip(cuts[:-1],cuts[1:]):feats.append(segment_features(r['lengths'],int(i),int(j-1),int(r['times'][j-1]-r['times'][i])))
    feats=np.asarray(feats);integer=score_batch(feats,*model);decoded=integer*unit+offset
    original=clf.predict_proba(feats)[:,1] if family=='rf' else clf.decision_function(feats)
    fidelity={'records':len(feats),'label_disagreements':int(np.sum((original>=alarm*unit+offset)!=(integer>=alarm))),
      'max_score_error':float(np.max(np.abs(original-decoded))),'kendall_tau_b':float(kendalltau(original,integer).statistic)}
    meta={'family':family,'augmented':augment,'seed':seed,'train_timeout_us':tau,'training_records':len(X),'validation_fpr':float(np.mean(np.array(vs)>=alarm)),
      'validation_benign':len(vs),'alarm':alarm,'score_unit':unit,'score_offset':offset,'fidelity':fidelity}
    return model,alarm,meta

def save_model(key,model,alarm,meta):
    np.savez_compressed(OUT/'models'/f'{key}.npz',feature=model[0],threshold=model[1],left=model[2],right=model[3],leaf=model[4],alarm=alarm)
    (OUT/'models'/f'{key}.json').write_text(json.dumps(meta,indent=2))

def evaluate(rows,model,alarm,tau,key,meta,workers):
    target=OUT/(key+'.jsonl')
    if not FORCE and target.exists() and (OUT/(key+'.summary.json')).exists():return
    selected=[r for r in rows if r['split']=='test'];evaluate_record(selected[0],tau,alarm,model,'TIISSRC23',meta['seed'],key)
    start=time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        records=list(pool.map(lambda r:evaluate_record(r,tau,alarm,model,meta['dataset'],meta['seed'],key),selected))
    target.write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in records)+'\n')
    mal=[r for r in records if r['label']];ben=[r for r in records if not r['label']]
    clean=sum(r['clean'] for r in mal)
    summary={**meta,'key':key,'timeout_us':tau,'wall_seconds':time.perf_counter()-start,'malicious':len(mal),'benign':len(ben),'groups':len(set(r['group'] for r in records)),
        'clean_detected':clean,'false_positives':sum(r['clean'] for r in ben),'infinite_radius':sum(r['radius']>=INF for r in mal),
        'curves':{str(b):{m:sum(r[m]>b for r in mal) for m in ['radius','fixed_radius','split_radius']} for b in BUDGETS}}
    (OUT/(key+'.summary.json')).write_text(json.dumps(summary,indent=2,default=lambda x:x.item()));print(key,clean,len(mal),'CDR@100ms',summary['curves']['100000']['radius'],flush=True)

def inventory(data):
    out={}
    for ds,rows in data.items():
        out[ds]={'records':len(rows),'max_gap_us':int(max(np.diff(r['times']).max() for r in rows)), 'timeouts':{}}
        for tau in TAUS:
            out[ds]['timeouts'][str(tau)]={sp:{'transcripts':sum(r['split']==sp for r in rows),'original_cuts':int(sum(np.sum(np.diff(r['times'])>=tau) for r in rows if r['split']==sp)),
            'transcripts_with_cut':sum(bool(np.any(np.diff(r['times'])>=tau)) for r in rows if r['split']==sp)} for sp in ['train','valid','test']}
    (OUT/'segmentation_inventory.json').write_text(json.dumps(out,indent=2))

def main():
    global FORCE
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6);ap.add_argument('--phase',choices=['main','constraints','all'],default='all');ap.add_argument('--force',action='store_true',help='Recompute saved model-evaluation rows as well as refitting the models.');args=ap.parse_args();FORCE=args.force
    data={ds:load(ds) for ds in ['CICDOH20','TIISSRC23']};inventory(data)
    cfg={'timeouts_us':TAUS,'absolute_budgets_us':BUDGETS,'group_assignments':list(range(5)),'seeds':[17,29,43],'workers':args.workers,'platform':platform.platform(),
    'families':{'rf':'32 trees, depth 6, minimum leaf 5, balanced classes','gbdt':'64 trees, depth 3, minimum leaf 5, learning rate 0.1, balanced sample weights'},
    'frozen_classifier_timeout_us':100000,'augmentation':'three uniformly sampled contiguous subsegments per training transcript, seed equal to classifier seed; original and augmented pools each total weight one per transcript'}
    (OUT/'protocol.json').write_text(json.dumps(cfg,indent=2))
    if args.phase in ['main','all']:
        for ds in data:
            rows=data[ds]
            frozen,ka,fmeta=fit_revision(rows,100000,17)
            save_model(ds+'_frozen100ms',frozen,ka,dict(fmeta,dataset=ds,split=0))
            for tau in TAUS:
                key=f'{ds}_s0_rf_17_refit_{tau}'
                model,alarm,meta=fit_revision(rows,tau,17);meta.update(dataset=ds,split=0,policy='refit');save_model(key,model,alarm,meta)
                evaluate(rows,model,alarm,tau,key,meta,args.workers)
                if tau!=100000:evaluate(rows,frozen,ka,tau,f'{ds}_s0_rf_17_frozen_{tau}',dict(fmeta,dataset=ds,split=0,policy='frozen'),args.workers)
        for split in range(5):
            rows=assign(data['TIISSRC23'],split)
            for tau in [100000,5000000]:
                for seed in [17,29,43]:
                    key=f'TIISSRC23_s{split}_rf_{seed}_refit_{tau}'
                    if FORCE or not (OUT/(key+'.jsonl')).exists():
                        model,alarm,meta=fit_revision(rows,tau,seed);meta.update(dataset='TIISSRC23',split=split,policy='refit');save_model(key,model,alarm,meta);evaluate(rows,model,alarm,tau,key,meta,args.workers)
                if split==0:
                    for family,aug in [('gbdt',False),('rf',True)]:
                        for seed in [17,29,43]:
                            key=f'TIISSRC23_s{split}_{family}_{seed}_{"augmented" if aug else "refit"}_{tau}'
                            model,alarm,meta=fit_revision(rows,tau,seed,family,aug);meta.update(dataset='TIISSRC23',split=split,policy='augmented' if aug else 'refit');save_model(key,model,alarm,meta);evaluate(rows,model,alarm,tau,key,meta,args.workers)
    if args.phase in ['constraints','all']:
        for tau in [100000,5000000]:
            key=f'TIISSRC23_s0_rf_17_refit_{tau}'
            z=np.load(OUT/'models'/(key+'.npz'));model=tuple(z[n] for n in ['feature','threshold','left','right','leaf']);alarm=int(z['alarm'])
            rows=[r for r in data['TIISSRC23'] if r['split']=='test' and r['label']]
            def one(r):
                outputs=[]
                for direction in [0,1,-1]:
                    allowed=np.ones(len(r['times'])-1,np.bool_) if direction==0 else r['lengths'][1:]*direction>0
                    for jitter in ([0,50,100,250,500,1000] if direction==0 else [0]):
                        st=time.perf_counter();cert=certify_constrained(r['times'],r['lengths'],tau,alarm,model,allowed,jitter,True)
                        outputs.append({'id':r['id'],'group':r['group'],'category':r['category'],'tau':tau,'direction':direction,'jitter_us':jitter,'seconds':time.perf_counter()-st,**cert})
                return outputs
            one(rows[0]);st=time.perf_counter()
            with ThreadPoolExecutor(args.workers) as pool:out=[v for arr in pool.map(one,rows) for v in arr]
            (OUT/f'constraints_{tau}.jsonl').write_text('\n'.join(json.dumps(v,separators=(',',':')) for v in out)+'\n');print('constraints',tau,len(out),time.perf_counter()-st,flush=True)
if __name__=='__main__':main()
