"""Evaluate exact ordered-buffering certificates on fixed, saved predictors.

No models are refitted and no test outcomes select a predictor. All experiments
retain the previous grouped splits, exported integer models, and thresholds.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,json,hashlib,time,sys,platform
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from run_experiments import load
from run_revision import assign
from flowbound.core import INF,monitor
from flowbound.buffering import certify_buffered
sys.path.insert(0,str(Path(__file__).resolve().parent/'tests'))
from test_exact import python_monitor

OUT=Path('results/editorial');OUT.mkdir(parents=True,exist_ok=True)
BUDGETS=[0,10000,50000,100000,200000,500000,1000000]


def readl(path):return [json.loads(line) for line in path.read_text().splitlines()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files(dataset,tau,seed,split):
    if split==0:
        key=f'{dataset}_{tau}_{seed}_standard'
        return Path('recorded_results/models')/(key+'.npz'),Path('recorded_results')/(key+'.jsonl')
    key=f'{dataset}_s{split}_rf_{seed}_refit_{tau}'
    return Path('results/revision/models')/(key+'.npz'),Path('results/revision')/(key+'.jsonl')


def evaluate_config(dataset,rows,tau,seed,split,workers,force):
    key=f'buffering_{dataset}_s{split}_{tau}_{seed}'
    target=OUT/(key+'.jsonl');summary_file=OUT/(key+'.summary.json')
    if target.exists() and summary_file.exists() and not force:return json.loads(summary_file.read_text())
    model_path,base_path=source_files(dataset,tau,seed,split)
    z=np.load(model_path);model=tuple(z[k] for k in ['feature','threshold','left','right','leaf']);alarm=int(z['alarm'])
    baseline={r['id']:r for r in readl(base_path)}
    chosen=[r for r in assign(rows,split) if r['split']=='test']
    assert set(r['id'] for r in chosen)==set(baseline)
    def one(row):
        tt,ll=row['times'],row['lengths'];old=baseline[row['id']]
        clean,score=monitor(tt,ll,tau,alarm,*model)
        assert int(clean)==old['clean'] and int(score)==old['score']
        start=time.perf_counter();certificate=certify_buffered(tt,ll,tau,alarm,model,True);seconds=time.perf_counter()-start
        assert certificate['buffered_radius']<=old['radius']
        assert certificate['buffered_fixed_radius']<=old['fixed_radius']
        if not clean:assert certificate['buffered_radius']==0 and certificate['buffered_fixed_radius']==0
        replayed=0
        for prefix in ['buffered','buffered_fixed']:
            if prefix+'_times' in certificate:
                altered=np.array(certificate[prefix+'_times'],dtype=np.int64)
                assert not python_monitor(altered,ll,tau,alarm,model)
                assert altered[0]==0 and np.all(altered>=tt) and np.all(np.diff(altered)>=0)
                assert altered[-1]-tt[-1]==certificate[prefix+'_radius']
                replayed+=1
        original_cuts=np.diff(tt)>=tau
        metrics={}
        if 'buffered_times' in certificate:
            altered=np.array(certificate['buffered_times'],dtype=np.int64);gaps=np.diff(altered);newcuts=gaps>=tau
            metrics={'original_cut_count':int(original_cuts.sum()),'removed_cuts':int(np.sum(original_cuts & ~newcuts)),
                     'added_cuts':int(np.sum(~original_cuts & newcuts)),'compressed_gaps':int(np.sum(gaps<np.diff(tt))),
                     'max_packet_wait_us':int(np.max(altered-tt)),'sum_packet_wait_us':int(np.sum(altered-tt))}
        return {'dataset':dataset,'split':split,'seed':seed,'tau':tau,'id':row['id'],'group':row['group'],
                'category':row['category'],'label':row['label'],'packets':len(tt),'clean':int(clean),'score':int(score),
                'gap_radius':old['radius'],'gap_fixed_radius':old['fixed_radius'],'seconds':seconds,
                'independently_replayed_witnesses':replayed,**certificate,**metrics}
    one(chosen[0]) # Compile before timing.
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:records=list(pool.map(one,chosen))
    wall=time.perf_counter()-start
    target.write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in records)+'\n')
    malicious=[r for r in records if r['label']];benign=[r for r in records if not r['label']]
    detected=[r for r in malicious if r['clean']]
    evading=[r for r in detected if r['buffered_radius']<=100000]
    zero_cost=[r for r in evading if r['buffered_radius']==0]
    def quantiles(values):
        return dict(zip(['min','q25','median','q75','max'],map(float,np.quantile(values,[0,.25,.5,.75,1])))) if values else None
    summary={'key':key,'dataset':dataset,'split':split,'seed':seed,'tau':tau,'records':len(records),
       'malicious':len(malicious),'benign':len(benign),'clean_detected':len(detected),'false_positives':sum(r['clean'] for r in benign),
       'groups':len(set(r['group'] for r in records)),'wall_seconds':wall,
       'median_ms':float(np.median([r['seconds'] for r in records])*1000),
       'p95_ms':float(np.quantile([r['seconds'] for r in records],.95)*1000),
       'zero_cost_evasions_of_clean_detected':sum(r['buffered_radius']==0 for r in detected),
       'strict_buffering_improvements':sum(r['buffered_radius']<r['gap_radius'] for r in detected),
       'strict_fixed_buffering_improvements':sum(r['buffered_fixed_radius']<r['gap_fixed_radius'] for r in detected),
       'finite_witnesses':sum(r['independently_replayed_witnesses'] for r in records),
       'detected_finite_witnesses_with_compressed_gaps':sum(r['buffered_radius']<INF and r.get('compressed_gaps',0)>0 for r in detected),
       'detected_finite_witnesses_removing_original_cuts':sum(r['buffered_radius']<INF and r.get('removed_cuts',0)>0 for r in detected),
       'witnesses_at_100ms':{'initially_detected_evading':len(evading),
            'max_packet_holding_time_us':quantiles([r['max_packet_wait_us'] for r in evading]),
            'sum_packet_holding_time_us':quantiles([r['sum_packet_wait_us'] for r in evading]),
            'max_holding_above_100ms':sum(r['max_packet_wait_us']>100000 for r in evading),
            'zero_completion_cost':len(zero_cost),
            'zero_cost_max_packet_holding_time_us':quantiles([r['max_packet_wait_us'] for r in zero_cost]),
            'removing_original_cuts':sum(r['removed_cuts']>0 for r in evading),
            'compressed_gap_count':sum(r['compressed_gaps'] for r in evading)},
       'curves':{str(b):{method:sum(r[method]>b for r in malicious) for method in ['gap_radius','gap_fixed_radius','buffered_radius','buffered_fixed_radius']} for b in BUDGETS},
       'model_path':str(model_path),'model_sha256':sha(model_path),'baseline_path':str(base_path),'baseline_sha256':sha(base_path),
       'input_sha256':sha(Path('data/processed')/(dataset+'.json')),'records_sha256':sha(target)}
    summary_file.write_text(json.dumps(summary,indent=2,default=lambda value:value.item()))
    print(key,'clean',len(detected),'zero-cost',summary['zero_cost_evasions_of_clean_detected'],
          'CDR@100ms',summary['curves']['100000'],'wall',round(wall,2),flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--force',action='store_true')
    ap.add_argument('--original-only',action='store_true');args=ap.parse_args()
    protocol={'attack':'Ordered integer y_i >= original t_i; y_1=0; cost=y_n-t_n; gaps may compress.',
              'monitor':'Existing 12-feature fixed-point forest, idle-timeout cuts at gap >= tau, OR alarm, terminal flush.',
              'budget_us':BUDGETS,'timeouts_us':[100000,5000000],'original_split_seeds':[17,29,43],
              'additional_TII_group_assignments':[] if args.original_only else [1,2,3,4],
              'additional_split_seed':17,'refitting':False,'workers':args.workers,'platform':platform.platform(),
              'zero_budget_warning':'CDR(0) need not equal clean TPR because earlier packet waits may leave final arrival unchanged.',
              'timing_scope':'Full and fixed buffered optimization plus construction and built-in replay; independent Python replay excluded.'}
    (OUT/'buffering_protocol.json').write_text(json.dumps(protocol,indent=2))
    data={ds:load(ds) for ds in ['CICDOH20','TIISSRC23']};summaries=[]
    for ds in data:
        for tau in [100000,5000000]:
            for seed in [17,29,43]:summaries.append(evaluate_config(ds,data[ds],tau,seed,0,args.workers,args.force))
    if not args.original_only:
        for split in [1,2,3,4]:
            for tau in [100000,5000000]:summaries.append(evaluate_config('TIISSRC23',data['TIISSRC23'],tau,17,split,args.workers,args.force))
    report={'configurations':len(summaries),'records':sum(s['records'] for s in summaries),
            'independent_witness_replays':sum(s['finite_witnesses'] for s in summaries),'summaries':summaries}
    (OUT/'buffering_summary.json').write_text(json.dumps(report,indent=2,default=lambda value:value.item()));print(json.dumps({k:v for k,v in report.items() if k!='summaries'},indent=2))

if __name__=='__main__':main()
