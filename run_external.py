"""Defensive CertTA certification benchmark on saved public packet arrays.

The upstream sampler, confidence bound, and radius functions are imported without
source changes. A deterministic adapter supplies either the idle-timeout monitor
or a one-record predictor as the base classifier. No network traffic is emitted.
"""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse, hashlib, json, math, platform, random, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from flowbound.core import monitor, segment_features, votes

ROOT=Path(__file__).resolve().parent
UPSTREAM=ROOT/'vendor/certta'
sys.path.insert(0,str(UPSTREAM))
from certification.smoothing import generate_smoothing_samples
from certification.radius import p_A_lower_confidence_bound, radius_joint_exp

UPSTREAM_COMMIT='db2e11be64fba04e4dad24a1eda8256d999f6ee5'
TAUS=(100000,5000000)
MODEL_SEED=17
ALPHA=0.001
PR_SEL=0.15
BUDGETS_US=(0,10000,50000,100000,200000,500000,1000000)
_MODELS={}

@njit(cache=True,nogil=True)
def sample_counts(times, lengths, tau, alarm, feature, threshold, left, right, leaf):
    count_monitor=0;count_record=0
    for k in range(times.shape[0]):
        count_monitor += monitor(times[k],lengths[k],tau,alarm,feature,threshold,left,right,leaf)[0]
        x=segment_features(lengths[k],0,lengths.shape[1]-1,times[k,-1]-times[k,0])
        count_record += votes(x,feature,threshold,left,right,leaf)>=alarm
    return count_monitor,count_record

def check_upstream():
    info=json.loads((UPSTREAM/'UPSTREAM.json').read_text())
    assert info['commit']==UPSTREAM_COMMIT
    for name,wanted in info['files'].items():
        actual=hashlib.sha256((UPSTREAM/name).read_bytes()).hexdigest()
        if actual!=wanted:raise ValueError('Changed upstream file: '+name)
    return info

def model_file(ds,tau):
    key=f'{ds}_{tau}_{MODEL_SEED}_standard.npz'
    # Fixed reference model identity avoids confounding this comparison with refitting.
    return ROOT/'recorded_results/models'/key

def load_model(ds,tau):
    key=(ds,tau)
    if key not in _MODELS:
        p=model_file(ds,tau);z=np.load(p)
        _MODELS[key]=(int(z['alarm']),tuple(z[k] for k in ['feature','threshold','left','right','leaf']))
    return _MODELS[key]

def stable_seed(ds,beta,identity):
    return int(hashlib.sha256(f'certta-release-v1:{ds}:{beta}:{identity}'.encode()).hexdigest()[:8],16)

def one_record(task):
    ds,row,beta_ms,draws=task
    seed=stable_seed(ds,beta_ms,row['id'])
    np.random.seed(seed);random.seed(seed)
    flow={'timestamp':(np.asarray(row['times'],np.float64)/1e6).tolist(),
          'direction_length':row['lengths'],'packet_num':len(row['times']),
          'label':row['label'],'source_file':row['source']}
    params={'beta_time_ms':beta_ms,'beta_length':None,'pr_sel':PR_SEL}
    start=time.perf_counter()
    sampled=generate_smoothing_samples(flow,params,draws,pcap_level=False)
    generation_seconds=time.perf_counter()-start
    start=time.perf_counter()
    times=np.rint(np.array([x['timestamp'] for x in sampled])*1e6).astype(np.int64)
    lengths=np.array([x['direction_length'] for x in sampled],np.int64)
    conversion_seconds=time.perf_counter()-start
    n=flow['packet_num'];d=math.ceil(PR_SEL*n)
    results=[]
    for tau in TAUS:
        alarm,model=load_model(ds,tau)
        start=time.perf_counter();counts=sample_counts(times,lengths,tau,alarm,*model)
        inference_seconds=time.perf_counter()-start
        original_times=np.array(row['times'],np.int64);original_lengths=np.array(row['lengths'],np.int64)
        clean_monitor=bool(monitor(original_times,original_lengths,tau,alarm,*model)[0])
        clean_record=bool(votes(segment_features(original_lengths,0,n-1,original_times[-1]),*model)>=alarm)
        for adapter,count,base_positive in zip(['idle_monitor','one_record'],counts,[clean_monitor,clean_record]):
            # The positive class is fixed in advance; no post-selection of a class.
            p=float(count)/draws
            lower=float(p_A_lower_confidence_bound(p,draws,ALPHA))
            r_ms=0.0
            if lower>0.5:
                region=radius_joint_exp(lower,d,None,beta_ms,n,pcap_level=False)
                matches=[float(z[3]) for z in region if tuple(z[:3])==(0,0,0)]
                if len(matches)!=1:raise RuntimeError('Unexpected delay-only region')
                r_ms=matches[0]
                expected=beta_ms*math.sqrt(2/math.pi)*math.log(.5/(1-lower))
                assert np.isclose(r_ms,expected,atol=1e-10,rtol=1e-12)
            # Keep the radius exactly as reported upstream (milliseconds -> us).
            # This is conservative in original gap units because the sampler
            # also scales its inputs by sqrt(2/pi), while beta is unscaled here.
            radius_us=1000*r_ms
            results.append({'dataset':ds,'id':row['id'],'group':row['group'],
                'category':row['category'],'label':row['label'],'packets':n,
                'selected_packets':d,'tau_us':tau,'model_seed':MODEL_SEED,
                'beta_ms':beta_ms,'pr_sel':PR_SEL,'draws':draws,'alpha':ALPHA,
                'random_seed':seed,'adapter':adapter,'positive_draws':int(count),
                'positive_fraction':p,'positive_probability_lower':lower,
                'empirical_positive':int(count>draws/2),'base_positive':int(base_positive),
                'radius_us':radius_us,'sampling_seconds':generation_seconds,
                'conversion_seconds':conversion_seconds,
                'paired_adapter_inference_seconds':inference_seconds})
    return results

def group_bootstrap(rows,budget,seed=20261213,draws=2000):
    groups=sorted(set(r['group'] for r in rows));rng=np.random.default_rng(seed)
    numerator=np.array([sum(r['group']==g and r['radius_us']>budget for r in rows) for g in groups])
    denominator=np.array([sum(r['group']==g for r in rows) for g in groups])
    ii=rng.integers(0,len(groups),(draws,len(groups)))
    ratio=numerator[ii].sum(1)/denominator[ii].sum(1)
    return np.quantile(ratio,[.025,.975]).tolist()

def summarize(records):
    out=[]
    keys=sorted(set((r['dataset'],r['tau_us'],r['beta_ms'],r['adapter']) for r in records))
    for key in keys:
        subset=[r for r in records if (r['dataset'],r['tau_us'],r['beta_ms'],r['adapter'])==key]
        mal=[r for r in subset if r['label']==1];ben=[r for r in subset if r['label']==0]
        out.append({'dataset':key[0],'tau_us':key[1],'beta_ms':key[2],'adapter':key[3],
            'test_transcripts':len(subset),'malicious':len(mal),'benign':len(ben),
            'malicious_groups':len(set(r['group'] for r in mal)),
            'base_tpr':float(np.mean([r['base_positive'] for r in mal])),
            'base_fpr':float(np.mean([r['base_positive'] for r in ben])),
            'smoothed_empirical_tpr':float(np.mean([r['empirical_positive'] for r in mal])),
            'smoothed_empirical_fpr':float(np.mean([r['empirical_positive'] for r in ben])),
            'median_sampling_ms':1000*float(np.median([r['sampling_seconds'] for r in subset])),
            'median_paired_inference_ms':1000*float(np.median([r['paired_adapter_inference_seconds'] for r in subset])),
            'budgets':{str(b):{'certified_positive':int(sum(r['radius_us']>b for r in mal)),
               'certified_detection':float(np.mean([r['radius_us']>b for r in mal])),
               'conditional_group_bootstrap95':group_bootstrap(mal,b)} for b in BUDGETS_US}})
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',default=['TIISSRC23','CICDOH20'])
    ap.add_argument('--betas-ms',nargs='+',type=float,default=[10,40,100,250])
    ap.add_argument('--draws',type=int,default=1000)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--limit',type=int,default=0,help='Optional smoke-test record limit; zero is full test set')
    ap.add_argument('--output-prefix',default='revision_external')
    args=ap.parse_args();upstream=check_upstream();out=ROOT/'results';out.mkdir(exist_ok=True)
    start=time.perf_counter();records=[];models={};blocks=[]
    for ds in args.datasets:
        rows=json.loads((ROOT/'data/processed'/f'{ds}.json').read_text())
        selected=sorted([r for r in rows if r['split']=='test'],key=lambda r:r['id'])
        if args.limit:selected=selected[:args.limit]
        for tau in TAUS:
            p=model_file(ds,tau);models[f'{ds}_{tau}']={'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            alarm,model=load_model(ds,tau)
            tt=np.array([selected[0]['times']],np.int64);ll=np.array([selected[0]['lengths']],np.int64)
            sample_counts(tt,ll,tau,alarm,*model)
        for beta_ms in args.betas_ms:
            begin=time.perf_counter()
            tasks=[(ds,r,beta_ms,args.draws) for r in selected]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                chunk=list(pool.map(one_record,tasks,chunksize=8))
            block=[r for group in chunk for r in group];records.extend(block)
            blocks.append({'dataset':ds,'beta_ms':beta_ms,'unique_transcripts':len(selected),
                           'wall_seconds':time.perf_counter()-begin})
            (out/(args.output_prefix+'_records.jsonl')).write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in records)+'\n')
            print(json.dumps(blocks[-1]),flush=True)
    summary=summarize(records)
    (out/(args.output_prefix+'_summary.json')).write_text(json.dumps(summary,indent=2))
    manifest={'benchmark':'CertTA released kernels with explicit base-classifier adapters',
              'upstream':upstream,'arguments':vars(args),'platform':platform.platform(),
              'models':models,'blocks':blocks,'wall_seconds':time.perf_counter()-start,
              'guarantee':'Individual confidence 1-alpha for fixed positive class; not simultaneous confidence across records.',
              'radius_units':'Unmodified upstream non-PCAP radius in ms multiplied by 1000. No upward rescaling.',
              'sampling_semantics':'Upstream packet sampling order, direction normalization, and sqrt(2/pi) rescaling retained.',
              'adapters':{'idle_monitor':'Re-export each sampled sequence with idle timeout, then OR alarms.',
                          'one_record':'Classify each sampled sequence once without idle splitting.'},
              'inference_timing':'Inference time includes both adapters; sampling is shared across tau and adapter.',
              'coverage_interval':'Grouped bootstrap conditional on fixed model and sampled certificate outputs.'}
    (out/(args.output_prefix+'_manifest.json')).write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'completed_records':len(records),'wall_seconds':manifest['wall_seconds']}),flush=True)

if __name__=='__main__':main()
