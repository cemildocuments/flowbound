"""Independently summarize and validate saved model-control experiment outputs."""
from pathlib import Path
import json, hashlib, sys, platform
import numpy as np
from flowbound.core import INF,monitor,apply_delay,segment_features,votes,certify
from flowbound.extensions import certify_constrained
from run_revision import assign,fit_revision,load
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/revision'
def readl(p):return [json.loads(x) for x in p.read_text().splitlines()]
def model(key):
 z=np.load(OUT/'models'/f'{key}.npz');return tuple(z[k] for k in ['feature','threshold','left','right','leaf']),int(z['alarm'])
def stats(x):return dict(zip(['min','q25','median','q75','max'],map(float,np.quantile(x,[0,.25,.5,.75,1])))) if len(x) else None
def main():
 data={d:load(d) for d in ['TIISSRC23','CICDOH20']};lookup={d:{r['id']:r for r in rows} for d,rows in data.items()}
 results={};checks={'summary_files':0,'records':0,'nominal_witnesses':0,'exact_recomputations':0,'constraints_recomputed':0,'original_model_agreements':0,'input_checksums':0}
 for item in json.loads((ROOT/'input_manifest.json').read_text())['files']:
  assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256'];checks['input_checksums']+=1
 for f in sorted(OUT.glob('*.summary.json')):
  s=json.loads(f.read_text());rr=readl(f.with_name(f.name.replace('.summary.json','.jsonl')));ds=s['dataset'];tau=s['timeout_us'];key=s['key'];mk=ds+'_frozen100ms' if s['policy']=='frozen' else key;m,k=model(mk)
  tr=[r for r in rr if r['label']];bn=[r for r in rr if not r['label']]
  assert len(tr)==s['malicious'] and len(bn)==s['benign'];assert sum(r['clean'] for r in tr)==s['clean_detected'];assert sum(r['clean'] for r in bn)==s['false_positives']
  for budget,curves in s['curves'].items():
   for method,count in curves.items():assert sum(r[method]>int(budget) for r in tr)==count
  checks['summary_files']+=1
  for r in rr:
   inp=lookup[ds][r['id']];t,l=inp['times'],inp['lengths'];clean,score=monitor(t,l,tau,k,*m)
   assert int(clean)==r['clean'] and int(score)==r['score']
   assert r['radius']<=min(r['fixed_radius'],r['split_radius']) and (r['radius']>0)==bool(clean)
   if 'delays' in r:
    delay=np.array(r['delays'],np.int64);assert np.all(delay>=0) and delay.sum()==r['radius'];assert not monitor(apply_delay(t,delay),l,tau,k,*m)[0];checks['nominal_witnesses']+=1
   checks['records']+=1
  for r in sorted(rr,key=lambda r:r['id'])[:2]:
   inp=lookup[ds][r['id']];cert=certify(inp['times'],inp['lengths'],tau,k,m)
   for name in ['radius','fixed_radius','split_radius']:assert cert[name]==r[name]
   checks['exact_recomputations']+=1
  results[key]={**s,'clean_tpr':s['clean_detected']/len(tr),'test_fpr':s['false_positives']/len(bn),'conditional_curves':{b:c['radius']/s['clean_detected'] for b,c in s['curves'].items()}}
 for ds in data:
  for tau in [100000,5000000]:
   key=f'{ds}_s0_rf_17_refit_{tau}';m,k=model(key);old=np.load(ROOT/'recorded_results/models'/f'{ds}_{tau}_17_standard.npz')
   assert int(old['alarm'])==k
   for name,arr in zip(['feature','threshold','left','right','leaf'],m):assert np.array_equal(old[name],arr)
   checks['original_model_agreements']+=1
 constraints=[]
 for tau in [100000,5000000]:
  key=f'TIISSRC23_s0_rf_17_refit_{tau}';m,k=model(key);rr=readl(OUT/f'{key}.jsonl');clean={r['id']:r['clean'] for r in rr}
  cs=readl(OUT/f'constraints_{tau}.jsonl')
  for c in cs:
   inp=lookup['TIISSRC23'][c['id']];direction=c['direction'];j=c['jitter_us'];allowed=np.ones(len(inp['times'])-1,dtype=bool) if direction==0 else inp['lengths'][1:]*direction>0
   cert=certify_constrained(inp['times'],inp['lengths'],tau,k,m,allowed,j,True);assert cert['radius']==c['radius'];assert cert.get('delays')==c.get('delays');checks['constraints_recomputed']+=1
  for d,j in sorted(set((r['direction'],r['jitter_us']) for r in cs)):
   a=[r for r in cs if r['direction']==d and r['jitter_us']==j];det=[r for r in a if clean[r['id']]]
   constraints.append({'tau_us':tau,'direction':d,'jitter_us':j,'malicious':len(a),'clean_detected':len(det),'positive_certified_at_100ms':sum(r['radius']>100000 for r in a) if j==0 else None,'detected_evading_nominal_100ms':sum(r['radius']<=100000 for r in det),'detected_evading_total_100ms':sum(r['radius']+(len(lookup['TIISSRC23'][r['id']]['times'])-1)*j<=100000 for r in det),'nominal_cost_quantiles_us':stats([r['radius'] for r in det if r['radius']<INF])})
 fragments={}
 for tau in [100000,5000000]:
  key=f'TIISSRC23_s0_rf_17_refit_{tau}';m,k=model(key);rr=readl(OUT/f'{key}.jsonl');selected=[r for r in rr if r['label'] and r['clean'] and r['radius']<=100000]
  sizes=[];scores=[];margin=[];parts=[];singletons=0
  for r in selected:
   inp=lookup['TIISSRC23'][r['id']];t=apply_delay(inp['times'],np.array(r['delays'],np.int64));l=inp['lengths'];cuts=np.r_[0,np.where(np.diff(t)>=tau)[0]+1,len(t)];parts.append(len(cuts)-1)
   for i,j in zip(cuts[:-1],cuts[1:]):
    score=votes(segment_features(l,int(i),int(j-1),int(t[j-1]-t[i])),*m);sizes.append(int(j-i));scores.append(float(score)/(32*65535));margin.append(float(k-score)/(32*65535));singletons+=j-i==1
  fragments[str(tau)]={'budget_us':100000,'initially_detected_evading_transcripts':len(selected),'fragments':len(sizes),'singleton_fragments':int(singletons),'fragment_size_quantiles':stats(sizes),'fragment_score_quantiles':stats(scores),'normalized_alarm_threshold':k/(32*65535),'score_margin_quantiles':stats(margin),'segments_per_transcript_quantiles':stats(parts)}
 fidelity={}
 for family in ['rf','gbdt']:
  fs=[s['fidelity'] for s in results.values() if s['family']==family and s['policy']!='frozen']
  fidelity[family]={'evaluations':len(fs),'records':sum(s['records'] for s in fs),'label_disagreements':sum(s['label_disagreements'] for s in fs),'max_score_error':max(s['max_score_error'] for s in fs),'min_kendall_tau_b':min(s['kendall_tau_b'] for s in fs)}
 # Independently refit one RF and one GBDT to verify exported arrays and fidelity metadata.
 for family in ['rf','gbdt']:
  key=f'TIISSRC23_s0_{family}_17_refit_100000';m,k=model(key);refitted,rk,meta=fit_revision(data['TIISSRC23'],100000,17,family)
  assert k==rk and all(np.array_equal(a,b) for a,b in zip(m,refitted));assert meta['fidelity']==results[key]['fidelity']
 checks['refitted_models']=2
 base=readl(OUT/'TIISSRC23_s0_rf_17_refit_100000.jsonl');det=[r for r in base if r['label'] and r['clean']]
 coincidence={'initially_detected':len(det),'strict_full_less_than_fixed':sum(r['radius']<r['fixed_radius'] for r in det),'fixed_certified_at_100ms':sum(r['fixed_radius']>100000 for r in det),'sets_equal':set(r['id'] for r in det if r['radius']<r['fixed_radius'])==set(r['id'] for r in det if r['fixed_radius']>100000)}
 report={'checks':checks,'environment':{'python':sys.version,'platform':platform.platform()},'summaries':results,'constraints':constraints,'fragments':fragments,'fidelity':fidelity,'count_coincidence':coincidence}
 (OUT/'audited_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='summaries'},indent=2))
if __name__=='__main__':main()
