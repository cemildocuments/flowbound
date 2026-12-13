"""Produce machine-readable statistical summaries of the completed experiments."""
import json,hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
from run_experiments import load
from flowbound.core import INF

def jsonl(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def bootstrap(rows,values,reps=10000,seed=501):
 rng=np.random.default_rng(seed);cats=sorted(set(r['category'] for r in rows));stats=[]
 for cat in cats:
  groups=sorted(set(r['group'] for r in rows if r['category']==cat));pairs=[]
  for g in groups:
   idx=[i for i,r in enumerate(rows) if r['group']==g];pairs.append([sum(values[i] for i in idx),len(idx)])
  stats.append(np.array(pairs,float))
 sums=np.zeros(reps);counts=np.zeros(reps)
 for a in stats:
  idx=rng.integers(0,len(a),(reps,len(a)));sums+=a[idx,0].sum(axis=1);counts+=a[idx,1].sum(axis=1)
 return np.quantile(sums/counts,[.025,.975]).tolist()
def main():
 summary=json.loads(Path('results/main_summary.json').read_text());out={'main':[],'baselines':[],'witnesses':{},'groups':{},'class_results':[],'diagnostics':{}}
 for ds in ['CICDOH20','TIISSRC23']:
  rows=load(ds);test=[r for r in rows if r['split']=='test']
  out['groups'][ds]={'packet_quantiles':np.quantile([len(r['times']) for r in test],[0,.5,1]).tolist(),'records_100_packets':sum(len(r['times'])==100 for r in test),'test_categories':dict(Counter(str(r['category']) for r in test))}
  for tau in [100000,1000000,5000000,15000000,30000000]:
   a=[r for r in summary if r['dataset']==ds and r['tau']==tau]
   q={'dataset':ds,'tau':tau}
   for k in ['test_tpr','test_fpr']:
    v=[r[k] for r in a];q[k+'_mean']=float(np.mean(v));q[k+'_sd']=float(np.std(v,ddof=1))
   for k in ['radius','fixed_radius','split_radius']:
    v=[r['curves']['1'][k] for r in a];q[k+'_mean']=float(np.mean(v));q[k+'_sd']=float(np.std(v,ddof=1))
   out['main'].append(q)
   r=jsonl(f'results/{ds}_{tau}_17_standard.jsonl');m=[x for x in r if x['label']]
   if tau in [100000,5000000]:
    vals=[float(x['fixed_radius']>tau)-float(x['radius']>tau) for x in m]
    out['diagnostics'][ds+str(tau)]={'paired_gap':np.mean(vals),'gap_ci95':bootstrap(m,vals),'malicious':len(m),'clean_detected':sum(x['clean'] for x in m),'infinite':sum(x['radius']>=INF for x in m),'finite_clean':sum(0<x['radius']<INF for x in m),'fixed_overestimates':sum(x['fixed_radius']>x['radius'] and x['clean'] for x in m),'joint_better_than_cut':sum(x['split_radius']>x['radius'] and x['clean'] for x in m)}
    for cat in sorted(set(x['category'] for x in m)):
     sub=[x for x in m if x['category']==cat];out['class_results'].append({'dataset':ds,'tau':tau,'category':cat,'n':len(sub),'clean':sum(x['clean'] for x in sub),'certified':sum(x['radius']>tau for x in sub),'fixed':sum(x['fixed_radius']>tau for x in sub)})
    bas=jsonl(f'results/baselines_{ds}_{tau}.jsonl');bm=[x for x in bas if x['label']];bb=[x for x in bas if not x['label']];truth={x['id']:x for x in r}
    b={'dataset':ds,'tau':tau,'search':{},'smoothing':{}}
    for B in [.1,.5,1,2,4]:
     clean_survive=[x for x in bm if not x['search'][str(B)]['evaded']];b['search'][str(B)]={'survive':len(clean_survive),'exact':sum(x['radius']>int(B*tau) for x in m),'missed_feasible':sum(truth[x['id']]['radius']<=int(B*tau) for x in clean_survive)}
     assert all(truth[x['id']]['radius']<=int(B*tau) for x in bm if x['search'][str(B)]['evaded'])
    for scale in ['0.01','0.05','0.25']:
     b['smoothing'][scale]={'tpr':np.mean([x['smoothing'][scale]['majority'] for x in bm]),'fpr':np.mean([x['smoothing'][scale]['majority'] for x in bb]),'certified_0.1':sum(x['smoothing'][scale]['certified_budget_max']>=int(.1*tau) for x in bm)/len(bm),'certified_1':sum(x['smoothing'][scale]['certified_budget_max']>=tau for x in bm)/len(bm)}
    out['baselines'].append(b)
 allrows=[]
 for p in sorted(Path('results').glob('*_standard.jsonl')):
  if not p.name.startswith('pilot'):allrows+=jsonl(p)
 out['witnesses']={'configurations':len(summary),'test_evaluations':len(allrows),'finite_detected_malicious':sum(r['label'] and r['clean'] and r['radius']<INF for r in allrows),'radius_order_violations':sum(r['radius']>min(r['fixed_radius'],r['split_radius']) for r in allrows)}
 replay=json.loads(Path('results/replay.json').read_text());rr=replay['records'];out['replay']={'n':len(rr),'eligible':replay['eligible'],'clean_detected':sum(x['clean_alarm'] for x in rr),'nominal_evaded':sum(not x['nominal_alarm'] for x in rr),'observed_evaded':sum(not x['observed_alarm'] for x in rr),'cost_us_min_median_max':np.quantile([x['observed_cost_us'] for x in rr],[0,.5,1]).tolist(),'overhead_us_min_median_max':np.quantile([x['scheduler_overhead_us'] for x in rr],[0,.5,1]).tolist()}
 Path('results/statistics.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item()));print(json.dumps(out,indent=2,default=lambda x:x.item()))
if __name__=='__main__':main()
