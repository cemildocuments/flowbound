"""Independent record, threshold, witness and summary audit of extension studies.

The scalar monitor below is separately implemented in ordinary Python and does
not call the experiment implementations' feature extractors or monitor code.
This is implementation validation; exhaustive optimum tests remain separately
recorded by the extension test suites.
"""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/editorial'
INF=2**60

def read(p):return json.loads(p.read_text())
def readl(p):return [json.loads(s) for s in p.read_text().splitlines()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def partition(t,tau):return [0]+[i for i in range(1,len(t)) if int(t[i])-int(t[i-1])>=tau]+[len(t)]
def features(t,l):
 t=list(map(int,t));l=list(map(int,l));a=list(map(abs,l));n=len(l);s=sum(a);d=t[-1]-t[0]
 return [n,s,min(a),max(a),s//n,sum(x>0 for x in l),sum(x for x in l if x>0),sum(x*x for x in l)//n,d,d//max(1,n-1),n*1000000//(d+1),s*1000000//(d+1),max([b-a for a,b in zip(t,t[1:])],default=0)]
def scalar_monitor(t,l,tau,alarm,m):
 fs,th,left,right,leaf=m;highest=0;p=partition(t,tau)
 for a,b in zip(p,p[1:]):
  x=features(t[a:b],l[a:b]);score=0
  for f,h,le,ri,va in zip(fs,th,left,right,leaf):
   k=0
   while f[k]>=0:k=le[k] if x[f[k]]<=h[k] else ri[k]
   score+=va[k]
  highest=max(highest,score)
 return highest>=alarm,highest

def model(path):
 z=np.load(path);m=tuple(z[k] for k in ['feature','threshold','left','right','leaf']);return m,tuple(a.tolist() for a in m),int(z['alarm'])
def assignment(rows,split):
 if not split:return rows
 d={}
 for category in sorted(set(r['category'] for r in rows)):
  gg=sorted(set(r['group'] for r in rows if r['category']==category),key=lambda g:hashlib.sha256((f'flowbound-revision-split-{split}:'+g).encode()).hexdigest())
  nt=max(1,round(.2*len(gg)));nv=max(1,round(.15*len(gg)))
  for i,g in enumerate(gg):d[g]='test' if i<nt else 'valid' if i<nt+nv else 'train'
 return [dict(r,split=d[r['group']]) for r in rows]

def check_threshold(rows,tau,k,m):
 scores=[scalar_monitor(r['times'],r['lengths'],tau,k,m)[1] for r in rows if r['split']=='valid' and not r['label']]
 assert k==sorted(scores,reverse=True)[int(.01*len(scores))]+1
 return len(scores),sum(v>=k for v in scores)/len(scores)

def check_summary(rr,s,methods):
 ma=[r for r in rr if r['label']];be=[r for r in rr if not r['label']]
 assert len(ma)==s['malicious'] and len(be)==s['benign']
 assert sum(r['clean'] for r in ma)==s['clean_detected']
 assert sum(r['clean'] for r in be)==s['false_positives']
 for b,c in s['curves'].items():
  for name in methods:assert c[name]==sum(r[name]>int(b) for r in ma),(name,b,c)
 return ma,be

def main():
 start=time.perf_counter();source={};data={ds:read(ROOT/'data/processed'/f'{ds}.json') for ds in ['TIISSRC23','CICDOH20']}
 expected_maxgap=read(OUT/'maxgap_summary_all.json');expected_buffer=read(OUT/'buffering_summary.json')['summaries']
 assert len(expected_maxgap)==20 and len(expected_buffer)==20
 counts={'maxgap':{'configurations':0,'records':0,'thresholds':0,'witnesses':0,'recomputed_optima':0},'buffering':{'configurations':0,'records':0,'thresholds':0,'witnesses':0,'recomputed_optima':0},'ablation':{'configurations':0,'records':0,'thresholds':0,'witnesses':0,'static_identities':0}}
 notes=[]
 from flowbound.maxgap import certify_maxgap
 from flowbound.buffering import certify_buffered
 for group,summaries in [('maxgap',expected_maxgap),('buffering',expected_buffer)]:
  for s in summaries:
   p=OUT/(s['key']+'.jsonl');source[str(p.relative_to(ROOT))]=digest(p);rr=readl(p);ds=s['dataset'];split=s['split'];tau=s.get('timeout_us',s.get('tau'));rows=assignment(data[ds],split);test={r['id']:r for r in rows if r['split']=='test'}
   assert set(test)==set(r['id'] for r in rr)
   path=OUT/'maxgap_models'/(s['key']+'.npz') if group=='maxgap' else ROOT/s['model_path'];array,scalar,k=model(path);source[str(path.relative_to(ROOT))]=digest(path)
   nv,fpr=check_threshold(rows,tau,k,scalar);counts[group]['thresholds']+=1
   baseline_path=ROOT/s['baseline_path'];baseline={r['id']:r for r in readl(baseline_path)};assert digest(baseline_path)==s['baseline_sha256'];assert set(baseline)==set(test)
   if group=='maxgap':
    assert k==s['alarm'] and nv==s['validation_benign'] and abs(fpr-s['validation_fpr'])<1e-12
    check_summary(rr,s['thirteen_feature'],['radius','fixed_radius','split_radius']);check_summary(list(baseline.values()),s['twelve_feature'],['radius','fixed_radius','split_radius'])
    assert int(np.sum(array[0]==12))==s['maximum_gap_nodes']>0
   else:
    assert digest(path)==s['model_sha256'] and digest(p)==s['records_sha256'];check_summary(rr,s,['gap_radius','gap_fixed_radius','buffered_radius','buffered_fixed_radius'])
   for r in rr:
    x=test[r['id']];t=np.array(x['times'],np.int64);l=x['lengths'];clean,score=scalar_monitor(t,l,tau,k,scalar)
    assert int(clean)==r['clean'] and int(score)==r['score'];assert r['label']==x['label'] and r['group']==x['group'] and r['category']==x['category']
    counts[group]['records']+=1
    if group=='maxgap':
     assert 0<=r['radius']<=min(r['fixed_radius'],r['split_radius']);assert (r['radius']>0)==bool(clean)
     if 'delays' in r:
      delay=np.array(r['delays'],np.int64);assert len(delay)==len(t)-1 and np.all(delay>=0) and sum(delay)==r['radius'];y=t+np.r_[0,np.cumsum(delay)];assert not scalar_monitor(y,l,tau,k,scalar)[0];counts[group]['witnesses']+=1
    else:
     old=baseline[r['id']];assert r['gap_radius']==old['radius'] and r['gap_fixed_radius']==old['fixed_radius'];assert r['clean']==old['clean'] and r['score']==old['score']
     assert 0<=r['buffered_radius']<=min(r['buffered_fixed_radius'],r['gap_radius']);assert r['buffered_fixed_radius']<=r['gap_fixed_radius']
     if not clean:assert r['buffered_radius']==r['buffered_fixed_radius']==0
     for prefix in ['buffered','buffered_fixed']:
      if prefix+'_times' not in r:continue
      y=np.array(r[prefix+'_times'],np.int64);assert y.shape==t.shape and y[0]==0 and np.all(y>=t) and np.all(np.diff(y)>=0);assert y[-1]-t[-1]==r[prefix+'_radius'];assert not scalar_monitor(y,l,tau,k,scalar)[0]
      pp=partition(y,tau);assert r[prefix+'_segments']==[[a,b-1] for a,b in zip(pp,pp[1:])]
      if prefix=='buffered_fixed':assert partition(y,tau)==partition(t,tau)
      else:
       og=np.diff(t);ng=np.diff(y);assert int(np.sum(ng<og))==r['compressed_gaps'];assert int(np.sum((og>=tau)&(ng<tau)))==r['removed_cuts'];assert int(np.sum((og<tau)&(ng>=tau)))==r['added_cuts'];assert int(max(y-t))==r['max_packet_wait_us'] and int(sum(y-t))==r['sum_packet_wait_us']
      counts[group]['witnesses']+=1
   if group=='maxgap':
    for budget,change in s['paired_certificate_changes'].items():
     differences=[int(r['radius']>int(budget))-int(baseline[r['id']]['radius']>int(budget)) for r in rr if r['label']]
     assert change['newly_certified']==sum(d==1 for d in differences) and change['lost_certificates']==sum(d==-1 for d in differences)
   else:
    det=[r for r in rr if r['label'] and r['clean']]
    assert sum(r['buffered_radius']==0 for r in det)==s['zero_cost_evasions_of_clean_detected'];assert sum(r['buffered_radius']<r['gap_radius'] for r in det)==s['strict_buffering_improvements'];assert sum(r['buffered_fixed_radius']<r['gap_fixed_radius'] for r in det)==s['strict_fixed_buffering_improvements']
   chosen=sorted([r for r in rr if r['label'] and r['clean']],key=lambda r:r['id'])[:2]
   for r in chosen:
    x=test[r['id']];t=np.array(x['times'],np.int64);l=np.array(x['lengths'],np.int64)
    result=certify_maxgap(t,l,tau,k,array,True) if group=='maxgap' else certify_buffered(t,l,tau,k,array,True)
    keys=['radius','fixed_radius','split_radius'] if group=='maxgap' else ['buffered_radius','buffered_fixed_radius']
    for key in keys:assert result[key]==r[key]
    counts[group]['recomputed_optima']+=1
   counts[group]['configurations']+=1
  print(group,counts[group],flush=True)
 # Re-audit feature arms using the independent scalar monitor and calibration.
 summaries=read(OUT/'feature_ablation_summary.json');records=readl(OUT/'feature_ablation_records.jsonl')
 for s in summaries:
  rr=[r for r in records if r['ablation_key']==s['key']];rows=data[s['dataset']];test={r['id']:r for r in rows if r['split']=='test'};a,m,k=model(OUT/'feature_models'/(s['key']+'.npz'));nv,fpr=check_threshold(rows,s['tau_us'],k,m);assert nv==s['validation_benign'] and abs(fpr-s['validation_fpr'])<1e-12 and k==s['alarm']
  assert set(test)==set(r['id'] for r in rr);counts['ablation']['thresholds']+=1
  ma=[r for r in rr if r['label']];be=[r for r in rr if not r['label']];assert len(ma)==s['malicious'] and len(be)==s['benign'];assert sum(r['clean'] for r in ma)==s['clean_detected'] and sum(r['clean'] for r in be)==s['false_positives']
  for b,c in s['curves'].items():
   for name,field in [('certified','radius'),('fixed_certified','fixed_radius'),('cut_only_certified','split_radius')]:assert c[name]==sum(r[field]>int(b) for r in ma)
   if s['clean_detected']:assert abs(c['conditional_cdr']-c['certified']/s['clean_detected'])<1e-12
  for r in rr:
   x=test[r['id']];t=np.array(x['times'],np.int64);l=x['lengths'];clean,score=scalar_monitor(t,l,s['tau_us'],k,m);assert int(clean)==r['clean'] and score==r['score'];counts['ablation']['records']+=1
   if s['arm']=='static_only':assert r['fixed_radius']==(INF if clean else 0) and r['radius']==r['split_radius'];counts['ablation']['static_identities']+=1
   if 'delays' in r:
    d=np.array(r['delays'],np.int64);assert len(d)==len(t)-1 and np.all(d>=0) and sum(d)==r['radius'];assert not scalar_monitor(t+np.r_[0,np.cumsum(d)],l,s['tau_us'],k,m)[0];counts['ablation']['witnesses']+=1
  for cat,c in s['categories'].items():
   cr=[r for r in rr if r['category']==int(cat)];assert len(cr)==c['transcripts'] and sum(r['clean'] for r in cr)==c['clean_detected']
   for b,curves in c['curves'].items():
    for name,field in [('certified','radius'),('fixed_certified','fixed_radius'),('cut_only_certified','split_radius')]:assert curves[name]==sum(r[field]>int(b) for r in cr)
  counts['ablation']['configurations']+=1
 print('ablation',counts['ablation'],flush=True)
 tests={name:read(OUT/name) for name in ['maxgap_checks.json','buffering_checks.json']};assert all(t['discrepancies']==0 for t in tests.values())
 source.update({name:digest(ROOT/name) for name in ['flowbound/maxgap.py','flowbound/buffering.py','run_maxgap.py','run_buffering.py','run_feature_ablation.py','audit_editorial.py']})
 result={'status':'PASS','counts':counts,'test_summaries':tests,'seconds':time.perf_counter()-start,'source_sha256':source,'warnings':['Maximum-gap and twelve-feature predictors are different fits; their radii have no inclusion ordering.','Buffering CDR at zero cost can be below clean TPR because the final timestamp may stay unchanged while earlier packets wait.','Runtime under concurrent workloads is descriptive, not a controlled speedup benchmark.']}
 (OUT/'audited_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({'status':'PASS','counts':counts,'seconds':result['seconds']},indent=2))
if __name__=='__main__':main()
