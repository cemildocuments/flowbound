"""Compare regenerated scientific outputs with the recorded release."""
import json,math
from pathlib import Path
import numpy as np
SKIP={'seconds','batch_seconds','median_ms','p95_ms'}
def compare(a,b,path=''):
 if isinstance(a,dict):
  for k in a:
   if k not in SKIP:compare(a[k],b[k],path+'/'+k)
 elif isinstance(a,list):
  assert len(a)==len(b),(path,len(a),len(b))
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
 elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(path,a,b)
 else:assert a==b,(path,a,b)

def main():
 ref=Path('recorded_results');cur=Path('results');checked=0
 files=sorted(ref.glob('*_standard.jsonl'))+sorted(ref.glob('baselines_*.jsonl'))
 for p in files:
  a=[json.loads(x) for x in p.read_text().splitlines()];b=[json.loads(x) for x in (cur/p.name).read_text().splitlines()];compare(a,b,p.name);checked+=len(a)
 for name in ['cohorts.json','exhaustive_checks.json','interval_checks.json','main_summary.json']:
  compare(json.loads((ref/name).read_text()),json.loads((cur/name).read_text()),name)
 # Hardware-dependent measurements vary; model-size sensitivity is deterministic.
 if (cur/'extended.json').exists():compare(json.loads((ref/'extended.json').read_text())['sensitivity'],json.loads((cur/'extended.json').read_text())['sensitivity'],'sensitivity')
 count=0
 for p in sorted((ref/'models').glob('*.npz')):
  a=np.load(p);b=np.load(cur/'models'/p.name)
  for key in a.files:assert np.array_equal(a[key],b[key]),(p.name,key)
  count+=1
 result={'status':'PASS','scientific_record_comparisons':checked,'model_arrays_equal':count,'floating_tolerance':1e-12,'ignored_fields':sorted(SKIP)}
 (cur/'reproduction_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
