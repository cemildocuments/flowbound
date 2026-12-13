"""Run independent MILP on preselected original full-length held-out transcripts."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time,argparse,hashlib,sys,platform,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from flowbound.core import certify,INF
from flowbound.milp import solve_joint

DATASET='TIISSRC23'
def job(args):
    row,tau,time_limit=args
    ar=np.load(f'recorded_results/models/{DATASET}_{tau}_17_standard.npz')
    model=tuple(ar[k] for k in ['feature','threshold','left','right','leaf']);alarm=int(ar['alarm']);tt=np.array(row['times'],np.int64);ll=np.array(row['lengths'],np.int64)
    # Warm the compiled verifier on a separate one-packet input, outside timing.
    certify(tt[:1],ll[:1],tau,alarm,model)
    start=time.perf_counter();exact=certify(tt,ll,tau,alarm,model,True);exactsec=time.perf_counter()-start
    solved=solve_joint(tt,ll,tau,alarm,model,time_limit)
    radius=int(exact['radius']);comparison=None
    if solved['optimal']:
        comparison=bool((radius>=INF and solved['infeasible']) or (radius<INF and not solved['infeasible'] and radius==solved['radius']))
        if not comparison:raise AssertionError((row['id'],tau,exact,solved))
    if solved['incumbent_valid']:
        assert solved['radius']>=radius
    return {'dataset':DATASET,'id':row['id'],'group':row['group'],'category':row['category'],'label':row['label'],'tau':tau,'packets':len(tt),'time_limit':time_limit,'exact_radius':None if radius>=INF else radius,'exact_infinite':bool(radius>=INF),'exact_seconds':exactsec,'agreement_when_solved':comparison,**solved}

def main():
    p=argparse.ArgumentParser();p.add_argument('--per-class',type=int,default=12);p.add_argument('--time-limit',type=float,default=20);p.add_argument('--workers',type=int,default=2);p.add_argument('--suffix',default='benchmark');a=p.parse_args()
    rows=json.loads(Path('data/processed/TIISSRC23.json').read_text());tests=[r for r in rows if r['split']=='test']
    chosen=[]
    for label in (0,1):
        eligible=[r for r in tests if r['label']==label]
        chosen.extend(sorted(eligible,key=lambda r:hashlib.sha256(('flowbound-milp-v1'+r['id']).encode()).hexdigest())[:a.per_class])
    jobs=[(r,tau,a.time_limit) for tau in (100000,5000000) for r in chosen]
    cfg={'selection':'first per class by sha256(flowbound-milp-v1 + id), no length truncation','per_class':a.per_class,'ids':[r['id'] for r in chosen],'timeouts_us':[100000,5000000],'workers':a.workers,'solver_time_limit_seconds':a.time_limit,'scipy':scipy.__version__,'python':sys.version,'platform':platform.platform()}
    cfg['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('flowbound/milp.py'),Path('run_solver.py'),Path('tests/test_milp.py')]}
    cfg['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('data/processed/TIISSRC23.json')]+[Path(f'recorded_results/models/{DATASET}_{tau}_17_standard.npz') for tau in (100000,5000000)]}
    cfg['requested_limit_note']='HiGHS time limit is soft; actual construction, optimizer, and total elapsed times are recorded separately.'
    Path('results').mkdir(exist_ok=True);out=Path('results')/f'revision_solver_{a.suffix}.jsonl';out.write_text('');Path('results/revision_solver_protocol.json').write_text(json.dumps(cfg,indent=2))
    allrows=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(job,jobs):
            allrows.append(r)
            with out.open('a') as f:f.write(json.dumps(r,separators=(',',':'))+'\n')
            print(json.dumps({k:r[k] for k in ['id','tau','packets','variables','status','optimal','radius','exact_radius','total_seconds','agreement_when_solved']}),flush=True)
    stats={'configurations':len(allrows),'unique_transcripts':len(chosen),'total_wall_seconds':time.perf_counter()-start,'optimal':sum(r['optimal'] for r in allrows),'timeouts':sum(r['status']==1 for r in allrows),'disagreements':sum(r['agreement_when_solved'] is False for r in allrows),'invalid_incumbents':sum(r['incumbent_valid'] is False for r in allrows),'by_timeout':{}}
    for tau in (100000,5000000):
        rr=[r for r in allrows if r['tau']==tau]
        stats['by_timeout'][str(tau)]={'count':len(rr),'solved':sum(r['optimal'] for r in rr),'infeasible':sum(r['infeasible'] for r in rr),'timeouts':sum(r['status']==1 for r in rr),'solver_median_seconds':float(np.median([r['solver_seconds'] for r in rr])),'build_median_seconds':float(np.median([r['build_seconds'] for r in rr])),'total_median_seconds':float(np.median([r['total_seconds'] for r in rr])),'exact_median_seconds':float(np.median([r['exact_seconds'] for r in rr])),'max_variables':max(r['variables'] for r in rr),'max_packets':max(r['packets'] for r in rr),'min_packets':min(r['packets'] for r in rr)}
    for tau in (100000,5000000):
        rr=[r for r in allrows if r['tau']==tau and (r['exact_infinite'] or r['exact_radius']>0)]
        stats['by_timeout'][str(tau)]['initially_detected']={'count':len(rr),'solved':sum(r['optimal'] for r in rr),'timeouts':sum(r['status']==1 for r in rr),'infeasible':sum(r['infeasible'] for r in rr),'total_median_seconds':float(np.median([r['total_seconds'] for r in rr])),'total_max_seconds':max(r['total_seconds'] for r in rr),'solver_median_seconds':float(np.median([r['solver_seconds'] for r in rr])),'build_median_seconds':float(np.median([r['build_seconds'] for r in rr])),'exact_median_seconds':float(np.median([r['exact_seconds'] for r in rr])),'exact_max_seconds':max(r['exact_seconds'] for r in rr)}
    with Path('results/revision_solver_table.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['timeout_us','initially_detected','solved','timeouts','MILP_total_median_ms','FLOWBOUND_median_ms','MILP_total_max_s'])
        for tau in (100000,5000000):
            q=stats['by_timeout'][str(tau)]['initially_detected'];w.writerow([tau,q['count'],q['solved'],q['timeouts'],1000*q['total_median_seconds'],1000*q['exact_median_seconds'],q['total_max_seconds']])
    Path(f'results/revision_solver_{a.suffix}_summary.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
