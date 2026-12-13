"""Independently replay every recorded 13-feature decision and finite witness."""
from pathlib import Path
import hashlib,json,runpy,time
import numpy as np
from run_experiments import load

def main():
    namespace=runpy.run_path('tests/test_maxgap.py');independent=namespace['python_monitor']
    folder=Path('results/editorial');summaries=json.loads((folder/'maxgap_summary_all.json').read_text())
    data={dataset:{row['id']:row for row in load(dataset)} for dataset in ['CICDOH20','TIISSRC23']}
    clean_checked=0;witnesses=0;started=time.perf_counter()
    for meta in summaries:
        packed=np.load(folder/'maxgap_models'/(meta['key']+'.npz'))
        model=tuple(packed[key] for key in ['feature','threshold','left','right','leaf']);alarm=int(packed['alarm']);tau=meta['timeout_us']
        records=[json.loads(line) for line in (folder/(meta['key']+'.jsonl')).read_text().splitlines()]
        for record in records:
            original=data[meta['dataset']][record['id']];times=original['times'];lengths=original['lengths']
            assert independent(times,lengths,tau,alarm,model)==bool(record['clean']),(meta['key'],record['id'],'clean')
            clean_checked+=1
            if 'delays' in record:
                delays=np.asarray(record['delays'],np.int64)
                assert np.all(delays>=0) and int(delays.sum())==record['radius']
                altered=times+np.r_[0,np.cumsum(delays)]
                assert not independent(altered,lengths,tau,alarm,model),(meta['key'],record['id'],'witness')
                witnesses+=1
    protocol=json.loads((folder/'maxgap_protocol_all.json').read_text())
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in protocol['source_sha256'].items())
    result={'models':len(summaries),'independently_checked_clean_records':clean_checked,'independently_replayed_witnesses':witnesses,'discrepancies':0,'seconds':time.perf_counter()-started,'method':'Separate Python feature construction, exporter segmentation, and tree traversal from tests/test_maxgap.py; no calls to maxgap scorer or witness constructor.'}
    (folder/'maxgap_independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
