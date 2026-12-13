"""Prepare capture/connection-disjoint cohorts from the public CertTA sequences."""
import json,hashlib,collections
from pathlib import Path
import numpy as np

def main():
    summaries={};out=Path('data/processed');out.mkdir(parents=True,exist_ok=True)
    for ds in ['CICDOH20','TIISSRC23']:
        raw=json.loads((Path('data/certta/dataset')/ds/'json/all.json').read_text())
        unique={};invalid=0
        for row in sorted(raw,key=lambda r:r['source_file']):
            t=np.rint(np.array(row['timestamp'])*1e6).astype(np.int64);t-=t[0]
            l=np.array(row['direction_length'],np.int64)
            if len(t)<2 or len(t)!=len(l) or np.any(np.diff(t)<0):invalid+=1;continue
            signature=hashlib.sha256(t.tobytes()+l.tobytes()).hexdigest()
            if signature in unique:continue
            parts=row['source_file'].split('/')
            group='/'.join(parts[:-2] if ds=='CICDOH20' else parts[:-1])
            unique[signature]={'id':signature,'group':group,'connection':'/'.join(parts[:-1]),'source':row['source_file'],'category':int(row['label']),
                'label':int(row['label']>0 if ds=='CICDOH20' else row['label']>=2),'times':t.tolist(),'lengths':l.tolist()}
        records=list(unique.values());assignment={}
        for cat in sorted(set(r['category'] for r in records)):
            gs=sorted(set(r['group'] for r in records if r['category']==cat),key=lambda s:hashlib.sha256(('flowbound-2026-split-v1'+s).encode()).hexdigest())
            nv=max(1,round(.15*len(gs)));ne=max(1,round(.2*len(gs)))
            if len(gs)<3:raise ValueError((ds,cat,len(gs)))
            for i,g in enumerate(gs):assignment[g]='test' if i<ne else ('valid' if i<ne+nv else 'train')
        for r in records:r['split']=assignment[r['group']]
        (out/(ds+'.json')).write_text(json.dumps(records,separators=(',',':')))
        summaries[ds]={'source_records':len(raw),'invalid_or_singleton':invalid,'duplicates':len(raw)-invalid-len(records),'unique_records':len(records),
            'group_unit':'capture' if ds=='CICDOH20' else 'connection',
            'counts':{sp:{'records':sum(r['split']==sp for r in records),'benign':sum(r['split']==sp and r['label']==0 for r in records),'malicious':sum(r['split']==sp and r['label']==1 for r in records),'groups':len(set(r['group'] for r in records if r['split']==sp))} for sp in ['train','valid','test']}}
        for sp in ['train','valid','test']:
            for other in ['train','valid','test']:
                if sp!=other:assert not set(r['group'] for r in records if r['split']==sp)&set(r['group'] for r in records if r['split']==other)
    Path('results/cohorts.json').write_text(json.dumps(summaries,indent=2));print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
