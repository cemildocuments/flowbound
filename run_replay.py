"""Local UDP timing replay of size/direction transcripts; no application traffic."""
import socket,time,struct,json,hashlib
from pathlib import Path
import numpy as np
from run_experiments import load
from run_baselines import read_model
from flowbound.core import *

def replay(t,lengths,delay):
 # One socket pair; synchronous receipt prevents compressing the target gaps.
 rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);rx.bind(('127.0.0.1',0));rx.settimeout(2)
 tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);observed=[];received=[];last=None
 for k,l in enumerate(lengths):
  if k:
   target=last+int(t[k]-t[k-1]+delay[k-1])*1000
   while True:
    remain=target-time.perf_counter_ns()
    if remain<=0:break
    if remain>300000:time.sleep((remain-150000)/1e9)
  payload=struct.pack('!Ib',k,1 if l>0 else -1)+bytes(abs(int(l))-5)
  tx.sendto(payload,rx.getsockname());data,_=rx.recvfrom(65535);last=time.perf_counter_ns();observed.append(last)
  idx,sgn=struct.unpack('!Ib',data[:5]);assert idx==k and data==payload
  received.append(sgn*len(data))
 rx.close();tx.close();a=np.array(observed,np.int64);a=(a-a[0])//1000
 # Quantization may remove <1 microsecond; targets use integer microseconds.
 assert np.all(np.diff(a)>=np.diff(t)+delay)
 assert np.array_equal(lengths,received)
 return a

def main():
 tau=100000;ds='TIISSRC23';model,alarm=read_model(ds,tau,17)
 rows={r['id']:r for r in load(ds)};raw=[json.loads(l) for l in Path(f'results/{ds}_{tau}_17_standard.jsonl').read_text().splitlines()]
 eligible=[a for a in raw if a['label'] and a['clean'] and 0<a['radius']<=tau and a['radius']==a['split_radius'] and int(rows[a['id']]['times'][-1])+a['radius']<2000000]
 selected=sorted(eligible,key=lambda a:a['id'])[:16];out=[]
 for a in selected:
  r=rows[a['id']];t,l=r['times'],r['lengths'];delay=np.array(a['delays'],np.int64);guard=np.where(delay>0,2000,0)
  nominal=apply_delay(t,delay);clean=replay(t,l,np.zeros(len(t)-1,np.int64));observed=replay(t,l,delay+guard)
  q={'id':a['id'],'packets':len(t),'tau':tau,'optimal_cost_us':a['radius'],'scheduled_cost_us':int((delay+guard).sum()),'observed_cost_us':int(observed[-1]-t[-1]),'scheduler_overhead_us':int(observed[-1]-t[-1]-(delay+guard).sum()),'clean_alarm':bool(monitor(clean,l,tau,alarm,*model)[0]),'nominal_alarm':bool(monitor(nominal,l,tau,alarm,*model)[0]),'observed_alarm':bool(monitor(observed,l,tau,alarm,*model)[0]),'times':t.tolist(),'nominal_times':nominal.tolist(),'observed_times':observed.tolist(),'lengths':l.tolist()}
  out.append(q);print(a['id'][:12],q['clean_alarm'],q['observed_alarm'],q['observed_cost_us'],flush=True)
 Path('results/replay.json').write_text(json.dumps({'eligible':len(eligible),'selection':'first 16 hashes among finite cut-only-optimal witnesses with cost <=100ms and total duration <2s','transport':'loopback UDP tokens carrying size/direction metadata','cut_guard_us':2000,'records':out},indent=2))
if __name__=='__main__':main()
