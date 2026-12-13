"""Exact certification under ordered per-packet buffering.

The first timestamp is anchored at zero. Every packet may be postponed beyond
its original release time; successive gaps may therefore decrease. The cost is
the increase in final arrival time, NOT the sum of individual waiting times.
This is an offline observation-path model without transport feedback.
"""
from __future__ import annotations
import numpy as np
from numba import njit
from .core import INF, earliest_benign, monitor


@njit(cache=True, nogil=True)
def _segment_domains(times, lengths, tau, alarm, feat, threshold, left, right, leaf):
    n=len(times);cap=tau-1
    durations=np.full((n,n),INF,np.int64)
    starts=np.zeros((n,n),np.int64)
    for i in range(n):
        byte_sum=0;squares=0;positive=0;positive_bytes=0;minimum=2**30;maximum=0
        release_floor=times[i]
        for j in range(i,n):
            length=abs(lengths[j]);byte_sum+=length;squares+=length*length
            minimum=min(minimum,length);maximum=max(maximum,length)
            if lengths[j]>0:positive+=1;positive_bytes+=length
            release_floor=max(release_floor,times[j]-(j-i)*cap)
            starts[i,j]=release_floor
            m=j-i+1
            x=np.array([m,byte_sum,minimum,maximum,byte_sum//m,positive,
                        positive_bytes,squares//m,0,0,m*1000000,
                        byte_sum*1000000],np.int64)
            if i==0:
                # The first packet cannot be delayed. A too-late intermediate
                # release prevents this anchored prefix from forming one record.
                if release_floor>0:continue
                lo=times[j]
            else:lo=0
            durations[i,j]=earliest_benign(x,lo,(j-i)*cap,alarm,feat,threshold,left,right,leaf)
    return durations,starts


@njit(cache=True,nogil=True)
def _earliest_end_path(times,tau,durations,starts,fixed):
    n=len(times);ends=np.full(n+1,INF,np.int64)
    predecessor=np.full(n+1,-1,np.int64);ends[0]=0
    for i in range(n):
        if ends[i]>=INF:continue
        if fixed and i>0 and times[i]-times[i-1]<tau:continue
        for j in range(i,n):
            if fixed and j>i and times[j]-times[j-1]>=tau:break
            if fixed and j<n-1 and times[j+1]-times[j]<tau:continue
            duration=durations[i,j]
            if duration>=INF:continue
            if i==0:end=duration
            else:end=max(ends[i]+tau+duration,starts[i,j]+duration,times[j])
            if end<ends[j+1]:ends[j+1]=end;predecessor[j+1]=i
    return ends,predecessor


def _reconstruct(times,tau,durations,starts,ends,predecessor):
    altered=np.empty(len(times),dtype=np.int64);segments=[];j=len(times)
    while j:
        i=int(predecessor[j]);assert i>=0
        duration=int(durations[i,j-1]);end=int(ends[j]);start=end-duration
        if i==0:assert start==0
        else:assert start>=max(int(ends[i])+tau,int(starts[i,j-1]))
        # The suffix release envelope anticipates every later release. This is
        # the componentwise-earliest witness for these endpoints, not a global
        # minimizer of maximum holding time across tied minimum-cost paths.
        # Using only the local release instead of this envelope can violate a
        # subsequent gap cap. Front-loading to the cap is feasible but adds
        # unnecessary holding and is therefore avoided in reported witnesses.
        envelope=int(times[j-1]);cap=tau-1
        for k in range(j-1,i-1,-1):
            if k<j-1:envelope=max(int(times[k]),envelope-cap)
            altered[k]=max(start,envelope,end-(j-1-k)*cap)
        segments.append((i,j-1));j=i
    segments.reverse()
    return altered,segments


def certify_buffered(times,lengths,tau,alarm,model,include_witness=False):
    """Return exact full/fixed buffered costs; zero cost may alter the input.

    ``buffered_radius`` compares all ordered schedules y with y[0]=0 and
    y>=times. ``buffered_fixed_radius`` additionally fixes the ORIGINAL record
    partition. Both use cost y[-1]-times[-1]. INF denotes infeasible evasion.
    """
    times=np.asarray(times,dtype=np.int64);lengths=np.asarray(lengths,dtype=np.int64)
    if len(times)==0 or len(times)!=len(lengths):raise ValueError('Nonempty matched timestamp/length arrays required')
    if times[0]!=0 or np.any(np.diff(times)<0):raise ValueError('Original timestamps must start at zero and be ordered')
    if tau<1:raise ValueError('Timeout must be a positive integer')
    if np.any(model[0]>=12):raise ValueError('Buffering implementation supports the 12 duration-reducible features only')
    durations,starts=_segment_domains(times,lengths,tau,alarm,*model)
    full,predecessor=_earliest_end_path(times,tau,durations,starts,False)
    fixed,fixed_predecessor=_earliest_end_path(times,tau,durations,starts,True)
    result={}
    for key,ends,prev in [('buffered_radius',full,predecessor),('buffered_fixed_radius',fixed,fixed_predecessor)]:
        result[key]=int(INF if ends[-1]>=INF else ends[-1]-times[-1])
        if include_witness and ends[-1]<INF:
            altered,segments=_reconstruct(times,tau,durations,starts,ends,prev)
            assert altered[0]==0 and np.all(altered>=times) and np.all(np.diff(altered)>=0)
            assert int(altered[-1]-times[-1])==result[key]
            assert not monitor(altered,lengths,tau,alarm,*model)[0]
            actual=[0]+(np.flatnonzero(np.diff(altered)>=tau)+1).tolist()+[len(times)]
            assert segments==[(a,b-1) for a,b in zip(actual[:-1],actual[1:])]
            if key=='buffered_fixed_radius':assert np.array_equal(np.diff(altered)>=tau,np.diff(times)>=tau)
            prefix='buffered' if key=='buffered_radius' else 'buffered_fixed'
            result[prefix+'_times']=altered.tolist()
            result[prefix+'_segments']=[list(s) for s in segments]
    assert result['buffered_radius']<=result['buffered_fixed_radius']
    return result
