"""Exact idle-monitor certification with a thirteenth, maximum-gap feature.

The added feature is max internal interarrival gap, zero for a singleton. This
module intentionally does not call the 12-feature duration sweep: maximum gap
is a separate variable, not a rate or a function of total duration.
"""
from __future__ import annotations
import numpy as np
from numba import njit
from .core import INF, FEATURES, segment_features, votes, shortest_path, fixed_partition_cost, apply_delay

FEATURES_MAXGAP=FEATURES+('maximum_gap_us',)

@njit(cache=True,nogil=True)
def segment_features_maxgap(times,lengths,i,j):
    x=np.empty(13,np.int64)
    x[:12]=segment_features(lengths,i,j,times[j]-times[i])
    maximum=0
    for k in range(i,j):maximum=max(maximum,times[k+1]-times[k])
    x[12]=maximum
    return x

@njit(cache=True,nogil=True)
def monitor_maxgap(times,lengths,tau,alarm,feat,threshold,left,right,leaf):
    start=0;highest=0
    for j in range(len(times)):
        if j==len(times)-1 or times[j+1]-times[j]>=tau:
            highest=max(highest,votes(segment_features_maxgap(times,lengths,start,j),feat,threshold,left,right,leaf))
            start=j+1
    return highest>=alarm,highest

@njit(cache=True,nogil=True)
def earliest_benign_cell(x,lo,hi,alarm,feat,threshold,left,right,leaf):
    """Duration sweep with x[12] fixed to a representative of one max-gap cell."""
    if hi<lo:return INF
    x[8]=lo;x[9]=lo//max(1,x[0]-1);x[10]=x[0]*1000000//(lo+1);x[11]=x[1]*1000000//(lo+1)
    if votes(x,feat,threshold,left,right,leaf)<alarm:return lo
    nt,nn=feat.shape
    events=np.empty(2*nt*nn+1,np.int64);changes=np.empty(2*nt*nn+1,np.int64)
    nodes=np.empty(nn,np.int64);lows=np.empty(nn,np.int64);highs=np.empty(nn,np.int64);count=0
    for t in range(nt):
        nodes[0]=0;lows[0]=lo;highs[0]=hi;top=1
        while top:
            top-=1;k=nodes[top];a=lows[top];b=highs[top];f=feat[t,k]
            if f<0:
                if leaf[t,k]:
                    events[count]=a;changes[count]=leaf[t,k];count+=1
                    events[count]=b+1;changes[count]=-leaf[t,k];count+=1
            elif f<8 or f==12:
                ch=left[t,k] if x[f]<=threshold[t,k] else right[t,k]
                nodes[top]=ch;lows[top]=a;highs[top]=b;top+=1
            else:
                th=threshold[t,k];lowchild=left[t,k];highchild=right[t,k]
                if f==9:th=(th+1)*max(1,x[0]-1)-1
                elif f==10 or f==11:
                    numerator=x[0]*1000000 if f==10 else x[1]*1000000
                    th=(numerator//(th+1)-1) if th>=0 else hi
                    lowchild=right[t,k];highchild=left[t,k]
                if a<=th:
                    nodes[top]=lowchild;lows[top]=a;highs[top]=min(b,th);top+=1
                if b>th:
                    nodes[top]=highchild;lows[top]=max(a,th+1);highs[top]=b;top+=1
    if count==0:return lo
    order=np.argsort(events[:count]);score=0;p=0
    while p<count:
        at=events[order[p]]
        while p<count and events[order[p]]==at:
            score+=changes[order[p]];p+=1
        if at>hi:break
        if score<alarm:return at
    return INF

@njit(cache=True,nogil=True)
def edge_matrix_maxgap(times,lengths,tau,alarm,cell_starts,feat,threshold,left,right,leaf):
    n=len(times);costs=np.full((n,n),INF,np.int64);split=np.full((n,n),INF,np.int64)
    selected_lo=np.full((n,n),-1,np.int64);selected_hi=np.full((n,n),-1,np.int64)
    swept_cells=0
    for i in range(n):
        s=0;sq=0;pos=0;ps=0;mn=2**30;mx=0;mg=0
        for j in range(i,n):
            if j>i:
                gap=times[j]-times[j-1]
                if gap>=tau:break
                mg=max(mg,gap)
            size=abs(lengths[j]);s+=size;sq+=size*size;mn=min(mn,size);mx=max(mx,size)
            if lengths[j]>0:pos+=1;ps+=size
            m=j-i+1;q=m-1;d=times[j]-times[i]
            x=np.array([m,s,mn,mx,s//m,pos,ps,sq//m,d,d//max(1,q),m*1000000//(d+1),s*1000000//(d+1),mg],np.int64)
            if votes(x,feat,threshold,left,right,leaf)<alarm:
                costs[i,j]=0;split[i,j]=0;selected_lo[i,j]=mg;selected_hi[i,j]=mg
                continue
            if q==0:continue
            best=INF;blo=-1;bhi=-1
            for z in range(len(cell_starts)-1):
                upper=cell_starts[z+1]-1
                if upper<mg:continue
                lower=max(mg,cell_starts[z]);dlo=d+lower-mg
                if dlo>=best:break
                dhi=q*upper
                if dhi<dlo:continue
                x[12]=lower
                candidate=earliest_benign_cell(x,dlo,min(dhi,best-1),alarm,feat,threshold,left,right,leaf)
                swept_cells+=1
                if candidate<best:best=candidate;blo=lower;bhi=upper
            if best<INF:
                costs[i,j]=best-d;selected_lo[i,j]=blo;selected_hi[i,j]=bhi
    return costs,split,selected_lo,selected_hi,swept_cells

@njit(cache=True,nogil=True)
def witness_maxgap(times,tau,costs,prev,selected_lo,selected_hi):
    delay=np.zeros(max(0,len(times)-1),np.int64);end=len(times)
    while end>0:
        start=prev[end]
        if start<0:return np.empty(0,np.int64)
        if start>0:delay[start-1]=max(0,tau-(times[start]-times[start-1]))
        remaining=costs[start,end-1]
        if end-start>1:
            index=start;largest=times[start+1]-times[start]
            for k in range(start+1,end-1):
                gap=times[k+1]-times[k]
                if gap>largest:index=k;largest=gap
            raise_max=max(0,selected_lo[start,end-1]-largest)
            delay[index]=raise_max;remaining-=raise_max
            upper=selected_hi[start,end-1]
            for k in range(start,end-1):
                add=min(remaining,upper-(times[k+1]-times[k])-delay[k])
                delay[k]+=add;remaining-=add
        if remaining!=0:return np.empty(0,np.int64)
        end=start
    return delay

def maximum_gap_cells(tau,model):
    if tau<1:raise ValueError('Integer timeout must be positive.')
    feature,threshold=model[:2]
    if np.any(feature>12):raise ValueError('Unsupported feature index for 13-feature model.')
    cuts=threshold[(feature==12)&(threshold>=0)&(threshold<tau-1)]+1
    return np.unique(np.r_[0,cuts,tau]).astype(np.int64)

def certify_maxgap(times,lengths,tau,alarm,model,include_witness=False):
    cells=maximum_gap_cells(tau,model)
    costs,split,lo,hi,count=edge_matrix_maxgap(times,lengths,tau,alarm,cells,*model)
    radius,prev=shortest_path(times,tau,costs)
    result={'radius':int(radius),'fixed_radius':int(fixed_partition_cost(times,tau,costs)),
            'split_radius':int(shortest_path(times,tau,split)[0]),'maximum_gap_cells':len(cells)-1,'swept_segment_cells':int(count)}
    if include_witness and radius<INF:
        ds=witness_maxgap(times,tau,costs,prev,lo,hi)
        assert len(ds)==max(0,len(times)-1) and np.all(ds>=0)
        assert int(ds.sum())==radius
        assert not monitor_maxgap(apply_delay(times,ds),lengths,tau,alarm,*model)[0]
        result['delays']=ds.tolist()
    return result
