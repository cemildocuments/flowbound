"""Direction masks and scheduling-slack witnesses for the exact monitor."""
import numpy as np
from numba import njit
from .core import INF, segment_features, votes, monitor, apply_delay

@njit(cache=True,nogil=True)
def earliest_slack(x, lo, hi, span, alarm, feat, threshold, left, right, leaf):
    """Sweep integer interval events after eliminating static-feature branches."""
    if hi<lo:return INF
    x[8]=lo;x[9]=lo//max(1,x[0]-1);x[10]=x[0]*1000000//(lo+1);x[11]=x[1]*1000000//(lo+1)
    if span==0 and votes(x,feat,threshold,left,right,leaf)<alarm:return lo
    nt,nn=feat.shape
    events=np.empty(2*nt*nn+1,np.int64)
    changes=np.empty(2*nt*nn+1,np.int64)
    nodes=np.empty(nn,np.int64); lows=np.empty(nn,np.int64); highs=np.empty(nn,np.int64)
    count=1
    events[0]=lo;changes[0]=0
    for t in range(nt):
        nodes[0]=0;lows[0]=lo;highs[0]=hi;top=1
        while top:
            top-=1;k=nodes[top];a=lows[top];b=highs[top];f=feat[t,k]
            if f<0:
                if leaf[t,k]:
                    events[count]=a;changes[count]=leaf[t,k];count+=1
                    events[count]=b+1;changes[count]=-leaf[t,k];count+=1
            elif f<8:
                if x[f]<=threshold[t,k]:ch=left[t,k]
                else:ch=right[t,k]
                nodes[top]=ch;lows[top]=a;highs[top]=b;top+=1
            else:
                th=threshold[t,k];lowchild=left[t,k];highchild=right[t,k]
                if f==9:th=(th+1)*max(1,x[0]-1)-1
                elif f>=10:
                    c=x[0]*1000000 if f==10 else x[1]*1000000
                    th=(c//(th+1)-1) if th>=0 else hi
                    lowchild=right[t,k];highchild=left[t,k]
                if a<=th:
                    nodes[top]=lowchild;lows[top]=a;highs[top]=min(b,th);top+=1
                if b>th:
                    nodes[top]=highchild;lows[top]=max(a,th+1);highs[top]=b;top+=1
    if count==0:return lo if hi-lo>=span else INF
    order=np.argsort(events[:count]);v=0;q=0;run=-1
    while q<count:
        at=events[order[q]]
        while q<count and events[order[q]]==at:
            v+=changes[order[q]];q+=1
        if at>hi:break
        nxt=events[order[q]] if q<count else hi+1
        if v<alarm:
            if run<0:run=at
            if min(nxt-1,hi)-run>=span:return run
        else:run=-1
    return INF


@njit(cache=True,nogil=True)
def constrained_edges(times,lengths,tau,alarm,allowed,jitter,feat,threshold,left,right,leaf):
    n=len(times);cost=np.full((n,n),INF,np.int64)
    for i in range(n):
        capacity=0
        total=0;squares=0;positive=0;positive_total=0;minimum=2**30;maximum=0
        for j in range(i,n):
            if j>i:
                gap=times[j]-times[j-1]
                if gap+jitter>=tau:break
                if allowed[j-1]:capacity+=tau-1-jitter-gap
            size=abs(lengths[j]);total+=size;squares+=size*size
            minimum=min(minimum,size);maximum=max(maximum,size)
            if lengths[j]>0:positive+=1;positive_total+=size
            m=j-i+1;d=times[j]-times[i]
            x=np.array([m,total,minimum,maximum,total//m,positive,positive_total,squares//m,d,d//max(1,m-1),m*1000000//(d+1),total*1000000//(d+1)],dtype=np.int64)
            best=earliest_slack(x,d,d+capacity+(j-i)*jitter,(j-i)*jitter,alarm,feat,threshold,left,right,leaf)
            if best<=d+capacity:cost[i,j]=best-d
    return cost

@njit(cache=True,nogil=True)
def constrained_path(times,tau,cost,allowed):
    n=len(times);dist=np.full(n+1,INF,np.int64);prev=np.full(n+1,-1,np.int64);dist[0]=0
    for i in range(n):
        if dist[i]>=INF:continue
        cut=0 if i==0 else max(0,tau-(times[i]-times[i-1]))
        if i>0 and cut>0 and not allowed[i-1]:continue
        for j in range(i,n):
            if cost[i,j]>=INF:continue
            val=dist[i]+cut+cost[i,j]
            if val<dist[j+1]:dist[j+1]=val;prev[j+1]=i
    return dist[n],prev

@njit(cache=True,nogil=True)
def constrained_witness(times,tau,cost,prev,allowed,jitter):
    n=len(times);delay=np.zeros(n-1,np.int64);end=n
    while end:
        i=prev[end]
        if i<0:return np.empty(0,np.int64)
        if i>0:delay[i-1]=max(0,tau-(times[i]-times[i-1]))
        remain=cost[i,end-1]
        for k in range(i,end-1):
            if allowed[k]:
                add=min(remain,tau-1-jitter-times[k+1]+times[k]);delay[k]+=add;remain-=add
        if remain:return np.empty(0,np.int64)
        end=i
    return delay

def certify_constrained(times,lengths,tau,alarm,model,allowed=None,jitter=0,return_witness=False):
    if allowed is None:allowed=np.ones(len(times)-1,np.bool_)
    allowed=np.asarray(allowed,np.bool_)
    costs=constrained_edges(times,lengths,tau,alarm,allowed,jitter,*model)
    radius,prev=constrained_path(times,tau,costs,allowed)
    out={'radius':int(radius)}
    if return_witness and radius<INF:
        ds=constrained_witness(times,tau,costs,prev,allowed,jitter)
        assert len(ds)==len(times)-1 and ds.sum()==radius and not np.any(ds[~allowed])
        assert not monitor(apply_delay(times,ds),lengths,tau,alarm,*model)[0]
        out['delays']=ds.tolist()
    return out
