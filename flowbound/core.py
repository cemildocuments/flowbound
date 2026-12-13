"""Exact delay-radius certification for an integer-time idle-flow monitor."""
from __future__ import annotations
import numpy as np
from numba import njit

INF = np.int64(2**60)
FEATURES = ('packets','bytes','minimum_length','maximum_length','mean_length_floor',
            'forward_packets','forward_bytes','second_length_moment_floor','duration_us',
            'mean_gap_us_floor','packet_rate_floor','byte_rate_floor')

@njit(cache=True, nogil=True)
def segment_features(lengths, i, j, duration):
    n=j-i+1; s=0; sq=0; pos=0; ps=0; mn=2**30; mx=0
    for k in range(i,j+1):
        a=abs(lengths[k]);s+=a;sq+=a*a;mn=min(mn,a);mx=max(mx,a)
        if lengths[k]>0:pos+=1;ps+=a
    return np.array([n,s,mn,mx,s//n,pos,ps,sq//n,duration,duration//max(1,n-1),n*1000000//(duration+1),s*1000000//(duration+1)],dtype=np.int64)

@njit(cache=True,nogil=True)
def votes(x, feat, threshold, left, right, leaf):
    out=0
    for t in range(feat.shape[0]):
        k=0
        while feat[t,k]>=0:
            if x[feat[t,k]]<=threshold[t,k]:k=left[t,k]
            else:k=right[t,k]
        out+=leaf[t,k]
    return out

@njit(cache=True,nogil=True)
def earliest_benign(x, lo, hi, alarm, feat, threshold, left, right, leaf):
    """Sweep integer interval events after eliminating static-feature branches."""
    if hi<lo:return INF
    x[8]=lo;x[9]=lo//max(1,x[0]-1);x[10]=x[0]*1000000//(lo+1);x[11]=x[1]*1000000//(lo+1)
    if votes(x,feat,threshold,left,right,leaf)<alarm:return lo
    nt,nn=feat.shape
    events=np.empty(2*nt*nn+1,np.int64)
    changes=np.empty(2*nt*nn+1,np.int64)
    nodes=np.empty(nn,np.int64); lows=np.empty(nn,np.int64); highs=np.empty(nn,np.int64)
    count=0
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
    if count==0:return lo
    order=np.argsort(events[:count]);v=0;q=0
    while q<count:
        at=events[order[q]]
        while q<count and events[order[q]]==at:
            v+=changes[order[q]];q+=1
        if at>hi:break
        if v<alarm:return at
    return INF

@njit(cache=True,nogil=True)
def edge_matrix(times,lengths,tau,alarm,feat,threshold,left,right,leaf):
    n=len(times);costs=np.full((n,n),INF,np.int64);split=np.full((n,n),INF,np.int64)
    for i in range(n):
        s=0;sq=0;pos=0;ps=0;mn=2**30;mx=0
        for j in range(i,n):
            if j>i and times[j]-times[j-1]>=tau:break
            a=abs(lengths[j]);s+=a;sq+=a*a;mn=min(mn,a);mx=max(mx,a)
            if lengths[j]>0:pos+=1;ps+=a
            m=j-i+1;d=times[j]-times[i]
            x=np.array([m,s,mn,mx,s//m,pos,ps,sq//m,d,d//max(1,m-1),m*1000000//(d+1),s*1000000//(d+1)],dtype=np.int64)
            if votes(x,feat,threshold,left,right,leaf)<alarm:split[i,j]=0
            best=earliest_benign(x,d,(m-1)*(tau-1),alarm,feat,threshold,left,right,leaf)
            if best<INF:costs[i,j]=best-d
    return costs,split

@njit(cache=True,nogil=True)
def shortest_path(times,tau,costs):
    n=len(times);dist=np.full(n+1,INF,np.int64);prev=np.full(n+1,-1,np.int64);dist[0]=0
    for i in range(n):
        if dist[i]>=INF:continue
        cut=0 if i==0 else max(0,tau-(times[i]-times[i-1]))
        for j in range(i,n):
            c=costs[i,j]
            if c>=INF:continue
            v=dist[i]+cut+c
            if v<dist[j+1]:dist[j+1]=v;prev[j+1]=i
    return dist[n],prev

@njit(cache=True,nogil=True)
def fixed_partition_cost(times,tau,costs):
    total=0;i=0;n=len(times)
    for j in range(n):
        if j==n-1 or times[j+1]-times[j]>=tau:
            if costs[i,j]>=INF:return INF
            total+=costs[i,j];i=j+1
    return total

@njit(cache=True,nogil=True)
def monitor(times,lengths,tau,alarm,feat,threshold,left,right,leaf):
    start=0;highest=0;n=len(times)
    for j in range(n):
        if j==n-1 or times[j+1]-times[j]>=tau:
            x=segment_features(lengths,start,j,times[j]-times[start])
            highest=max(highest,votes(x,feat,threshold,left,right,leaf));start=j+1
    return highest>=alarm,highest

@njit(cache=True,nogil=True)
def witness(times,tau,costs,prev):
    n=len(times);delay=np.zeros(max(0,n-1),np.int64);end=n
    while end>0:
        i=prev[end]
        if i<0:return np.empty(0,np.int64)
        if i>0:delay[i-1]=max(0,tau-(times[i]-times[i-1]))
        remaining=costs[i,end-1]
        for k in range(i,end-1):
            add=min(remaining,tau-1-(times[k+1]-times[k]));delay[k]+=add;remaining-=add
        if remaining:return np.empty(0,np.int64)
        end=i
    return delay

@njit(cache=True,nogil=True)
def apply_delay(times,delay):
    out=times.copy();cum=0
    for i in range(1,len(times)):
        cum+=delay[i-1];out[i]+=cum
    return out

def pack_forest(estimator):
    trees=estimator.estimators_ if hasattr(estimator,'estimators_') else [estimator]
    nn=max(t.tree_.node_count for t in trees);nt=len(trees)
    fs=np.full((nt,nn),-2,np.int64);th=np.zeros((nt,nn),np.int64)
    le=np.zeros((nt,nn),np.int64);ri=np.zeros((nt,nn),np.int64);va=np.zeros((nt,nn),np.int64)
    for j,tree in enumerate(trees):
        t=tree.tree_;k=t.node_count
        fs[j,:k]=t.feature;th[j,:k]=np.floor(t.threshold).astype(np.int64)
        le[j,:k]=t.children_left;ri[j,:k]=t.children_right
        probs=t.value[:,0,1]/t.value[:,0,:].sum(axis=1)
        va[j,:k]=np.rint(probs*65535).astype(np.int64)
    return fs,th,le,ri,va

def certify(times,lengths,tau,alarm,model,include_witness=False):
    costs,split=edge_matrix(times,lengths,tau,alarm,*model)
    radius,prev=shortest_path(times,tau,costs)
    result={'radius':int(radius),'fixed_radius':int(fixed_partition_cost(times,tau,costs)),
            'split_radius':int(shortest_path(times,tau,split)[0])}
    if include_witness and radius<INF:
        ds=witness(times,tau,costs,prev)
        assert len(ds)==max(0,len(times)-1)
        assert int(ds.sum())==radius
        altered=apply_delay(times,ds)
        assert not monitor(altered,lengths,tau,alarm,*model)[0]
        result['delays']=ds.tolist()
    return result

@njit(cache=True,nogil=True)
def monitor_batch(times,lengths,delays,tau,alarm,feat,threshold,left,right,leaf):
    out=np.zeros(len(delays),np.int64)
    for k in range(len(delays)):
        out[k]=monitor(apply_delay(times,delays[k]),lengths,tau,alarm,feat,threshold,left,right,leaf)[0]
    return out

@njit(cache=True,nogil=True)
def score_batch(X,feat,threshold,left,right,leaf):
    out=np.empty(len(X),np.int64)
    for k in range(len(X)):out[k]=votes(X[k],feat,threshold,left,right,leaf)
    return out
