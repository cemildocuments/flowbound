"""Independent joint segment/duration MILP, solved by SciPy/HiGHS.

No FLOWBOUND edge costs, interval sweeps, or shortest paths are used. The
formulation keeps conditional leaf selectors and integer segment delays in one
mixed-integer problem. Timing is in integer microseconds throughout.
"""
from __future__ import annotations
import time, warnings
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_array


def static_features(lengths):
    a=[abs(int(v)) for v in lengths];n=len(a)
    return [n,sum(a),min(a),max(a),sum(a)//n,
            sum(int(v)>0 for v in lengths),sum(int(v) for v in lengths if v>0),
            sum(v*v for v in a)//n]


def leaf_domains(static, lower, upper, tree, model):
    """Enumerate feasible leaf path domains directly from branch inequalities.

    This is a separate Python implementation of the forest semantics. It does
    not combine the trees into benign intervals and does not minimize duration.
    """
    fs,th,left,right,value=model;stack=[(0,int(lower),int(upper))];out=[]
    while stack:
        node,lo,hi=stack.pop();f=int(fs[tree,node]);q=int(th[tree,node])
        if f<0:
            out.append((lo,hi,int(value[tree,node])));continue
        if f<8:
            stack.append((int(left[tree,node] if static[f]<=q else right[tree,node]),lo,hi));continue
        # Child domains derived without the event representation.
        if f==8:
            lmax=q;rmin=q+1
            domains=[(left[tree,node],lo,min(hi,lmax)),(right[tree,node],max(lo,rmin),hi)]
        elif f==9:
            den=max(1,static[0]-1)
            domains=[(left[tree,node],lo,min(hi,(q+1)*den-1)),
                     (right[tree,node],max(lo,(q+1)*den),hi)]
        elif f in (10,11):
            numer=(static[0] if f==10 else static[1])*1000000
            if q<0:
                domains=[(right[tree,node],lo,hi)]
            else:
                # floor(A/(D+1)) <= q iff D >= floor(A/(q+1)).
                border=numer//(q+1)
                domains=[(left[tree,node],max(lo,border),hi),
                         (right[tree,node],lo,min(hi,border-1))]
        else:raise ValueError('unsupported feature')
        for child,a,b in domains:
            if a<=b:stack.append((int(child),int(a),int(b)))
    return out


def scalar_benign(times,lengths,tau,alarm,model):
    fs,th,left,right,value=model;n=len(times)
    segments=[0]+[k for k in range(1,n) if times[k]-times[k-1]>=tau]+[n]
    for a,b in zip(segments[:-1],segments[1:]):
        st=static_features(lengths[a:b]);d=int(times[b-1]-times[a]);x=st+[d,d//max(1,b-a-1),(b-a)*1000000//(d+1),st[1]*1000000//(d+1)];v=0
        for t in range(len(fs)):
            k=0
            while fs[t,k]>=0:k=int(left[t,k] if x[int(fs[t,k])]<=th[t,k] else right[t,k])
            v+=int(value[t,k])
        if v>=alarm:return False
    return True


def solve_joint(times,lengths,tau,alarm,model,time_limit=30.0,node_limit=None):
    """Return a solver outcome, incumbent (if any), bound, and diagnostics.

    The time limit applies to the optimizer, not Python model construction.
    Solver infeasibility is distinguished from time-limit termination. An
    incumbent is accepted only after independent integer reconstruction.
    """
    start=time.perf_counter();n=len(times);tt=[int(v) for v in times];tau=int(tau);alarm=int(alarm)
    if scalar_benign(tt,lengths,tau,alarm,model):
        elapsed=time.perf_counter()-start
        return {'n':n,'edges':0,'variables':0,'constraints':0,'nonzeros':0,'build_seconds':0.0,
                'status':0,'message':'Nominal zero-cost witness','optimal':True,'infeasible':False,
                'radius':0,'solver_seconds':0.0,'total_seconds':elapsed,'incumbent_valid':True,
                'dual_bound':0.0,'mip_gap':0.0,'nodes':0,'delays':[0]*(n-1),'nominal_shortcut':True}
    objective=[];upper=[];integrality=[];row_i=[];col_i=[];data=[];clower=[];cupper=[];edges=[]
    def var(cost,ub,integer=1):
        idx=len(objective);objective.append(float(cost));upper.append(float(ub));integrality.append(integer);return idx
    def con(coeffs,lo=-np.inf,hi=np.inf):
        row=len(clower);clower.append(float(lo));cupper.append(float(hi))
        for j,v in coeffs:
            if v:row_i.append(row);col_i.append(j);data.append(float(v))
    inflow=[[] for _ in range(n+1)];outflow=[[] for _ in range(n+1)]
    for i in range(n):
        cut=0 if i==0 else max(0,tau-tt[i]+tt[i-1])
        for j in range(i,n):
            if j>i and tt[j]-tt[j-1]>=tau:break
            dmin=tt[j]-tt[i];dmax=(j-i)*(tau-1);cap=dmax-dmin
            static=static_features(lengths[i:j+1]);domains=[leaf_domains(static,dmin,dmax,t,model) for t in range(len(model[0]))]
            if any(not x for x in domains):continue
            # Safe static pruning only; no minimum benign duration is computed.
            minscore=sum(min(v for _,_,v in ls) for ls in domains)
            if minscore>=alarm:continue
            maxscore=sum(max(v for _,_,v in ls) for ls in domains)
            y=var(cut,1);e=var(1,cap)
            con([(e,1),(y,-cap)],hi=0)
            inflow[j+1].append(y);outflow[i].append(y)
            edge={'i':i,'j':j,'select':y,'extra':e,'dmin':dmin,'dmax':dmax,'cut':cut}
            edges.append(edge)
            if maxscore<alarm:continue
            score=[(y,-(alarm-1))]
            for ls in domains:
                if len(ls)==1:
                    lo,hi,v=ls[0];score.append((y,v))
                    con([(e,1),(y,dmin-lo)],lo=0)
                    con([(e,1),(y,dmin-hi)],hi=0)
                    continue
                selection=[(y,-1)]
                for lo,hi,v in ls:
                    z=var(0,1);selection.append((z,1));score.append((z,v))
                    # e >= (lo-dmin)z, and e <= cap*y-(dmax-hi)z.
                    if lo>dmin:con([(e,1),(z,-(lo-dmin))],lo=0)
                    if hi<dmax:con([(e,1),(y,-cap),(z,dmax-hi)],hi=0)
                con(selection,lo=0,hi=0)
            con(score,hi=0)
    for k in range(n+1):
        rhs=1 if k==0 else (-1 if k==n else 0)
        con([(v,1) for v in outflow[k]]+[(v,-1) for v in inflow[k]],lo=rhs,hi=rhs)
    built=time.perf_counter();info={'n':n,'edges':len(edges),'variables':len(objective),'constraints':len(clower),'nonzeros':len(data),'build_seconds':built-start}
    if not objective:
        return {**info,'status':2,'message':'No candidate benign segment','optimal':True,'infeasible':True,'radius':None,'solver_seconds':0.0,'total_seconds':time.perf_counter()-start,'incumbent_valid':None}
    A=coo_array((np.asarray(data), (np.asarray(row_i,dtype=np.int32),np.asarray(col_i,dtype=np.int32))),shape=(len(clower),len(objective))).tocsc()
    options={'time_limit':float(time_limit),'mip_rel_gap':0.0,'presolve':True,
             'mip_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1,'random_seed':17}
    if node_limit is not None:options['node_limit']=int(node_limit)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        res=milp(np.array(objective),integrality=np.array(integrality),bounds=Bounds(np.zeros(len(objective)),np.array(upper)),constraints=LinearConstraint(A,np.array(clower),np.array(cupper)),options=options)
    out={**info,'status':int(res.status),'message':res.message,'optimal':bool(res.status in (0,2)),'infeasible':bool(res.status==2),
         'radius':None,'solver_seconds':time.perf_counter()-built,'total_seconds':time.perf_counter()-start,'incumbent_valid':None,
         'dual_bound':float(res.mip_dual_bound) if getattr(res,'mip_dual_bound',None) is not None and np.isfinite(res.mip_dual_bound) else None,
         'mip_gap':float(res.mip_gap) if getattr(res,'mip_gap',None) is not None and np.isfinite(res.mip_gap) else None,
         'nodes':int(res.mip_node_count) if getattr(res,'mip_node_count',None) is not None else None}
    if res.x is not None:
        ds=np.zeros(n-1,np.int64);selected=[ed for ed in edges if res.x[ed['select']]>.5];valid=True;pos=0;cost=0
        for ed in sorted(selected,key=lambda a:a['i']):
            i,j=ed['i'],ed['j'];valid &= i==pos;pos=j+1
            extra=int(round(res.x[ed['extra']]));valid &= abs(res.x[ed['extra']]-extra)<1e-5 and 0<=extra<=ed['dmax']-ed['dmin'];cost+=ed['cut']+extra
            if i:ds[i-1]=ed['cut']
            rem=extra
            for k in range(i,j):
                add=min(rem,tau-1-tt[k+1]+tt[k]);ds[k]+=add;rem-=add
            valid &= rem==0
        valid &= pos==n and cost==int(ds.sum())
        altered=np.array(tt,np.int64)+np.r_[0,np.cumsum(ds)]
        # Replay using an independent scalar predictor, not the core monitor.
        fs,th,left,right,value=model;segments=[0]+[k for k in range(1,n) if altered[k]-altered[k-1]>=tau]+[n]
        for a,b in zip(segments[:-1],segments[1:]):
            st=static_features(lengths[a:b]);d=int(altered[b-1]-altered[a]);x=st+[d,d//max(1,b-a-1),(b-a)*1000000//(d+1),st[1]*1000000//(d+1)];v=0
            for t in range(len(fs)):
                k=0
                while fs[t,k]>=0:k=int(left[t,k] if x[int(fs[t,k])]<=th[t,k] else right[t,k])
                v+=int(value[t,k])
            valid &= v<alarm
        valid &= scalar_benign(altered,lengths,tau,alarm,model)
        out['incumbent_valid']=bool(valid);out['raw_objective']=float(res.fun)
        if valid:
            out['radius']=cost;out['delays']=ds.tolist()
            # A proven integer optimum additionally requires a consistent bound.
            if res.status==0 and out['dual_bound'] is not None:
                out['optimal'] = bool(out['optimal'] and np.ceil(out['dual_bound']-1e-6)==cost)
        else:out['optimal']=False
    return out
