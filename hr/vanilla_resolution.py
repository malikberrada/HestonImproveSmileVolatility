"""Sharp paired-loss comparisons for unknown fair quotes in the actual books."""

import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .vanilla_design import unit_weights


def width_resolution(rows,prices,favorite):
    bid,ask,mid,scale=[np.array([r[k] for r in rows]) for k in ("bid","ask","mid","scale")]
    a,b=prices[favorite],prices[1-favorite]
    w=unit_weights([r["series"] for r in rows])
    advantage=float(w@((b-a)*(b+a-2*mid)/scale**2))
    radius=float(w@(abs(b-a)*(ask-bid)/scale**2))
    widths=ask-bid
    positive=widths>0
    order=np.sort(abs(a[positive]-b[positive])/widths[positive])[::-1]
    return {"n_positive_widths":int(sum(positive)),"mean_score_mid":advantage,"score_radius":radius,
            "spread_multiplier_for_strict_favorite_at_fixed_mids":advantage/radius if radius>0 and advantage>0 else None,
            "full_width_multiplier_to_exceed_one_spread":float(order[0]) if len(order) else None,
            "full_width_multiplier_to_exceed_25_spreads":float(order[24]) if len(order)>=25 else None}


def shape_matrix(rows):
    # Variables are call prices in units of discounted forward, including at put strikes.
    n=len(rows)
    lhs,rhs=[],[]
    for series in sorted({r["series"] for r in rows}):
        ids=sorted((i for i,r in enumerate(rows) if r["series"]==series),key=lambda i:rows[i]["K"])
        x=np.array([rows[i]["K"]/rows[i]["F"] for i in ids])
        for j,(i0,i1) in enumerate(zip(ids,ids[1:])):
            dx=x[j+1]-x[j]
            if dx<=0:
                raise ValueError("strikes en double dans le panel réservé")
            row=np.zeros(n)
            row[i0],row[i1]=-1.,1.
            lhs.extend((row,-row))
            rhs.extend((0.,dx))
        for j,(i0,i1,i2) in enumerate(zip(ids,ids[1:],ids[2:])):
            alpha=(x[j+1]-x[j])/(x[j+2]-x[j])
            row=np.zeros(n)
            row[i0],row[i1],row[i2]=-(1-alpha),1.,-alpha
            lhs.append(row)
            rhs.append(0.)
        # At zero strike the normalized call is 1; convexity with the first two strikes matters.
        if len(ids)>1:
            ratio=x[0]/x[1]
            row=np.zeros(n)
            row[ids[0]],row[ids[1]]=1.,-ratio
            lhs.append(row)
            rhs.append(1-ratio)
    return np.array(lhs,dtype=float).reshape((-1,n)),np.array(rhs)


def shaped_advantage(rows,prices,favorite):
    """Within-expiry convex, decreasing, nonnegative calls with vertical spreads in [-1,0]."""
    F,D,K,bid,ask,scale=[np.array([r[k] for r in rows]) for k in ("F","D","K","bid","ask","scale")]
    df=D*F
    parity=np.where([r["cp"]=="P" for r in rows],1-K/F,0.)
    low,high=bid/df+parity,ask/df+parity
    model_bounds=list(zip(np.maximum(1-K/F,0),np.ones(len(rows))))
    mat,cap=shape_matrix(rows)
    I=np.eye(len(rows))
    scales=scale/df
    full=np.vstack((np.column_stack((mat,np.zeros(len(cap)))),np.column_stack((I,-scales)),
                    np.column_stack((-I,-scales))))
    b_ub=np.r_[cap,high,-low]
    opts={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
    fit=linprog(np.r_[np.zeros(len(rows)),1.],A_ub=full,b_ub=b_ub,bounds=model_bounds+[(0,None)],
                method="highs",options=opts)
    if not fit.success:
        raise ValueError(fit.message)
    result={"min_extra_price_scales":float(fit.fun),"original_books_shape_feasible":bool(fit.fun<=1e-8)}
    if not result["original_books_shape_feasible"]:
        return result
    a,b=prices[favorite],prices[1-favorite]
    weights=unit_weights([r["series"] for r in rows])
    coef=-2*weights*(b-a)*df/scale**2
    const=float(np.sum(weights*(b-a)*(a+b+2*df*parity)/scale**2))
    bounds=[(max(l,x),min(h,y)) for (l,h),(x,y) in zip(model_bounds,zip(low,high))]
    extremes=[]
    for sign in (1.,-1.):
        sol=linprog(sign*coef,A_ub=mat,b_ub=cap,bounds=bounds,method="highs",options=opts)
        if not sol.success:
            raise ValueError(sol.message)
        fair=(sol.x-parity)*df
        extremes.append({"score":float(const+sign*sol.fun),"fair_quotes_points":fair.tolist()})
    result.update(advantage_bounds=[v["score"] for v in extremes],vertices=extremes)
    return result


def impulse_bucket(rows,speeds):
    target=365*math.log(speeds[1]/speeds[0])/(speeds[1]-speeds[0])
    tenors=sorted({(r["T"]*365,r["series"]) for r in rows})
    days,series=min(tenors,key=lambda t:(abs(target-t[0]),t[0],t[1]))
    ids=[i for i,r in enumerate(rows) if r["series"]==series]
    return target,days,series,ids
