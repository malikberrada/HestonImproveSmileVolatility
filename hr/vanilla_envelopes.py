"""Vanilla price envelopes and a simultaneous pair of near-optimal profile witnesses."""

import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .marginals import interpolation, surface_prices
from .native import Pricer
from .short_limit import clean_grid
from .vanilla_design import unit_weights
from .vanilla_fit import intrinsic

HIGHS = {"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}


def lp(objective, matrix, rhs):
    result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=(0,None), method="highs", options=HIGHS)
    if not result.success:
        raise ValueError("profil convexe des carnets : "+result.message)
    return result


def geometry(curve,rows):
    df=np.array([r["D"]*r["F"] for r in rows])
    return sparse.diags((1-curve["core_share"])*df/100) @ interpolation(
        curve["times"],curve["strikes"],rows)


def base_constraints(shape,curve,train,raw):
    n,m=len(train),len(shape.times)*len(shape.strikes)
    lo,hi=shape.lo,shape.hi
    upper,lower=np.isfinite(hi),np.isfinite(lo)
    stat=sparse.vstack([shape.A[upper],-shape.A[lower]],format="csr")
    cap=np.r_[hi[upper],-lo[lower]]
    scales=np.array([r["scale"] for r in train])
    design=sparse.diags(1/scales) @ geometry(curve,train)
    aux=sparse.eye(n)
    matrix=sparse.bmat([[stat,sparse.csr_matrix((stat.shape[0],n))],[design,-aux],[-design,-aux]],format="csr")
    weights=unit_weights([r["series"] for r in train])
    criterion=np.r_[np.zeros(m),weights]
    constant=curve["core_share"]*raw + (1-curve["core_share"])*intrinsic(train)
    bid,ask=[np.array([r[k] for r in train]) for k in ("bid","ask")]
    rhs=[np.r_[cap,(ask-constant[j])/scales,(constant[j]-bid)/scales] for j in range(2)]
    optimum=[lp(criterion,matrix,b).fun for b in rhs]
    return matrix,rhs,criterion,optimum


def design_grid(train):
    anchors={r["T"]:r for r in train}
    return [dict(F=r["F"],D=r["D"],T=t,k=float(k),K=r["F"]*math.exp(k),
                 cp="P" if k<0 else "C",exposure=r["exposure"])
            for t,r in sorted(anchors.items()) for k in np.linspace(-.25,.25,101)]


def simultaneous(curve,train,grid,core_grid,geometry_grid,matrix,rhs,reference):
    n=len(train)
    targets=np.ravel(curve["time_value"])
    m=len(targets)
    # Variables are (ordinates_a, slacks_a, ordinates_b, slacks_b, worst_grid_gap).
    block=sparse.block_diag((matrix,matrix),format="csr")
    block=sparse.hstack((block,sparse.csr_matrix((block.shape[0],1))),format="csr")
    zeros=sparse.csr_matrix((len(grid),n))
    signed=sparse.hstack((geometry_grid,zeros,-geometry_grid,zeros),format="csr")
    epigraph=-np.ones((len(grid),1))
    constraints=sparse.vstack((block,sparse.hstack((signed,epigraph)),sparse.hstack((-signed,epigraph))),format="csr")
    diff=curve["core_share"]*(core_grid[0]-core_grid[1])
    b=np.r_[rhs[0],rhs[1],-diff,diff]
    dim=2*(m+n)
    sol=lp(np.r_[np.zeros(dim),1.],constraints,b)
    # Among near-minimum differences, minimize L1 moves from the market-fitted grid.
    without=constraints[:,:-1]
    limit=sol.fun+1e-5
    b=b-np.asarray(constraints[:,-1].toarray()).ravel()*limit
    eye=sparse.eye(m)
    select=sparse.block_diag([sparse.hstack((eye,sparse.csr_matrix((m,n))))]*2,format="csr")
    bounds=sparse.vstack((sparse.hstack((without,sparse.csr_matrix((len(b),2*m)))),
                          sparse.hstack((select,-sparse.eye(2*m))),
                          sparse.hstack((-select,-sparse.eye(2*m)))),format="csr")
    origin=np.tile(np.ravel(reference["time_value"]),2)
    choice=lp(np.r_[np.zeros(dim),np.ones(2*m)],bounds,np.r_[b,origin,-origin])
    curves=[]
    for offset in (0,m+n):
        adjusted={**curve,"time_value":choice.x[offset:offset+m].reshape(len(curve["times"]),-1).tolist()}
        curves.append(clean_grid(adjusted)[0])
    actual=[surface_prices(grid,p,c) for p,c in zip(core_grid,curves)]
    return curves,{"n_grid_times":len(curve["times"]),"n_grid":len(grid),"log_strike_endpoints":[-.25,.25],
                   "minimax_points":float(sol.fun),"actual_grid_max_points":float(np.max(abs(actual[0]-actual[1])))}


def profile_envelopes(native,settings,correction,rows,physical,curve,raw_train):
    train,shape=correction.train,correction.shape
    matrix,quotes,objective,opt=base_constraints(shape,curve,train,raw_train)
    market_budget=float(max(opt)+.05)
    matrix=sparse.vstack((matrix,objective[None,:]),format="csr")
    rhs=[np.r_[b,market_budget] for b in quotes]
    grid=design_grid(train)
    with (Pricer(native,settings.backend,settings.threads,grid,order=32,dense=True) as pr,
          Pricer(native,settings.backend,settings.threads,rows,order=32,dense=True) as test):
        raw_grid=pr.price(physical)
        raw_val=test.price(physical)
    curves,sim=simultaneous(curve,train,grid,raw_grid,geometry(curve,grid),matrix,rhs,curve)
    prices=np.stack([surface_prices(rows,p,c) for p,c in zip(raw_val,curves)])
    train_prices=np.stack([surface_prices(train,p,c) for p,c in zip(raw_train,curves)])
    bid,ask,scale=[np.array([r[k] for r in train]) for k in ("bid","ask","scale")]
    actual=(np.maximum(np.maximum(bid-train_prices,train_prices-ask),0)/scale) @ objective[-len(train):]
    if max(actual)>market_budget+2e-5:
        raise ArithmeticError("budget d’ajustement du train dépassé")
    m=len(curve["strikes"])*len(curve["times"])
    X=geometry(curve,rows).toarray()
    w=curve["core_share"]
    constants=w*raw_val+(1-w)*intrinsic(rows)
    bounded=[]
    for i,row in enumerate(rows):
        cost=np.r_[X[i],np.zeros(len(train))]
        ranges=[]
        for s in (0,1):
            low=constants[s,i]+lp(cost,matrix,rhs[s]).fun
            high=constants[s,i]-lp(-cost,matrix,rhs[s]).fun
            if not low-2e-4<=prices[s,i]<=high+2e-4:
                raise ArithmeticError("témoin individuel hors enveloppe")
            ranges.append([float(low),float(high)])
        a,b=ranges
        tol=1e-6
        hits=[v[0]<=row["ask"]+tol and row["bid"]-tol<=v[1] for v in ranges]
        common=max(a[0],b[0],row["bid"])<=min(a[1],b[1],row["ask"])+tol
        bounded.append({"series":row["series"],"K":row["K"],"cp":row["cp"],"a_min":a[0],"a_max":a[1],
                        "b_min":b[0],"b_max":b[1],"a_can_hit":hits[0],"b_can_hit":hits[1],
                        "a_common_price_in_book":common})
    status={"min_training_distance":list(map(float,opt)),"max_allowed_training_distance":market_budget,
            "actual_training_distance":actual.tolist(),"num_parameters_per_grid":m,
            "common_price_possible_in_book":sum(v["a_common_price_in_book"] for v in bounded),
            "only_one_envelope_can_hit":sum(v["a_can_hit"]!=v["b_can_hit"] for v in bounded),
            "neither_envelope_can_hit":sum(not (v["a_can_hit"] or v["b_can_hit"]) for v in bounded),
            "simultaneous":sim}
    return status,bounded,curves,prices
