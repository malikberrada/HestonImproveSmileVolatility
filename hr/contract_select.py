"""Symmetric, quote-blind model selection at the geometry of a target vanilla."""
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from .market import tick
from .vanilla_design import unit_weights

RISK_FACTOR = 1.05
GRID_STEPS = 10
REFERENCE = np.array([1.,0.,0.,0.,0.])


def simplex_catalog(k=5, steps=GRID_STEPS):
    # Integer compositions of steps; each point is visited exactly once.
    cuts = np.array(list(combinations(range(steps+k-1),k-1)))
    parts = np.diff(np.column_stack((-np.ones(len(cuts),int),cuts,np.full(len(cuts),steps+k-1))),axis=1)-1
    return parts/steps


def quote_arrays(rows):
    return tuple(np.array([r[k] for r in rows]) for k in ("bid","ask","mid","scale"))


def edge_buffer(rows):
    return np.array([min((r["ask"]-r["bid"])/10,tick(r["mid"])/4) for r in rows])


def classifications(rows, pair):
    bid,ask,_,_=quote_arrays(rows)
    a,b=np.moveaxis(np.asarray(pair),-1,0)
    ina,inb=(a>=bid)&(a<=ask),(b>=bid)&(b<=ask)
    return np.select([ina&inb,ina,inb],["both","only_a","only_b"],default="neither")


def coordinates(rows):
    t=np.array([r["T"] for r in rows])
    return np.column_stack((np.log2(t), [r["k"] for r in rows]/(.35*np.sqrt(t))))


class Selector:
    def __init__(self, rows, basis):
        self.rows = rows
        self.basis = np.asarray(basis,dtype=float)
        if self.basis.shape != (len(rows),2,len(REFERENCE)) or not np.isfinite(self.basis).all():
            raise ValueError("prévisions internes manquantes")
        self.weights = simplex_catalog()
        self.ref = int(np.argmax(self.weights[:,0]))
        self.x = coordinates(rows)
        self.pool = unit_weights([r["series"] for r in rows])
        bid,ask,mid,scale = (v[None,:,None] for v in quote_arrays(rows))
        forecast = np.einsum("ihk,ck->cih",self.basis,self.weights,optimize=True)
        self.loss = np.stack((abs(forecast-mid)/scale,np.maximum(0,np.maximum(bid-forecast,forecast-ask))/scale),axis=-1)
        delta = edge_buffer(rows)[None,:,None]
        inside = (bid+delta <= forecast)&(forecast <= ask-delta)
        outside = (forecast < bid-delta)|(forecast > ask+delta)
        self.exclusive = (inside[:,:,0]&outside[:,:,1])|(inside[:,:,1]&outside[:,:,0])
        self.global_risk = self.risk(self.pool)
        self.global_ok = self.within(self.global_risk)

    def local_weights(self, row):
        # One unit in log2(T) corresponds to a doubling of tenor.
        # One standardized strike unit uses a fixed 35% annual volatility scale.
        u = (self.x-coordinates([row])[0])/np.array([1.,.75])
        kern = np.exp(-.5*(u*u).sum(axis=1))*self.pool
        if kern.sum()<1e-250:
            return self.pool.copy()
        return .90*kern/kern.sum()+.10*self.pool

    def risk(self, proximity):
        return np.einsum("cihl,i->chl",self.loss,proximity,optimize=False)

    def within(self, risks):
        return (risks <= RISK_FACTOR*risks[self.ref]+1e-11).all(axis=(1,2))

    def choose(self, row=None):
        proximity = self.pool if row is None else self.local_weights(row)
        risks = self.global_risk if row is None else self.risk(proximity)
        ids = np.flatnonzero(self.global_ok & self.within(risks))
        reward = self.exclusive[ids] @ proximity
        # Deterministic tie-break: combined normalized price and book errors,
        # then closest to the reference, then the catalog's fixed row order.
        order = np.lexsort((ids, -self.weights[ids,0], risks[ids].sum(axis=(1,2)).round(11),-reward.round(12)))
        pick = ids[order[0]]
        return self.weights[pick], {"eligible":len(ids),"validated_reward":float(reward[order[0]]),
                                    "risk":risks[pick].tolist(),"reference_risk":risks[self.ref].tolist()}


def shape_margins(rows, prices):
    # Nonnegative entries are the bounds, vertical and butterfly conditions on this strike strip.
    k = np.array([r["K"] for r in rows])
    f,d=rows[0]["F"],rows[0]["D"]
    prod = d*(f-k)
    parity = prod*np.array([r["cp"]=="P" for r in rows])
    call = prices+parity
    lower = np.maximum(prod,0.)
    slope = np.diff(call)/np.diff(k)
    return np.r_[call-lower,d*f-call,-slope,d+slope,np.diff(slope)]


def enforce_shape(rows, basis, local):
    # Interpolate each local rule toward the same profiled reference on the quoted geometry.
    # No target bid/ask enters the LP. The shrinkage for a contract is identical for the two speeds.
    base = basis[:,:,0]
    target = np.einsum("ihk,ik->ih",basis,local)
    keep = np.ones(len(rows))
    for series in sorted({r["series"] for r in rows}):
        idx = sorted([i for i,r in enumerate(rows) if r["series"]==series],key=lambda i:rows[i]["K"])
        strip = [rows[i] for i in idx]
        if len({r["K"] for r in strip})!=len(idx):
            raise ValueError("une cotation OTM unique par strike est requise")
        block, rhs = [],[]
        for h in (0,1):
            ref = base[idx,h]
            change = target[idx,h]-ref
            margins = shape_margins(strip,ref)
            if min(margins)<-2e-7:
                raise ValueError("la surface témoin viole les contraintes en strike")
            jac = np.stack([shape_margins(strip,ref+delta)-margins for delta in np.diag(change)],axis=1)
            block.extend(-jac)
            rhs.extend(np.maximum(margins,0))
        A, b = np.asarray(block),np.asarray(rhs)
        if np.max(A.sum(axis=1)-b)>1e-12:
            # Sorted strike order also fixes the order on degenerate LP faces.
            sol = linprog(-np.ones(len(idx)),A_ub=A,b_ub=b,bounds=(0,1),method="highs",
                          options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
            if not sol.success:
                raise ArithmeticError(sol.message)
            keep[idx]=sol.x.clip(0,1)
    final = REFERENCE+keep[:,None]*(local-REFERENCE)
    prices=np.einsum("ihk,ik->ih",basis,final)
    for s in sorted({r["series"] for r in rows}):
        ids=sorted((i for i,r in enumerate(rows) if r["series"]==s),key=lambda i:rows[i]["K"])
        if min(min(shape_margins([rows[i] for i in ids],prices[ids,h])) for h in (0,1)) < -2e-7:
            raise ArithmeticError("contrôle des prix après raccord en strike")
    return final, keep, prices
