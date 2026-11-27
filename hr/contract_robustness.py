"""Price ranges over comparable paired calibrations and book-compatible mark bounds."""
from fractions import Fraction

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .contract_select import REFERENCE, RISK_FACTOR, edge_buffer, quote_arrays
from .vanilla_certificate import exact_problem, feasible, lower_bound, rational

TOL = 1e-7


class RiskRegion:
    """Continuous relaxation of the mixture catalog including both local and global error budgets."""
    def __init__(self, selector):
        bid,ask,mid,scale=quote_arrays(selector.rows)
        basis=selector.basis
        n,h,k=basis.shape
        # Flatten observations within a speed. Separate epigraphs cover absolute and outside-book loss.
        X=(basis/scale[:,None,None]).transpose(1,0,2).reshape(h*n,k)
        M, B, A = [np.tile(v/scale,h) for v in (mid,bid,ask)]
        eye=sparse.eye(n*h,format="csr")
        zero=sparse.csr_matrix(eye.shape)
        self.base=sparse.bmat([[X,-eye,zero],[-X,-eye,zero],[X,zero,-eye],[-X,zero,-eye]],format="csr")
        self.b=np.r_[M,-M,A,-B]
        self.n,self.k=n,k
        self.ref_losses=selector.loss[selector.ref]
        self.pool=selector.pool
        self.dim=k+4*n
        self.eq=sparse.csr_matrix(([1.]*k,([0]*k,range(k))),shape=(1,self.dim))
        self.bounds=[(0,1)]*k+[(0,None)]*(4*n)

    def for_target(self, local):
        extra, limits=[],[]
        for p in (self.pool,local):
            for l in (0,1):
                for h in (0,1):
                    vec=np.zeros(self.dim)
                    start=self.k+(l*2+h)*self.n
                    vec[start:start+self.n]=p
                    extra.append(vec)
                    limits.append(RISK_FACTOR*(p @ self.ref_losses[:,h,l])+1e-10)
        return sparse.vstack([self.base,sparse.csr_matrix(np.array(extra))],format="csr"),np.r_[self.b,limits]

    def assess(self, local, basis, row):
        A,b=self.for_target(local)
        options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}
        lower,upper=[],[]
        for feature in (basis[0],basis[1],basis[1]-basis[0],(basis[1]+basis[0])/2):
            obj=np.zeros(self.dim)
            obj[:self.k]=feature
            interval=[]
            for sign in (1,-1):
                sol=linprog(sign*obj,A_ub=A,b_ub=b,A_eq=self.eq,b_eq=[1],bounds=self.bounds,
                            method="highs",options=options)
                if not sol.success:
                    raise ArithmeticError(sol.message)
                interval.append(float(feature@sol.x[:self.k]))
            lower.append(interval[0])
            upper.append(interval[1])
        bid,ask=row["bid"],row["ask"]
        def always_inside(j):
            return lower[j]>=bid+TOL and upper[j]<=ask-TOL
        def always_outside(j):
            return upper[j]<bid-TOL or lower[j]>ask+TOL
        robust = ("only_a" if always_inside(0) and always_outside(1) else
                  "only_b" if always_inside(1) and always_outside(0) else "unresolved")
        # Best possible *common* clearance for each exclusive outcome, permitting hindsight
        # only for this upper bound. Each target gets its own relaxation of the joint strip.
        best = []
        for h in (0,1):
            if lower[h]>ask+TOL or upper[h]<bid-TOL or (lower[1-h]>bid+TOL and upper[1-h]<ask-TOL):
                best.append(None)
                continue
            margins=[]
            for sign, boundary in ((1,bid),(-1,-ask)):
                # m <= p[h]-bid, ask-p[h], and either bid-p[other] or p[other]-ask.
                extra=np.zeros((3,self.dim+1))
                extra[:,:self.k]=[-basis[h],basis[h],sign*basis[1-h]]
                extra[:,-1]=1.
                sys=sparse.vstack((sparse.hstack((A,sparse.csr_matrix((A.shape[0],1)))),sparse.csr_matrix(extra)))
                sol=linprog(np.r_[np.zeros(self.dim),-1.],A_ub=sys,b_ub=np.r_[b,-bid,ask,boundary],
                            A_eq=sparse.hstack((self.eq,[[0.]])),b_eq=[1],bounds=self.bounds+[(None,None)],
                            method="highs",options=options)
                if not sol.success:
                    raise ArithmeticError(sol.message)
                margins.append(float(sol.x[-1]))
            best.append(max(margins))
        d=edge_buffer([row])[0]
        return {"min_a":lower[0],"max_a":upper[0],"min_b":lower[1],"max_b":upper[1],
                "min_gap":lower[2],"max_gap":upper[2],"min_center":lower[3],"max_center":upper[3],
                "robust":robust,"best_edge_a":best[0],"best_edge_b":best[1],
                "possible_margin":any(m is not None and m>=d-TOL for m in best)}


def mark_projection(rows):
    """Per-expiry normalized-call LPs. Every reported endpoint bound has an exact rational dual."""
    neutral=[np.zeros(len(rows)),np.zeros(len(rows))]
    lo,hi,matrix,_,_=exact_problem(rows,neutral,0)
    n=len(rows)
    A=np.zeros((len(matrix),n))
    b=np.array([float(c) for _,c in matrix])
    for j,(coeff,_) in enumerate(matrix):
        for i,c in coeff.items():
            A[j,i]=float(c)
    bounds=list(zip(map(float,lo),map(float,hi)))
    opt={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
    sides=np.vstack((A,np.eye(n),-np.eye(n)))
    if any(l>u for l,u in bounds):
        return None
    center=linprog(np.r_[np.zeros(n),-1.],A_ub=np.column_stack((sides,np.ones(len(sides)))),
                   b_ub=np.r_[b,np.array(hi,float),-np.array(lo,float)],bounds=bounds+[(0,1)],options=opt)
    if not center.success:
        return None
    cn=list(map(rational,center.x[:-1]))
    if not feasible(cn,(lo,hi,matrix,[],0)):
        return None
    den=10**10
    certificate={"center":list(map(str,cn)),"den":den,"bounds":[]}
    for i,row in enumerate(rows):
        f,d,k=map(rational,(row["F"],row["D"],row["K"]))
        df=d*f
        c=[Fraction(0)]*n
        c[i]=df
        constant=-d*(f-k) if row["cp"]=="P" else Fraction(0)
        problem=(lo,hi,matrix,c,constant)
        claim={}
        for name,sign in (("low",1),("high",-1)):
            obj=np.zeros(n)
            obj[i]=sign
            sol=linprog(obj,A_ub=A,b_ub=b,bounds=bounds,method="highs",options=opt)
            if not sol.success:
                raise ArithmeticError(sol.message)
            dual=[max(0,round(-float(x)*float(df)*den)) for x in sol.ineqlin.marginals]
            bound=sign*lower_bound(problem,sign,dual,den)
            claim[name]=str(bound)
            claim["dual_"+name]=dual
        certificate["bounds"].append(claim)
    return certificate


def closer_for_region(region, lower, upper):
    # The loss difference is 2*(pB-pA)*((pA+pB)/2 - fair).
    low, high = float(lower),float(upper)
    if region["min_gap"]>TOL:
        if region["min_center"]>high+TOL:
            return "a"
        if region["max_center"]<low-TOL:
            return "b"
    if region["max_gap"] < -TOL:
        if region["max_center"]<low-TOL:
            return "a"
        if region["min_center"]>high+TOL:
            return "b"
    return "unresolved"
