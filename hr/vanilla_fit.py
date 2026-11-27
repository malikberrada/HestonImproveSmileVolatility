"""Symmetric speed profiles and a single convex surface correction estimated on training vanillas."""

import math
from contextlib import ExitStack

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import least_squares

from .marginals import CORE_SHARE, MarginalFit, interpolation
from .native import BASE, Pricer
from .short_limit import clean_grid
from .vanilla_design import design_weights, unit_weights


def robust_residual(e):
    return np.sqrt(2/(1+np.hypot(1,e)))*e


class PairedCore:
    """Common structural parameters and two free spot-variance levels for each observed session."""

    def __init__(self, native, settings, sessions, stack):
        self.sessions = list(sessions)
        self.engines = []
        self.scales, self.mids, self.groups, weights = [], [], [], []
        for key in self.sessions:
            rows = sessions[key]
            if any(r["test"] for r in rows):
                raise ValueError("prix de test parmi les cibles du noyau")
            self.engines.append(stack.enter_context(Pricer(native,settings.backend,settings.threads,
                                                          rows,order=settings.order,capacity=32)))
            self.scales.extend(r["scale"] for r in rows)
            self.mids.extend(r["mid"] for r in rows)
            groups = [key+"/"+r["series"] for r in rows]
            self.groups.extend(groups)
            weights.extend(unit_weights(groups)/len(sessions))
        self.base_weights = np.asarray(weights)
        self.scales, self.mids, self.groups = map(np.asarray,(self.scales,self.mids,self.groups))
        self.lower = np.array([math.log(.035),-.985,0.]+[math.log(.0002),math.log(.0002)]*len(sessions))
        self.upper = np.array([math.log(6.),.985,300.]+[math.log(.60),math.log(.60)]*len(sessions))

    def unit(self, xi, rho, ell, slow, fast):
        point = [math.log(xi),rho,ell]+[math.log(slow),math.log(fast)]*len(self.sessions)
        return (np.array(point)-self.lower)/(self.upper-self.lower)

    def physical(self, units, speed, j):
        values = self.lower + np.atleast_2d(units)*(self.upper-self.lower)
        p = np.tile(BASE,(len(values),1))
        p[:,10] = 0.  # Same reduced affine family for both speeds.
        p[:,3] = np.exp(values[:,0])
        p[:,4] = values[:,1]
        p[:,13] = values[:,2]
        p[:,0] = np.exp(values[:,3+2*j])
        p[:,5] = np.exp(values[:,4+2*j])
        p[:,7] = speed
        return p

    def prices(self, units, speed):
        return np.hstack([pr.price(self.physical(units,speed,j)) for j,pr in enumerate(self.engines)])

    def sensitivities(self, unit, speed):
        n = len(unit)
        up = np.minimum(np.tile(unit,(n,1)) + np.eye(n)*2e-5,1)
        down = np.maximum(np.tile(unit,(n,1)) - np.eye(n)*2e-5,0)
        prices = self.prices(np.vstack((up,down)),speed)
        return (prices[:n]-prices[n:]).T/np.diag(up-down)[None,:]

    def fit(self, speed, weights, starts):
        # Batched Jacobians reuse each transform for every strike at its maturity.
        sqrtw = np.sqrt(weights)
        def fun(x):
            e = (self.prices(x,speed)[0]-self.mids)/self.scales
            return sqrtw*robust_residual(e)
        def jac(x):
            e=(self.prices(x,speed)[0]-self.mids)/self.scales
            h=np.hypot(1,e)
            derivative=np.sqrt((1+h)/2)/h
            return (sqrtw*derivative/self.scales)[:,None]*self.sensitivities(x,speed)
        choices = [least_squares(fun, np.clip(u,0,1), jac=jac, bounds=(0.,1.), max_nfev=140,
                                 ftol=1e-9, xtol=1e-8, gtol=1e-8) for u in starts]
        winner=min(choices,key=lambda v:v.cost)
        return winner.x, {"loss":float(2*winner.cost),"nfev":winner.nfev,
                          "converged":bool(winner.success),"all_losses":[float(2*r.cost) for r in choices]}

    def profiles(self, speeds, fixed_scheme=None):
        middle=math.sqrt(speeds[0]*speeds[1])
        first=self.unit(.8,-.5,18.,.05,.06)
        second=self.unit(3.,-.3,45.,.14,.40)
        pilot,_=self.fit(middle,self.base_weights,[first,second])
        slope=(self.prices(pilot,speeds[1])-self.prices(pilot,speeds[0]))[0]/self.scales
        nuisance=self.sensitivities(pilot,middle)/self.scales[:,None]
        design,info=design_weights(self.base_weights,self.groups,slope,nuisance)
        schemes={}
        for name,weights in (("equilibre",self.base_weights),("informatif",design)):
            if fixed_scheme and name!=fixed_scheme:
                continue
            if name=="equilibre":
                joint=pilot
            else:
                joint,_=self.fit(middle,weights,[pilot,second])
            cores,diagnostics,units=[],[],[]
            for speed in speeds:
                unit,diag=self.fit(speed,weights,[joint,first,second])
                units.append(unit.copy())
                cores.append([self.physical(unit,speed,j)[0] for j in range(len(self.sessions))])
                diagnostics.append(diag)
            day=self.sessions.index("day")
            schemes[name]=dict(physical=[p[day] for p in cores],
                               by_session=[dict(zip(self.sessions,[p.tolist() for p in row])) for row in cores],
                               pilot=self.physical(joint,middle,day)[0],diagnostics=diagnostics,
                               pilot_unit=joint.copy(), profile_units=units, weights=weights.copy())
        return schemes,info


def intrinsic(rows):
    return np.array([r["D"]*max((r["F"]-r["K"])*(1 if r["cp"]=="C" else -1),0.) for r in rows])


class Correction:
    """Both speeds receive one auxiliary mean-one law. Its clock and strike grid are common."""

    def __init__(self,native,settings,train,pilot):
        self.train=train
        self.shape=MarginalFit(native,settings,train,[],pilot)
        self.X=interpolation(self.shape.times,self.shape.strikes,train)
        self.factor=np.array([r["D"]*r["F"]/100 for r in train])
        self.scales=np.array([r["scale"] for r in train])
        self.weights=unit_weights([r["series"] for r in train])
        self.mid=np.array([r["mid"] for r in train])
        self.intrinsic=intrinsic(train)

    def fit(self, core_mean, share, baskets=None):
        s=self.shape
        root=np.sqrt(self.weights)/self.scales
        X=sparse.diags(root*(1-share)*self.factor) @ self.X
        target=root*(self.mid-share*core_mean-(1-share)*self.intrinsic)
        strength=.3*((1-share)/(1-CORE_SHARE))**2/len(s.times)
        H=X.T@X+strength*s.penalty
        rhs=np.asarray(X.T@target).ravel()+strength*s.rhs
        scale=1/max(1.,max(H.diagonal()))
        constraints,lower,upper=s.A,s.lo,s.hi
        if baskets is not None and baskets.shape[0]:
            # The mean-one auxiliary law must reproduce each traded basket's affine premium.
            # Rows are scaled to similar coefficient magnitudes as the ordinary grid constraints.
            design=baskets @ sparse.diags(self.factor) @ self.X
            target_basket=np.asarray(baskets@(core_mean-self.intrinsic)).ravel()
            norm=np.maximum(1.,np.asarray(abs(design).max(axis=1).toarray()).ravel())
            constraints=sparse.vstack((s.A,sparse.diags(1/norm)@design),format="csc")
            lower,upper=np.r_[s.lo,target_basket/norm],np.r_[s.hi,target_basket/norm]
        solver=osqp.OSQP()
        solver.setup(P=sparse.triu(H*scale,format="csc"),q=-rhs*scale,A=constraints,l=lower,u=upper,
                     verbose=False,eps_abs=1e-9,eps_rel=1e-9,max_iter=100000,polishing=True)
        solution=solver.solve(raise_error=False)
        if solution.info.status_val == 7:
            solver.update_settings(max_iter=240000, eps_abs=1e-8, eps_rel=1e-8)
            solution=solver.solve(raise_error=False)
        if solution.info.status_val not in (1,2):
            raise ArithmeticError(f"surface commune: {solution.info.status}")
        err=constraints@solution.x
        if max(max(lower-err),max(err-upper))>2e-7:
            raise ArithmeticError("contraintes de forme de la surface")
        curve=dict(times=s.times.tolist(),strikes=s.strikes.tolist(),
                   time_value=solution.x.reshape(len(s.times),-1).tolist(),core_share=share)
        return clean_grid(curve)[0]


def fit_sample(native,settings,sample,speeds,selection=None):
    train=sample.sessions["day"]
    with ExitStack() as stack:
        core=PairedCore(native,settings,sample.sessions,stack)
        schemes,info=core.profiles(speeds, None if selection is None else selection[0])
        pr=stack.enter_context(Pricer(native,settings.backend,settings.threads,train,
                                      order=max(32,settings.order),dense=True))
        result={}
        for name, fit in schemes.items():
            values=pr.price(fit["physical"])
            correction=Correction(native,settings,train,fit["pilot"])
            shares=(.35,.65,.90) if selection is None else [selection[1]]
            for share in shares:
                curve=correction.fit(values.mean(axis=0),share)
                result[name,share]={**fit,"curve":curve}
    return result,info
