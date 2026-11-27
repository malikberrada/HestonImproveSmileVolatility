import copy
import math
import unittest
from datetime import datetime, timedelta
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

from hr.persistence import admits, compatible_core, forward_rates, identified, input_interval, synthetic_book
from hr.short_limit import bridge_grid, clean_grid, early_price, exact_skew, law, prices


class ShortLimitTests(unittest.TestCase):
    short = {"H": .25, "T0": .00002, "T1": .002, "m0": .002, "d": .04,
             "anchor_exposure": 0.}
    atoms = [(0.7,.25),(1.,.5),(1.3,.25)]

    def test_positive_law_and_digital_each_sign(self):
        for d in (-.20, 0., .20):
            for exponent in (.25,.5):
                s = {**self.short,"d":d,"H":exponent}
                for r in (1., .10, .001, .00001):
                    t=s["T0"]*r
                    m,p,a,b = law(s,t)
                    self.assertTrue(0 < p < 1 and 0 < a < 1 and b > 0)
                    self.assertAlmostEqual(p*b/2,(1-p)*a/2)
                    self.assertAlmostEqual(early_price(s,t,0,True),m)
                    # Differentiate with respect to normalized strike, directly on the priced call.
                    h = min(a,b)*1.e-6
                    down = early_price(s,t,math.log1p(-h),True)
                    up = early_price(s,t,math.log1p(h),True)
                    self.assertAlmostEqual(-(up-down)/(2*h),p,delta=2e-6)
                    value = exact_skew(s,t)*t**(.5-exponent)
                    limit = -math.sqrt(2*math.pi)*d/s["T0"]**exponent
                    self.assertLessEqual(abs(value-limit), 1e-5*max(1.,abs(limit)))
                    for z in (-a, -.5*a, 0., .5*b, b):
                        k = math.log1p(z)
                        self.assertAlmostEqual(early_price(s,t,k,True)-early_price(s,t,k,False),-z)

    def test_repaired_grid_has_correct_masses_and_calendar(self):
        curve = {"strikes":[0., .85, 1., 1.15, 2.], "times":[.1,.2,.3],
                 "core_share":.35, "time_value":[[0.,1.,3.,1.,0.],
                                                  [1e-11,.8,3.1,.8,0.],
                                                  [0.,.1,2.,-.001,0.]]}
        fixed, atoms = clean_grid(curve)
        self.assertAlmostEqual(sum(p for k,p in atoms),1.)
        self.assertAlmostEqual(sum(k*p for k,p in atoms),1.)
        for j, x in enumerate(curve["strikes"]):
            self.assertAlmostEqual(sum(p*max(k-x,0) for k,p in atoms),
                                   max(1-x,0)+fixed["time_value"][0][j]/100)
        self.assertTrue(np.all(np.diff(fixed["time_value"],axis=0)>=-1e-12))

    def test_quantile_bridge_against_direct_integral_and_calendar(self):
        s = self.short
        t = s["T0"]
        m,p,a,b = law(s,t)
        u = (np.arange(200001)+.5)/200001
        base = np.where(u <= 1-p,1-a+a*u/(1-p),1+b*(u-1+p)/p)
        target = np.select([u<.25,u<.75],[.7,1.],default=1.3)
        for x in (.72,.99,1.,1.001,1.25):
            vals=[]
            for lam in (0,.03,.35,.87,1.):
                for call in (True,False):
                    actual=bridge_grid(self.atoms,s,lam,x,call)
                    numerical=np.mean(np.maximum((1 if call else -1)*((1-lam)*base+lam*target-x),0.))
                    self.assertAlmostEqual(actual,numerical,delta=3e-6)
                vals.append(bridge_grid(self.atoms,s,lam,x,True))
            self.assertGreaterEqual(min(np.diff(vals)),-1e-12)
            self.assertAlmostEqual(vals[0],early_price(s,t,math.log(x),True))

    def test_full_price_branches_join_without_calendar_or_butterfly_violations(self):
        class ConstantVol:
            def __init__(self, native, backend, threads, rows, **kwargs):
                self.rows = rows
            def __enter__(self):
                return self
            def __exit__(self,*_):
                return False
            def price(self,_):
                out = []
                for row in self.rows:
                    vol = .8*math.sqrt(row["T"])
                    d1 = -row["k"]/vol + vol/2
                    sign = 1 if row["cp"] == "C" else -1
                    out.append(sign*row["D"]*(row["F"]*ndtr(sign*d1)-row["K"]*ndtr(sign*(d1-vol))))
                return np.array([out])
        t1 = self.short["T1"]
        s={**self.short, "grid_atm": .075, "affine_atm": 2*ndtr(.8*math.sqrt(t1)/2)-1}
        stand=[0.,.7,1.,1.3,2.]
        curve={"times":[s["T1"]],"strikes":stand,"core_share":.35,
               "time_value":[[100*(sum(p*max(k-x,0) for k,p in self.atoms)-max(1-x,0)) for x in stand]]}
        variant={"curve":curve,"short":s,"first_atoms":self.atoms}
        x=np.linspace(.72,1.28,141)
        times=[s["T0"]/100,s["T0"],s["T0"]*(1+1e-9),s["T1"]/3,s["T1"]*(1-1e-9),s["T1"]]
        rows=[dict(F=1.,K=k,k=math.log(k),T=t,D=1.,cp="C",exposure=0.) for t in times for k in x]
        with patch("hr.short_limit.Pricer",ConstantVol):
            p=prices(None,"cpu",1,rows,[],variant,32,True).reshape(len(times),len(x))
        self.assertGreaterEqual(np.min(np.diff(p,axis=0)),-1e-13)
        self.assertGreaterEqual(np.min(np.diff(p,n=2,axis=1)),-1e-12)
        self.assertLess(np.max(abs(p[1]-p[2])),1e-9)
        self.assertLess(np.max(abs(p[-1]-p[-2])),1e-8)

        atm = int(np.argmin(abs(x-1)))
        target_end = .35*s["affine_atm"] + .65*s["grid_atm"]
        for i in range(1,len(times)):
            fraction = (math.sqrt(times[i])-math.sqrt(s["T0"]))/(math.sqrt(s["T1"])-math.sqrt(s["T0"]))
            target = s["m0"] + fraction*(target_end-s["m0"])
            self.assertAlmostEqual(p[i,atm],target,delta=2e-12)



class PersistenceTests(unittest.TestCase):
    params={"v_s":.12,"theta_s":.05,"kappa_s":1.4,"v_f":.4,"theta_f":.018,"kappa_f":120.,
            "ell":42.,"eta":20.,"C":0.,"Y":1.5,"G":18.}
    asof=datetime.fromisoformat("2026-11-24T13:45:00+08:00")
    cfg={"window_days":2.,"jump_share":.75}

    def test_exact_global_identification_and_degeneracy(self):
        r,q=Fraction(9,10),Fraction(2,5)
        for amp in (Fraction(1,4),Fraction(-1,4)):
            z=[1+Fraction(1,10)*r**j+amp*q**j for j in range(4)]
            answer=identified(z,z,r,3.25)
            self.assertEqual(answer["status"],"point")
            self.assertEqual(list(map(Fraction,answer["q_exact"])),[q,q])
        flat=[1+Fraction(1,10)*r**j for j in range(4)]
        self.assertEqual(identified(flat,flat,r,3.)["status"],"unrestricted")
        self.assertEqual(identified([1,1,1,2],[1,1,1,2],r,3.)["status"],"empty")

    def test_bounds_agree_with_independent_lp_for_nuisance(self):
        rng=np.random.default_rng(20261126)
        r=.97
        for _ in range(10):
            z=np.array([.15+.15*r**j+.3*.4**j for j in range(4)])+rng.normal(0,.005,4)
            w=rng.uniform(.0004,.01,4)
            answer=identified(z-w,z+w,r,2.)
            for q in np.linspace(.05,.95,35):
                matrix=np.array([[1.,r**j,q**j] for j in range(4)])
                result=linprog([0,0,0],A_ub=np.vstack((matrix,-matrix)),b_ub=np.r_[z+w,-z+w],
                               bounds=[(None,None)]*3,method="highs")
                self.assertEqual(admits(answer,-math.log(q)*365/2,2),result.success)

    def test_market_conventions_and_physical_core(self):
        pair=(104.8,120.)
        for truth in pair:
            book=synthetic_book(self.params,truth,.0001,3.25,self.asof)
            interval=input_interval(book,self.asof,self.params,[],self.cfg,pair)
            self.assertTrue(interval["candidates"][str(truth)])
            self.assertFalse(interval["candidates"][str(next(k for k in pair if k!=truth))])
            witness=compatible_core(book,interval,self.params,pair)
            self.assertIsNotNone(witness)
            p=witness["parameters"]
            z=forward_rates(p,p["kappa_f"],3.25)
            self.assertTrue(all(float(w["bid"])-2e-11<=x<=float(w["ask"])+2e-11 for w,x in zip(book["windows"],z)))
        with self.assertRaises(ValueError):
            input_interval(book,self.asof,self.params,[self.asof+timedelta(days=5)],self.cfg,pair)
        with self.assertRaises(ValueError):
            input_interval({**book,"independent":False},self.asof,self.params,[],self.cfg,pair)
        broken=copy.deepcopy(book)
        broken["windows"][1]["end"]=broken["windows"][2]["end"]
        with self.assertRaises(ValueError):
            input_interval(broken,self.asof,self.params,[],self.cfg,pair)

if __name__=="__main__":
    unittest.main()
