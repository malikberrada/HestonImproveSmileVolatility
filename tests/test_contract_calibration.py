import copy
import unittest

import numpy as np

from hr.contract_bases import geometry, ordered_speeds, predict_bases
from hr.contract_marks import closer_on_interval, verify_marks
from hr.contract_robustness import RiskRegion, mark_projection
from hr.contract_select import Selector, REFERENCE, classifications, simplex_catalog, enforce_shape
from hr.vanilla_certificate import rational


def samples():
    strikes=[90.,95.,100.,105.,110.]
    rows=[dict(F=100.,D=1.,cp="C",K=k,k=np.log(k/100.),T=.1,series="X",expiry="2026-01-01",
               exposure=0.,bid=mid-.5,ask=mid+.5,mid=mid,scale=.5) for k,mid in zip(strikes,[12,9,6.4,4.3,2.8])]
    # Every individual basis is convex, yet strike-dependent mixtures may introduce a butterfly.
    arr=np.array([r["mid"] for r in rows])[:,None,None]+np.array([
        [.22,1.02,-.24,-1.09,.49],[-.31,-.18,.99,.64,1.61]])[None,:,:]
    return rows,arr


class ContractTests(unittest.TestCase):
    def test_catalog_and_symmetric_selection(self):
        rows,basis=samples()
        w=simplex_catalog()
        self.assertEqual(len(np.unique(w,axis=0)),1001)
        np.testing.assert_allclose(w.sum(axis=1),1)
        self.assertTrue(np.all(w>=0))
        self.assertEqual(ordered_speeds([120,104.8]),(104.8,120.))
        v=Selector(rows,basis)
        u=Selector(rows,basis[:,::-1,:])
        for r in rows:
            np.testing.assert_array_equal(v.choose(r)[0],u.choose(r)[0])
            self.assertTrue(v.choose(r)[1]["eligible"]>0)
        allow=geometry(dict(rows[0],ask=800))
        self.assertNotIn("ask",allow)
        with self.assertRaises(ValueError):
            predict_bases(None,None,[rows[0]],{})

    def test_profiling_lp_contains_convex_admissible_pair(self):
        rows,basis=samples()
        v=Selector(rows,basis)
        region=RiskRegion(v)
        proximity=v.local_weights(rows[0])
        result=region.assess(proximity,basis[0],rows[0])
        catalog=v.weights[v.global_ok & v.within(v.risk(proximity))]
        prices=catalog@basis[0].T
        np.testing.assert_array_less([result["min_a"]-1e-6,result["min_b"]-1e-6],prices.min(axis=0))
        np.testing.assert_array_less(prices.max(axis=0),[result["max_a"]+1e-6,result["max_b"]+1e-6])
        self.assertLessEqual(result["min_gap"]-1e-6,np.min(prices[:,1]-prices[:,0]))
        self.assertGreaterEqual(result["max_center"]+1e-6,np.max(prices.mean(axis=1)))

    def test_projection_holds_for_both_speeds_after_order_permutation(self):
        rows,basis=samples()
        w=np.eye(5)[[0,1,3,4,0]]
        final,keep,price=enforce_shape(rows,basis,w)
        self.assertTrue(np.any(keep<.999))
        perm=[3,0,4,1,2]
        _,_,other=enforce_shape([rows[i] for i in perm],basis[perm,::-1,:],w[perm])
        np.testing.assert_allclose(other[:,::-1],price[perm],atol=1e-7)
        np.testing.assert_allclose(final,REFERENCE+keep[:,None]*(w-REFERENCE))

    def test_exact_marks_tamper_and_boundaries(self):
        rows,_=samples()
        cert=mark_projection(rows)
        self.assertIsNotNone(cert)
        intervals=verify_marks(rows,cert)
        self.assertEqual(len(intervals),len(rows))
        fake=copy.deepcopy(cert)
        fake["bounds"][0]["low"]="0"
        with self.assertRaises(ValueError):
            verify_marks(rows,fake)
        self.assertEqual(closer_on_interval(2,4,rational(2),rational(3)),"unresolved")
        self.assertEqual(closer_on_interval(4,2,rational(1),rational("2.9")),"b")
        self.assertEqual(classifications(rows[:1],np.array([[rows[0]["ask"],rows[0]["ask"]+.01]]))[0],"only_a")


if __name__=="__main__":
    unittest.main()
