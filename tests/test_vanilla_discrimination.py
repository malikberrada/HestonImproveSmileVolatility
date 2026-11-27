import copy
import csv
import gzip
import io
import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hr import market
from hr.vanilla_baskets import traded_baskets
from hr.vanilla_certificate import issue_certificate, verify_certificate
from hr.vanilla_data import Dataset
from hr.vanilla_design import design_weights, efficient_residual
from hr.vanilla_resolution import shaped_advantage, width_resolution
from hr.vanilla_scores import assess, choose, labels, book_masks, transitions


ROOT=Path(__file__).resolve().parents[1]


def example_rows():
    return [dict(F=100.,D=1.,K=k,cp=side,bid=b,ask=a,mid=(a+b)/2,scale=1.,series="X",k=math.log(k/100.))
            for k,side,b,a in [(90.,"P",1.,1.4),(95.,"P",2.,2.6),(100.,"C",5.5,6.5),(105.,"C",3.0,3.6)]]


class DiscriminationTests(unittest.TestCase):
    def test_reweighting_improves_after_profiling_nuisance_and_preserves_budgets(self):
        groups=np.array(["a"]*4+["b"]*4)
        initial=np.ones(8)/8
        nuisance=np.array([[1.,i%4] for i in range(8)])
        slope=np.array([1.,.2,.1,-1.,1.,.4,.3,-.2])
        win,info=design_weights(initial,groups,slope,nuisance)
        self.assertGreater(info["optimized"],info["initial"])
        self.assertTrue(np.all(win>=.5*initial-1e-12) and np.all(win<=2*initial+1e-12))
        for key in np.unique(groups):
            self.assertAlmostEqual(sum(win[groups==key]),sum(initial[groups==key]))
        # A removable component cannot change the optimized information.
        target,_=efficient_residual(win,slope+nuisance@np.array([2.,-.4]),nuisance)
        self.assertAlmostEqual(target,info["optimized"])

    def test_bid_ask_box_extrema_are_attainable_and_orientation_reverses(self):
        rows=example_rows()
        p=np.array([[1.1,2.1,5.7,3.1],[1.35,2.4,6.0,3.15]])
        results=[]
        for bits in itertools.product(("ask","bid"),repeat=len(rows)):
            z=np.array([r[k] for r,k in zip(rows,bits)])
            results.append(np.mean((p[1]-z)**2-(p[0]-z)**2))
        observed=assess(rows,p,0)
        np.testing.assert_allclose(observed["squared_loss_advantage_bounds"],[min(results),max(results)])
        np.testing.assert_allclose(assess(rows,p,1)["squared_loss_advantage_bounds"],[-max(results),-min(results)])
        self.assertEqual(observed["both"],4)
        self.assertEqual(sum(transitions(labels(book_masks(rows,p)),labels(book_masks(rows,p)))["both"].values()),4)
        width=width_resolution(rows,p,0)
        self.assertIsNone(width["full_width_multiplier_to_exceed_25_spreads"])

    def test_exact_certificate_has_a_feasible_witness_and_detects_tampering(self):
        rows=example_rows()
        p=np.array([[1.2,2.2,6.0,3.2],[2.4,3.8,8.1,5.3]])
        cert=issue_certificate(rows,p,0)
        self.assertTrue(cert["verified"])
        report=verify_certificate(rows,p,0,cert)
        self.assertGreater(report["lower"],0)
        f=shaped_advantage(rows,p,0)
        self.assertLessEqual(report["lower"],f["advantage_bounds"][0]+1e-10)
        wrong=copy.deepcopy(cert)
        wrong["feasible_normalized_calls"][0][0]="10"
        with self.assertRaises(ValueError):
            verify_certificate(rows,p,0,wrong)
        wrong=copy.deepcopy(cert)
        wrong["bounds_nano"][0]+=1
        with self.assertRaises(ValueError):
            verify_certificate(rows,p,0,wrong)

    def test_inconsistent_books_do_not_produce_a_preference_certificate(self):
        rows=example_rows()
        rows[-1].update(bid=20.,ask=21.)
        p=np.ones((2,len(rows)))
        self.assertFalse(issue_certificate(rows,p,0)["verified"])
        self.assertFalse(shaped_advantage(rows,p,0)["original_books_shape_feasible"])

    def test_positive_portfolio_uses_only_listed_strikes_and_sides(self):
        rows=example_rows()
        rows[0].update(K=91.,k=math.log(.91))
        weights,names=traded_baskets(rows)
        self.assertEqual(names,["X"])
        self.assertTrue(np.all(weights.data>0))
        self.assertAlmostEqual(weights.sum(),1.)
        self.assertEqual(weights.nnz,4)
        self.assertEqual(traded_baskets(rows[:2])[0].shape,(0,2))

    def test_internal_choice_excludes_degraded_models(self):
        rows=example_rows()
        mid=np.array([r["mid"] for r in rows])
        good=np.stack([mid+.03,mid-.01])
        bad=np.stack([mid+4,mid])
        chosen,_,_=choose({("good",.35):[(rows,good)],("bad",.90):[(rows,bad)]})
        self.assertEqual(chosen["scheme"],"good")
        self.assertEqual(chosen["favorite"],1)

    def test_heldout_quote_perturbation_leaves_every_training_input_unchanged(self):
        options=ROOT/"data/20261124.csv.gz"
        fut=ROOT/"data/20261124_futures.csv.gz"
        args=(fut,market.official_expiries(ROOT/"data/expiries.csv"),market.load_events(ROOT/"data/events.csv"),
              {"rate":.02,"window_days":2.,"jump_share":.75})
        original=Dataset(options,*args)
        physical_rows=list(market.rows(market.read_snapshot(options)[0]))
        for r in physical_rows:
            if r["契約"].strip()!="TXO" or not market.reserved(r[market.SERIES].strip(),market.num(r["履約價"])):
                continue
            for k in (market.BID,market.ASK):
                val=market.num(r[k])
                if val>0:
                    r[k]=str(val*1.001)
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=physical_rows[0].keys())
        writer.writeheader()
        writer.writerows(physical_rows)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"perturbed.csv.gz"
            path.write_bytes(gzip.compress(buf.getvalue().encode("utf-8-sig")))
            altered=Dataset(path,*args)
            self.assertEqual(original.assign,altered.assign)
            for fold in (None,0,1,2):
                left,right=original.sample(fold),altered.sample(fold)
                self.assertEqual(left.sessions,right.sessions)
                self.assertEqual(left.enrichment,right.enrichment)
                self.assertTrue(all(not market.reserved(r["series"],r["K"])
                                    for group in left.sessions.values() for r in group))
                if fold is None:
                    self.assertNotEqual(left.validation,right.validation)
                else:
                    self.assertEqual(left.validation,right.validation)


if __name__=="__main__":
    unittest.main()
