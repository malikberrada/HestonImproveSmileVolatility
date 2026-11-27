import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hr import market
from hr.expiry_clock import clock_scales, group_folds, scale_factors, settlement_rows
from hr.marginals import surface_prices
from hr.native import BASE
from hr.progress import Silent


class ExpiryTests(unittest.TestCase):
    def test_interpolated_clocks_and_variance_identity(self):
        c = {"times": [0.1, 0.3], "rates": [[0.5, 1.5], [2.0, 0.5]]}
        t = np.array([0.05, 0.1, 0.2, 0.3, 0.4])
        a = clock_scales(t, c) * t[:, None]
        np.testing.assert_allclose(
            a, [[0.025, 0.075], [0.05, 0.15], [0.25, 0.2], [0.45, 0.25], [0.55, 0.35]]
        )
        params = scale_factors(BASE, a / t[:, None])
        for j, k in enumerate([0, 5]):
            v, mean, speed = BASE[k : k + 3]
            expected = mean * a[:, j] + (v - mean) * (-np.expm1(-speed * a[:, j])) / speed
            pp = params[:, k : k + 3].T
            actual = pp[1] * t + (pp[0] - pp[1]) * (-np.expm1(-pp[2] * t)) / pp[2]
            np.testing.assert_allclose(actual, expected, rtol=1.0e-12)
        np.testing.assert_array_equal(params[:, 10:], np.tile(BASE[10:], (len(t), 1)))

    def test_discrete_law_and_calendar_interpolation(self):
        strikes = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        masses = np.array([[0.0, 0.1, 0.8, 0.1, 0.0], [0.1, 0.1, 0.6, 0.1, 0.1]])
        C = np.maximum(strikes[None, :] - strikes[:, None], 0) @ masses.T
        tv = (C.T - np.maximum(1 - strikes, 0)) * 100
        curve = dict(
            times=[0.1, 0.2], strikes=strikes.tolist(), time_value=tv.tolist(), core_share=0.35
        )
        rows = []
        expected = []
        for t in (0.05, 0.1, 0.15, 0.2, 0.25):
            for x in (0.25, 0.75, 1.0, 1.25, 2.3):
                for side, sgn in (("P", -1), ("C", 1)):
                    rows.append(dict(T=t, F=100, K=100 * x, D=0.97, cp=side))
                    pay = masses @ np.maximum(sgn * (strikes - x), 0)
                    expected.append(
                        0.35 * 2
                        + 0.65 * 97 * np.interp(t, [0, 0.1, 0.2], np.r_[max(0, sgn * (1 - x)), pay])
                    )
        np.testing.assert_allclose(
            surface_prices(rows, np.full(len(rows), 2.0), curve), expected, rtol=1e-12
        )

    def test_support_partition_and_hidden_books(self):
        d = market.ROOT / "data"
        src = [d / "20261124.csv.gz", d / "20261124_futures.csv.gz"]
        cal = market.official_expiries(d / "expiries.csv")
        events = market.load_events(d / "events.csv")
        book_args = (cal, events, 0.02, 2, 0.75, Silent())
        full, a = market.make_panel(*src, *book_args)
        train = [r for r in full if not r["test"]]
        marks = settlement_rows(src[0], train)
        self.assertEqual(len(marks), 164)
        self.assertFalse(any(r["series"] == "202701" for r in marks))
        fmap, pins = group_folds(src[0], train, a)
        self.assertEqual(len(pins["202611F4"]), 3)
        n = 0
        for j in range(3):
            panel, _ = market.make_panel(*src, *book_args, inner_fold=j, fold_map=fmap)
            tr = [r for r in panel if not r["test"]]
            n += sum(r["series"] == "202611F4" and r["test"] for r in panel)
            support = {
                s: [r["K"] for r in tr if r["series"] == s] for s in {r["series"] for r in tr}
            }
            for r in settlement_rows(src[0], tr, fmap, j):
                s, k = r["series"], r["K"]
                self.assertFalse(market.reserved(s, k))
                self.assertNotEqual(fmap.get((s, k), market.inner_fold_id(s, k)), j)
                self.assertLessEqual(min(support[s]), k)
                self.assertLessEqual(k, max(support[s]))
        self.assertEqual(n, 7)
        raw, _ = market.read_snapshot(src[0])
        parsed = list(market.rows(raw))
        for r in parsed:
            k = market.num(r["履約價"])
            if (
                r["契約"] == "TXO"
                and math.isfinite(k)
                and market.reserved(r[market.SERIES].strip(), k)
            ):
                for field in (market.BID, market.ASK, "結算價", "成交量"):
                    r[field] = "-"
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "hidden.csv"
            with f.open("w", encoding="utf-8-sig", newline="") as dest:
                w = csv.DictWriter(dest, parsed[0])
                w.writeheader()
                w.writerows(parsed)
            masked, b = market.make_panel(f, src[1], *book_args)
            self.assertEqual(masked, train)
            self.assertEqual(marks, settlement_rows(f, masked))
            self.assertEqual((fmap, pins), group_folds(f, masked, b))

    def test_night_session_excludes_regular_marks(self):
        d = market.ROOT / "data"
        paths = (d / "20261124.csv.gz", d / "20261124_futures.csv.gz")
        c = market.official_expiries(d / "expiries.csv")
        e = market.load_events(d / "events.csv")
        p, a = market.make_panel(*paths, c, e, 0.02, 2, 0.75, Silent(), session="night")
        self.assertEqual(a["asof"], "2026-11-24T05:00:00+08:00")
        self.assertIsNone(a["raw_futures_sha256"])
        self.assertEqual(settlement_rows(paths[0], p, session="night"), [])
        self.assertTrue(
            all(s["forward_source"] == "train_parity" for s in a["series"] if "forward_source" in s)
        )
