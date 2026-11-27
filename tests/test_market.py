import csv
import gzip
import math
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from hr import market
from hr.progress import Silent


class MarketTests(unittest.TestCase):
    def test_calendar_timezones(self):
        start = datetime.fromisoformat("2024-12-15T13:45:00+08:00")
        local_expiry = datetime.fromisoformat("2024-12-18T13:30:00+08:00")
        event = datetime.fromisoformat("2024-12-18T14:00:00-05:00")
        weight = market.event_exposure(start, local_expiry, [event], 2, 0.75)
        self.assertGreater(weight, 0)
        self.assertLess(weight, 0.25)
        self.assertEqual(market.event_exposure(start, event, [event], 2, 0.75), 1)
        self.assertEqual(
            market.event_exposure(event, event + timedelta(days=1), [event], 2, 0.75), 0
        )
        self.assertAlmostEqual(
            weight,
            market.event_exposure(start, local_expiry, [event.astimezone(UTC)], 2, 0.75),
        )

    def test_archive_and_holdout(self):
        d = market.ROOT / "data"
        cal = market.official_expiries(d / "expiries.csv")
        events = market.load_events(d / "events.csv")
        for key in ("20241115", "20261124"):
            opts = d / (key + ".csv.gz")
            fut = d / (key + "_futures.csv.gz")
            raw, digest = market.read_snapshot(opts)
            original, audit = market.make_panel(opts, fut, cal, events, 0.02, 2, 0.75, Silent())
            self.assertEqual(audit["raw_options_sha256"], digest)
            rows = list(market.rows(raw))
            for r in rows:
                k = market.num(r["履約價"])
                if r["契約"] == "TXO" and math.isfinite(k) and market.reserved(r[market.SERIES], k):
                    r[market.BID] = r[market.ASK] = "-"
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "masked.csv"
                with path.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                altered, _ = market.make_panel(path, fut, cal, events, 0.02, 2, 0.75, Silent())
                self.assertEqual([r for r in original if not r["test"]], altered)

    def test_inner_folds_exclude_outer_strikes(self):
        d = market.ROOT / "data"
        files = (d / "20261124.csv.gz", d / "20261124_futures.csv.gz")
        cal = market.official_expiries(d / "expiries.csv")
        events = market.load_events(d / "events.csv")
        for fold in range(3):
            panel, _ = market.make_panel(
                *files, cal, events, 0.02, 2, 0.75, Silent(), inner_fold=fold
            )
            for r in panel:
                self.assertFalse(market.reserved(r["series"], r["K"]))
                self.assertEqual(r["test"], market.inner_fold_id(r["series"], r["K"]) == fold)

    def test_collection_revisions(self):
        original = market.ROOT / "data" / "20261124.csv.gz"
        raw = gzip.decompress(original.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = market.pack_snapshot(raw, root, "Opt")
            self.assertEqual(first, market.pack_snapshot(raw, root, "Opt"))
            corrected = market.pack_snapshot(raw + b"\n", root, "Opt")
            self.assertNotEqual(corrected, first)
            self.assertEqual(market.read_snapshot(first)[0], raw)
            self.assertEqual(market.read_snapshot(corrected)[0], raw + b"\n")


if __name__ == "__main__":
    unittest.main()
