import csv
import gzip
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Donnees


class DonneesTests(unittest.TestCase):
    def test_captures_et_calendriers_distribues(self):
        self.assertEqual(len(Donnees.verify_folder(Donnees.DATA)), 6)

    def test_mauvais_dernier_fichier_ne_remplace_rien(self):
        specs = Donnees.manifests(Donnees.DATES)
        payload = {n: (Donnees.DATA / n).read_bytes() for n in (*specs, *Donnees.CALENDARS)}
        payload["20261124_futures.csv.gz"] = gzip.compress(b"autre seance")
        with tempfile.TemporaryDirectory() as temp, patch.object(Donnees, "from_repo", return_value=payload):
            folder = Path(temp)
            saved = folder / "20241115.csv.gz"
            saved.write_bytes(b"conserver")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Donnees.download(folder, Donnees.DATES, "depot")
            self.assertEqual(list(folder.iterdir()), [saved])
            self.assertEqual(saved.read_bytes(), b"conserver")

    def test_export_options_garde_les_prix_et_les_conventions_du_flux(self):
        names = "交易日期 契約 到期月份(週別) 履約價 買賣權 開盤價 最高價 最低價 收盤價 成交量 結算價 未沖銷契約數 最後最佳買價 最後最佳賣價 歷史最高價 歷史最低價 是否因訊息面暫停交易 交易時段 契約到期日".split()
        row = ["2026/11/24", "TXO", "202611W4", "39000.0000", "買權",
               "-", "-", "-", "-", "0", "11", "5", "9", "13", "16", "2", "", "一般", "20261125"]
        active = row.copy()
        active[2], active[9] = "202611F4", "2"
        source = io.StringIO(newline="")
        csv.writer(source).writerows([names, row, active])
        raw = Donnees.daily_format(source.getvalue().encode("cp950"), "2026-11-24", "opt")
        parsed = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(parsed[1][2:4], ["202611F4", "39000"])
        self.assertEqual(parsed[1][12:16], ["9", "13", "16", "2"])
        self.assertEqual(parsed[2][12:16], ["-"] * 4)
        with self.assertRaisesRegex(ValueError, "date"):
            Donnees.daily_format(source.getvalue().encode("cp950"), "2026-11-25", "opt")
