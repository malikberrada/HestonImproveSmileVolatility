# Market data and redistribution rights

**Securities and Futures Bureau, Financial Supervisory Commission, Executive Yuan, R.O.C. / Taiwan Futures Exchange (TAIFEX), 2024 and 2026.** Taiwan distributes *Options daily trading information* (dataset 11320, DailyMarketReportOpt) and *Futures daily trading market* (dataset 11319, DailyMarketReportFut) under its Open Government Data License, version 1.0. The included copies and derived tables may be used under that license. Section 2.1 grants the rights to reproduce, redistribute and adapt the data. Section 3.2 requires attribution. Keep this notice with any redistribution of the data or derived tables. [Options](https://data.gov.tw/en/datasets/11320) · [Futures](https://data.gov.tw/en/datasets/11319) · [License](https://data.gov.tw/en/license) · [TAIFEX terms, section III](https://www.taifex.com.tw/cht/edu/userTerms)

| Trading session | Resource | Raw rows | Source |
|---|---|---:|---|
| November 15, 2024 | Options | 7,388 | November 17 capture of the official CSV, preserved by the Internet Archive |
| November 15, 2024 | Futures | 2,118 | November 17 capture of the official CSV, preserved by the Internet Archive |
| November 24, 2026 | Options | 14,270 | CSV from the official data feed |
| November 24, 2026 | Futures | 2,194 | CSV from the official data feed |

The four gzip files preserve the original CSV bytes. Each `*.csv.json` manifest gives the official URL, SHA-256 of the uncompressed CSV, trading date and, for 2024, the archive URL. The base32-encoded SHA-1 hashes of the two archived responses were checked against the archive’s CDX indexes. The 2024 files use Big5/CP950 encoding. The 2026 files use UTF-8 with a byte order mark. The current feed rolls over to the next session. For November 24, the download command queries the historical forms by date.

## Download both sessions from their sources

From the repository root, run `py -3.12 Donnees.py telecharger --source fournisseur --dossier donnees_telechargees`. On Linux, use `python3.12`. [Download and conversion code](../Donnees.py)

- **2024.** The command retrieves the official November 15 CSVs as archived on November 17 and checks their bytes against the reference hashes. [Options capture](https://web.archive.org/web/20241117234312id_/https://www.taifex.com.tw/data_gov/taifex_open_data.asp?data_name=DailyMarketReportOpt) · [Futures capture](https://web.archive.org/web/20241117151236id_/https://www.taifex.com.tw/data_gov/taifex_open_data.asp?data_name=DailyMarketReportFut)
- **2026.** The command requests all products and sessions from the TAIFEX historical exports `optDataDown` and `futDataDown`, using `2026/11/24` as both the start and end date. It prints the SHA-256 of each original response. The manifests also record the hashes of the historical exports observed. [Options form](https://www.taifex.com.tw/cht/3/optDailyMarketView) · [Futures form](https://www.taifex.com.tw/cht/3/futDailyMarketView)

The 2026 historical exports use a different format from the two open-data CSVs used in the study. Conversion reproduces the original headers, columns, dates, encoding and line endings. For options, it restores the original series order and strike format and marks the four fields that the feed omits for zero-volume rows (bid, ask, historical high and historical low). For futures, it removes the 101 zero-volume calendar-spread rows and restores the `NULL` marker for blank overnight settlement prices on outright contracts. The remaining quotes come from the dated export. These rules were verified for this session.

A download succeeds only if the four retrieved or reconstructed CSVs match the hashes and trading dates of the calibration snapshots. The downloader verifies the files before replacing any existing copies. If an archive or form is unavailable, `py -3.12 Donnees.py telecharger --source depot --dossier donnees_telechargees` retrieves the frozen copies from Git. [Replication commands](../README.md)

Derived columns include estimated forwards, ACT/365 time to expiry, model prices and validation splits. Prices and spreads are in index points. One TXO point is worth NTD 50 per contract. The best bid and ask are the published end-of-session quotes. The files do not give individual quote timestamps. TXO contracts are European and cash-settled. [TXO contract specifications](https://www.taifex.com.tw/enl/eng2/tXO)

The two auxiliary CSVs contain expiry and meeting dates taken from institutional calendars. The regular-session timestamp is 13:45 Taipei time, or 13:30 for an expiring contract. The calendar covers the series in both snapshots and the additional series explicitly named in it. To use another expiry, add its official date to `expiries.csv`. The data preparation audit lists series with missing calendar entries. [2024 calendar](https://www.taifex.com.tw/file/taifex/eng/eng4/2024Calendar_ev2.pdf) · [2025](https://www.taifex.com.tw/file/taifex/eng/eng4/2025Calendar_ev2.pdf) · [2026](https://www.taifex.com.tw/file/taifex/eng/eng4/2026Calendar_en.pdf) · [2027](https://www.taifex.com.tw/file/taifex/eng/eng4/2027Calendar_en.pdf)

FOMC timestamps account for the New York time zone. The two periods in the file cover the snapshot horizons and the subsequent 2027 announcements listed there. For new observations, check the date range and any announced revisions. [FOMC calendars](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Calendar announced in August 2024](https://www.federalreserve.gov/newsevents/pressreleases/monetary20240809a.htm) · [November 2026 revision](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm)
