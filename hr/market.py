import csv
import gzip
import hashlib
import io
import json
import math
import os
import time as clock
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from .progress import atomic_json

ROOT = Path(__file__).resolve().parents[1]
TW = timezone(timedelta(hours=8))
YEAR = 365 * 86400
SOURCE = "https://www.taifex.com.tw/data_gov/taifex_open_data.asp?data_name=DailyMarketReport"
CATALOG = {"Opt": 11320, "Fut": 11319}
LICENSE = "https://data.gov.tw/en/license"
SERIES, SESSION = "到期月份(週別)", "交易時段"
BID, ASK = "最後最佳買價", "最後最佳賣價"


def decode(raw):
    for encoding in ("utf-8-sig", "cp950"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("encodage du fichier TAIFEX inconnu")


def rows(raw):
    reader = csv.DictReader(io.StringIO(decode(raw)))
    mandatory = {"日期", SERIES, SESSION, BID, ASK}
    if not mandatory.issubset(reader.fieldnames or []):
        raise ValueError("colonnes TAIFEX absentes (CSV attendu)")
    return reader


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except (ValueError, TypeError):
        return math.nan


def date_key(s):
    return (
        date.fromisoformat(s.strip().replace("/", "-"))
        if "-" in s or "/" in s
        else datetime.strptime(s.strip(), "%Y%m%d").date()
    )


def pack_snapshot(raw, folder, kind, origin=None):
    parsed = list(rows(raw))
    header = parsed[0] if parsed else {}
    if (kind == "Opt" and not {"履約價", "買賣權"} <= header.keys()) or (
        kind == "Fut" and not ({"契約代號", "契約"} & header.keys())
    ):
        raise ValueError("ressource incompatible avec le type demandé")
    dates = {date_key(r["日期"]) for r in parsed}
    if len(dates) != 1:
        raise ValueError("une date de séance par fichier est requise")
    day = next(iter(dates))
    name = day.strftime("%Y%m%d") + ("_futures" if kind == "Fut" else "") + ".csv.gz"
    path = folder / name
    digest = hashlib.sha256(raw).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        f.write(gzip.compress(raw, mtime=0))
    try:
        # Publish complete gzip bytes atomically. A provider correction keeps both versions.
        try:
            os.link(f.name, path)
        except FileExistsError:
            if hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != digest:
                name = name.replace(".csv.gz", f"_{digest}.csv.gz")
                path = folder / name
                try:
                    os.link(f.name, path)
                except FileExistsError:
                    if hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != digest:
                        raise ValueError("collision ou capture existante corrompue")
            if path.with_suffix(".json").exists():
                return path
    finally:
        Path(f.name).unlink(missing_ok=True)
    manifest = {
        "file": name,
        "trading_date": day.isoformat(),
        "sha256_uncompressed": digest,
        "records": len(parsed),
        "resource": SOURCE + kind,
        "catalog": "https://data.gov.tw/en/datasets/" + str(CATALOG[kind]),
        "license": LICENSE,
        "provider": "Securities and Futures Bureau, Financial Supervisory Commission / Taiwan Futures Exchange",
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if origin:
        manifest["archive_replay"] = origin
    atomic_json(path.with_suffix(".json"), manifest)
    return path


def collect(folder, progress):
    captured = []
    for i, kind in enumerate(("Opt", "Fut"), 1):
        url = SOURCE + kind
        for attempt in range(1, 4):
            progress.stage(f"Collecte {i}/2 {kind}", detail=f"connexion, tentative {attempt}/3")
            try:
                with urlopen(
                    Request(
                        url, headers={"User-Agent": "TXO-research/1.0", "Accept": "text/csv,*/*"}
                    ),
                    timeout=35,
                ) as r:
                    total = r.headers.get("Content-Length")
                    total_bytes = int(total) if total and total.isdigit() else None
                    progress.stage(f"Téléchargement {kind}", total_bytes, "octets")
                    data = bytearray()
                    while chunk := r.read(65536):
                        data.extend(chunk)
                        progress.tick(len(data), "octets reçus")
                path = pack_snapshot(bytes(data), folder, kind)
                progress.tick(len(data), f"{path.name} | copie horodatée écrite", force=True)
                captured.append(path)
                break
            except (URLError, TimeoutError, ConnectionError) as e:
                if attempt == 3:
                    raise
                progress.tick(0, f"{e} | nouvel essai", force=True)
                clock.sleep(attempt)
    a, b = [
        json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["trading_date"]
        for p in captured
    ]
    if a != b:
        raise ValueError(
            f"sources publiées à des dates différentes ({a}, {b}) ; instantanés conservés séparément"
        )
    return captured


def read_snapshot(path):
    path = Path(path)
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    side = path.with_suffix(".json")
    if side.is_file():
        expected = json.loads(side.read_text(encoding="utf-8"))["sha256_uncompressed"]
        if digest != expected:
            raise ValueError(f"SHA-256 incorrect : {path.name}")
    return raw, digest


def official_expiries(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return {r["series"]: date.fromisoformat(r["expiry"]) for r in csv.DictReader(f)}


def load_events(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        times = [datetime.fromisoformat(r["timestamp"]) for r in csv.DictReader(f)]
    if any(t.tzinfo is None for t in times) or len(set(times)) != len(times):
        raise ValueError("horodatages d'événements uniques et avec fuseau requis")
    return times


def event_exposure(start, end, events, window_days, jump_share):
    # Variance fraction integrated over (start,end]; pre-event window and a point mass.
    width = timedelta(days=window_days)
    exposure = 0.0
    for event in events:
        overlap = max(0.0, (min(end, event) - max(start, event - width)).total_seconds())
        exposure += (1 - jump_share) * overlap / width.total_seconds() + jump_share * (
            start < event <= end
        )
    return exposure


def reserved(series, strike):
    key = f"TXO-split-v1/{series}/{strike:.8f}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 5 == 0


def inner_fold_id(series, strike):
    key = f"TXO-inner-v1/{series}/{strike:.8f}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 3


def book(bid, ask):
    return math.isfinite(bid) and math.isfinite(ask) and ask >= bid > 0


def tick(mid):
    return (
        0.1 if mid < 10 else 0.5 if mid < 50 else 1.0 if mid < 500 else 5.0 if mid < 1000 else 10.0
    )


def weighted_median(x, w):
    ix = np.argsort(x)
    x = np.asarray(x)[ix]
    w = np.asarray(w)[ix]
    return float(x[np.searchsorted(w.cumsum(), 0.5 * w.sum())])


def futures_marks(path, day):
    if path is None:
        return {}, None
    raw, digest = read_snapshot(path)
    result = {}
    days = set()
    for r in rows(raw):
        days.add(date_key(r["日期"]))
        symbol = r.get("契約代號", r.get("契約", "")).strip()
        if symbol not in ("TX", "MTX") or r[SESSION].strip() != "一般" or "/" in r[SERIES]:
            continue
        settle = num(r["結算價"])
        if not math.isfinite(settle) or settle <= 0:
            continue
        s = r[SERIES].strip()
        if symbol == "TX" or s not in result:
            result[s] = (settle, symbol + "_settlement")
    if days != {day}:
        raise ValueError("dates différentes entre options et futures")
    return result, digest


def make_panel(
    optfile,
    futfile,
    calendar,
    events,
    rate,
    window,
    share,
    progress,
    inner_fold=None,
    fold_map=None,
    session="regular",
):
    def fold_number(series, strike):
        if fold_map is not None and (series, strike) in fold_map:
            return fold_map[series, strike]
        return inner_fold_id(series, strike)

    raw, digest = read_snapshot(optfile)
    data = list(rows(raw))
    groups = defaultdict(dict)
    count = Counter()
    dates = {date_key(r["日期"]) for r in data}
    if len(dates) != 1:
        raise ValueError("le snapshot doit couvrir une seule séance")
    day = next(iter(dates))
    session_label = {"regular": "一般", "night": "盤後"}[session]
    start = datetime.combine(day, time(13, 45) if session == "regular" else time(5, 0), TW)
    # The regular-session settlement is published after the night session.
    forwards, futdigest = futures_marks(futfile, day) if session == "regular" else ({}, None)
    progress.stage("Filtrage des lignes TAIFEX", len(data), str(day))
    for i, r in enumerate(data, 1):
        if i % 500 == 0 or i == len(data):
            progress.tick(i, f"{len(groups)} séries TXO")
        if r["契約"].strip() != "TXO" or r[SESSION].strip() != session_label:
            continue
        count[session + "_txo"] += 1
        key = r[SERIES].strip()
        groups[key]  # garder aussi les séries illiquides dans l'audit
        b, a = num(r[BID]), num(r[ASK])
        if not book(b, a):
            count["invalid_book"] += 1
            continue
        strike = num(r["履約價"])
        cp = {"買權": "C", "賣權": "P"}.get(r["買賣權"].strip())
        if not cp or not math.isfinite(strike) or strike <= 0:
            raise ValueError("contrat TXO invalide")
        if inner_fold is not None and reserved(key, strike):
            continue
        unit = groups[key].setdefault(strike, {})
        if cp in unit:
            raise ValueError(f"cotation dupliquée : {key}, {strike}, {cp}")
        unit[cp] = (b, a, num(r["成交量"]))
    panel = []
    audit = []
    progress.stage("Préparation des échéances", len(groups))
    for i, (series, chain) in enumerate(sorted(groups.items()), 1):
        progress.tick(i, series)
        meta = {"series": series, "positive_books": sum(map(len, chain.values()))}
        audit.append(meta)
        expiry = calendar.get(series)
        if not expiry:
            meta["excluded"] = "échéance absente du calendrier vérifié"
            continue
        end = datetime.combine(expiry, time(13, 30), TW)
        T = (end - start).total_seconds() / YEAR
        if T <= 0:
            meta["excluded"] = "échue"
            continue
        D = math.exp(-rate * T)
        fs = []
        weights = []
        for k, sides in chain.items():
            if (
                reserved(series, k)
                or (inner_fold is not None and fold_number(series, k) == inner_fold)
                or set(sides) != {"C", "P"}
            ):
                continue
            c, p = sides["C"], sides["P"]
            fs.append(k + (c[0] + c[1] - p[0] - p[1]) / (2 * D))
            weights.append(1 / max(c[1] - c[0] + p[1] - p[0], 2.0) ** 2)
        meta.update(expiry=str(expiry), train_parity_pairs=len(fs))
        if len(fs) >= 3:
            F = weighted_median(fs, weights)
            origin = "train_parity"
        elif series in forwards:
            F, origin = forwards[series]
        else:
            meta["excluded"] = "forward indisponible"
            continue
        if F <= 0 or not math.isfinite(F):
            raise ValueError("forward invalide")
        expo = event_exposure(start, end, events, window, share)
        candidates = []
        for k, sides in sorted(chain.items()):
            cp = "C" if k >= F else "P"
            if cp not in sides:
                continue
            b, a, volume = sides[cp]
            mid = (a + b) / 2
            logk = math.log(k / F)
            if not (
                volume > 0
                and abs(logk) <= 0.25
                and a - b <= 0.60 * mid
                and b < D * (F if cp == "C" else k)
            ):
                continue
            candidates.append(
                {
                    "date": str(day),
                    "expiry": str(expiry),
                    "series": series,
                    "T": T,
                    "F": F,
                    "D": D,
                    "exposure": expo,
                    "K": k,
                    "cp": cp,
                    "bid": b,
                    "ask": a,
                    "mid": mid,
                    "volume": volume,
                    "scale": max((a - b) / 2, tick(mid), 0.0001 * F),
                    "test": (
                        reserved(series, k)
                        if inner_fold is None
                        else fold_number(series, k) == inner_fold
                    ),
                    "k": logk,
                }
            )
        nt = sum(r["test"] for r in candidates)
        n = len(candidates) - nt
        meta.update(
            forward=F,
            forward_source=origin,
            discount=D,
            event_exposure=expo,
            eligible_train=n,
            eligible_test=nt,
            matched_futures_settlement=(forwards[series][0] if series in forwards else None),
        )
        if not candidates:
            meta["excluded"] = "aucun contrat admissible"
            continue
        panel.extend(candidates)
    if not panel and inner_fold is None:
        raise ValueError("aucune échéance exploitable ; vérifier le calendrier et les carnets")
    return panel, {
        "date": str(day),
        "trading_session": session,
        "asof": start.isoformat(),
        "raw_options_sha256": digest,
        "raw_futures_sha256": futdigest,
        "raw_records": len(data),
        "counts": dict(count),
        "series": audit,
    }
