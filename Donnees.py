"""Download and verify the historical inputs for both TXO experiments using the Python standard library."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATES = ("2024-11-15", "2026-11-24")
CALENDARS = {
    "expiries.csv": "7c28792ce7aadff8b4f7498363c2d5864df7a76a451db2603e0be96a52384441",
    "events.csv": "d2c8fe371591daeda435fde55bd42e258a75eaa57f096c9de456646c9f8dab7d",
}


def manifests(dates):
    result = {}
    for date in dates:
        stem = date.replace("-", "")
        for suffix in ("", "_futures"):
            manifest = json.loads((DATA / f"{stem}{suffix}.csv.json").read_bytes())
            name = f"{stem}{suffix}.csv.gz"
            if (manifest["trading_date"], manifest["file"]) != (date, name):
                raise ValueError(f"Manifeste incohérent pour {name}")
            result[name] = manifest
    return result


def verify_capture(raw, manifest):
    digest = hashlib.sha256(raw).hexdigest()
    name = manifest["file"]
    if digest != manifest["sha256_uncompressed"]:
        raise ValueError(f"{name} : SHA-256 du CSV reçu {digest}, attendu {manifest['sha256_uncompressed']}")
    encoding = "cp950" if manifest["trading_date"] == "2024-11-15" else "utf-8-sig"
    reader = csv.DictReader(io.StringIO(raw.decode(encoding), newline=""))
    count = 0
    for row in reader:
        if row["日期"].strip() != manifest["trading_date"].replace("-", ""):
            raise ValueError(f"Date erronée dans {name}, ligne {reader.line_num}")
        count += 1
    if count != manifest["records"]:
        raise ValueError(f"{name} : {count} lignes, {manifest['records']} attendues")
    return f"{name} | {count} lignes | SHA-256 {digest}"


def validate(payload, specs):
    messages = [verify_capture(gzip.decompress(payload[name]), spec) for name, spec in specs.items()]
    for name, expected in CALENDARS.items():
        digest = hashlib.sha256(payload[name]).hexdigest()
        if digest != expected:
            raise ValueError(f"{name} : calendrier différent de celui utilisé dans le calibrage")
        messages.append(f"{name} | SHA-256 {digest}")
    return messages


def verify_folder(folder, dates=DATES):
    specs = manifests(dates)
    return validate({name: (folder / name).read_bytes() for name in (*specs, *CALENDARS)}, specs)


def git(directory, *args):
    proc = subprocess.run(["git", "-C", str(directory), *args], stdout=subprocess.PIPE, check=True)
    return proc.stdout


def from_repo(names, repository, revision):
    checkout = (ROOT / ".git").exists()
    if repository is None:
        if not checkout:
            raise ValueError("Depuis un ZIP, indiquer --depot URL_OU_BUNDLE, ou vérifier les captures incluses avec 'verifier'.")
        repository = git(ROOT, "remote", "get-url", "origin").decode().strip()
    local_path = ROOT / Path(repository).expanduser()
    if local_path.exists():
        repository = str(local_path.resolve())
    if not revision:
        revision = git(ROOT, "rev-parse", "HEAD").decode().strip() if checkout else "HEAD"
    if repository.startswith("-") or revision.startswith("-") or ":" in revision:
        raise ValueError("URL ou révision Git invalide")
    with tempfile.TemporaryDirectory(prefix="txo-git-") as tmp:
        # Fetch into an empty repository even when data/ already exists.
        git(tmp, "init", "--bare", "--quiet")
        git(tmp, "fetch", "--quiet", "--no-tags", "--update-shallow", repository, revision)
        commit = git(tmp, "rev-parse", "FETCH_HEAD^{commit}").decode().strip()
        print(f"Version téléchargée : {commit}")
        return {name: git(tmp, "show", f"{commit}:data/{name}") for name in names}


def fetch(request):
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                raw = response.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise ValueError("Réponse trop volumineuse pour une capture journalière")
            return raw
        except (HTTPException, OSError) as error:
            if isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def daily_format(raw, date, kind):
    """Convert an official dated Nov 2026 export to the open-data file layout."""
    options = kind == "opt"
    reader = csv.reader(io.StringIO(raw.decode("cp950"), newline=""))
    header = next(reader, [])
    last = "交易時段" if options else "價差對單式委託成交量"
    if not header or header[:3] != ["交易日期", "契約", "到期月份(週別)"] or last not in header:
        raise ValueError("TAIFEX : export historique CSV attendu")
    header = header[:header.index(last) + 1]
    if len(header) != (18 if options else 19) or header[9] != "成交量" or header[17] != "交易時段":
        raise ValueError("Schéma de l’export historique TAIFEX modifié")
    rename = {"交易日期": "日期", "收盤價": "最後成交價"}
    if options:
        rename["未沖銷契約數"] = "未沖銷契約量"
    else:
        rename.update({"契約": "契約代號", "成交量": "合計成交量"})
    records = []
    for fields in reader:
        if len(fields) < len(header) or fields[0] != date.replace("-", "/"):
            raise ValueError(f"TAIFEX : date ou largeur inattendue à la ligne {reader.line_num}")
        row = [value.strip() for value in fields[:len(header)]]
        row[0] = date.replace("-", "")
        if options:
            if "." in row[3]:
                row[3] = row[3].rstrip("0").rstrip(".")
            if row[9] == "0":
                # The open-data feed leaves the book and historical extrema empty here.
                row[12:16] = ["-"] * 4
        else:
            is_spread = "/" in row[2]
            if is_spread and row[9] == "0":
                continue
            if not is_spread and row[10] == "-" and row[17] == "盤後":
                row[10] = "NULL"
        records.append(row)
    if options:
        # Stable sort preserves strike, side and session order inside each series.
        records.sort(key=lambda r: (r[1], r[2][:6], len(r[2]) == 6, r[2]))
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow([rename.get(value, value) for value in header])
    writer.writerows(records)
    return output.getvalue().encode("utf-8-sig")


def from_provider(specs):
    payload = {}
    for name, spec in specs.items():
        headers = {"User-Agent": "HestonImproveSmileVolatility-replication/1.0"}
        if "archive_replay" in spec:
            url = spec["archive_replay"]
            raw = fetch(Request(url, headers=headers))
        else:
            date = spec["trading_date"]
            kind = "fut" if "_futures" in name else "opt"
            url = spec["historical_export"]
            headers["Referer"] = f"https://www.taifex.com.tw/cht/3/{kind}DailyMarketView"
            form = urlencode(dict(down_type="1", commodity_id="all", commodity_id2="",
                                  queryStartDate=date.replace("-", "/"), queryEndDate=date.replace("-", "/")))
            export = fetch(Request(url, data=form.encode("ascii"), headers=headers))
            print(f"{name} | export daté reçu | SHA-256 {hashlib.sha256(export).hexdigest()}", flush=True)
            raw = daily_format(export, date, kind)
        verify_capture(raw, spec)
        payload[name] = gzip.compress(raw, mtime=0)
        print(f"{name} | {url}")
    # These two tables were compiled from the official calendars.
    payload.update({name: (DATA / name).read_bytes() for name in CALENDARS})
    return payload


def download(folder, dates, source, repository=None, revision=None):
    specs = manifests(dates)
    payload = (from_repo((*specs, *CALENDARS), repository, revision)
               if source == "depot" else from_provider(specs))
    messages = validate(payload, specs)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for name, content in payload.items():
            (Path(temp) / name).write_bytes(content)
        for name in payload:
            os.replace(Path(temp) / name, folder / name)
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, summary in (
        ("telecharger", "Download and verify historical market data."),
        ("verifier", "Verify snapshots and calendars already on disk."),
    ):
        p = sub.add_parser(cmd, help=summary, description=summary)
        p.add_argument("--date", choices=DATES, action="append", help="trading date to include (repeatable, defaults to both dates)")
        p.add_argument("--dossier", type=Path, default=DATA, help="data directory (defaults to data/)")
        if cmd == "telecharger":
            p.add_argument("--source", choices=("depot", "fournisseur"), default="fournisseur",
                           help="fournisseur downloads from the historical providers (default), depot retrieves the same files from Git")
            p.add_argument("--depot", help="Git URL, local repository or Git bundle (defaults to origin)")
            p.add_argument("--revision", help="commit, branch or tag to fetch")
    args = parser.parse_args()
    dates = tuple(dict.fromkeys(args.date or DATES))
    if args.command == "verifier":
        result = verify_folder(args.dossier, dates)
    else:
        if args.source == "fournisseur" and (args.depot or args.revision):
            parser.error("--depot and --revision apply only to --source depot")
        result = download(args.dossier, dates, args.source, args.depot, args.revision)
    print("\n".join(result))


if __name__ == "__main__":
    try:
        main()
    except (HTTPException, OSError, EOFError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Échec du contrôle des données : {error}")
