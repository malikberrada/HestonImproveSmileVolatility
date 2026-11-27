"""Recalibrate the TXO models and compare them with Heston on the same contracts for both published dates."""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from Donnees import DATA, DATES, ROOT, verify_folder
from Verifier_contrats import check as verify_contracts


PUBLISHED = ROOT / "reference" / "rmse_par_contrat.csv"
MODELS = ("Heston", "EtenduEcheances", "A", "B")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["expiry"], row["series"], row["cp"], float(row["K"])


def indexed(rows):
    result = {key(r): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Contrat dupliqué")
    return result


def compare_date(day, market, fitted, data):
    stamp = day.replace("-", "")
    verify_contracts(fitted, data / f"{stamp}.csv.gz", futures=data / f"{stamp}_futures.csv.gz")
    rows = indexed(json.loads((fitted / "contrats.json").read_bytes()))
    ref = indexed(json.loads((ROOT / "reference_contrats" / stamp / "contrats.json").read_bytes()))
    if rows.keys() != ref.keys():
        raise ValueError(f"{day} : contrats différents de la référence")
    prices = {}
    for model in MODELS[:2]:
        table = indexed([r for r in read_csv(market / day / f"{model}_prices.csv") if r["test"] == "True"])
        if table.keys() != rows.keys():
            raise ValueError(f"{day} : contrats différents pour {model}")
        for k, line in table.items():
            if line["date"] != day or line["model"] != model or any(
                float(line[f]) != rows[k][f] for f in ("bid", "ask", "mid", "F", "D", "T")
            ):
                raise ValueError(f"{model} : cotation ou géométrie différente pour {k}")
        prices[model] = {k: float(row["price"]) for k, row in table.items()}
    for model, field in (("A", "price_a"), ("B", "price_b")):
        prices[model] = {k: r[field] for k, r in rows.items()}
        for k, price in prices[model].items():
            if not math.isclose(price, ref[k][field], rel_tol=0, abs_tol=2e-5):
                raise ValueError(f"{day} : écart supérieur à 0,00002 point, {model}, {k}")
    for k, row in rows.items():
        if any(row[f] != ref[k][f] for f in ("verdict", "robust", "closer_robust", "closer_archives")):
            raise ValueError(f"{day} : conclusion différente sur les demi-vies pour {k}")
    result = []
    for expiry in ["Toutes", *sorted({k[0] for k in rows})]:
        keys = [k for k in rows if expiry == "Toutes" or k[0] == expiry]
        summary = {"date": day, "echeance": expiry, "n": str(len(keys))}
        for model, predicted in prices.items():
            squared = [(predicted[k] - rows[k]["mid"]) ** 2 for k in keys]
            summary[f"rmse_{model}"] = f"{math.sqrt(math.fsum(squared) / len(keys)):.2f}"
            summary[f"dans_fourchette_{model}"] = str(sum(rows[k]["bid"] <= predicted[k] <= rows[k]["ask"] for k in keys))
        result.append(summary)
    return result


def audit(market, contracts, data):
    observed = []
    for date in DATES:
        observed.extend(compare_date(date, market, contracts / date.replace("-", ""), data))
    expected = read_csv(PUBLISHED)
    if len(expected) != len(observed):
        raise ValueError("Le tableau publié présente un nombre de lignes différent")
    for row, target in zip(observed, expected, strict=True):
        if row != target:
            raise ValueError(f"{row['date']}, {row['echeance']} : obtenu {row} ; publié {target}")
        if row["echeance"] == "Toutes":
            print(f"{row['date']} | n={row['n']} | RMSE Heston {row['rmse_Heston']} | "
                  f"EtenduEcheances {row['rmse_EtenduEcheances']} | A {row['rmse_A']} | B {row['rmse_B']}")
    print("82 contrats vérifiés | RMSE au centième, couvertures et verdicts conformes.")
    return observed


def fit(args, data, output):
    output.mkdir(parents=True, exist_ok=False)
    common = ["--backend", args.backend, "--threads", str(args.threads),
              "--calendar", str(data / "expiries.csv"), "--events", str(data / "events.csv")]
    if args.arch is not None:
        common.extend(["--arch", str(args.arch)])
    launcher = [sys.executable, str(ROOT / "Lancer.py")]
    market = output / "market"
    panels = []
    for date in DATES:
        stamp = date.replace("-", "")
        panels.append(["--snapshot", str(data / f"{stamp}.csv.gz"),
                       "--futures", str(data / f"{stamp}_futures.csv.gz")])
    subprocess.run([*launcher, "run", *common, "--objective", "market",
                    *panels[0], *panels[1], "--out", str(market)], cwd=ROOT, check=True)
    for date, panel in zip(DATES, panels, strict=True):
        subprocess.run([*launcher, "par-contrat", *common, *panel, "--vitesses", "104.8", "120",
                        "--out", str(output / date.replace("-", ""))], cwd=ROOT, check=True)
    observed = audit(market, output, data)
    with (output / "rmse_par_contrat.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observed[0]))
        writer.writeheader()
        writer.writerows(observed)
    print(output / "rmse_par_contrat.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verifier", help="verify the reference results or a completed recalibration")
    verify.add_argument("--calcul", type=Path, help="output directory created by 'recalibrer'")
    compute = commands.add_parser("recalibrer", help="refit Heston and the alternative models, then verify their results")
    compute.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    compute.add_argument("--arch", type=int, help="minimum CUDA compute capability, e.g. 86")
    compute.add_argument("--threads", type=int, default=2)
    compute.add_argument("--out", type=Path, help="new output directory (defaults to a timestamped name)")
    for p in (verify, compute):
        p.add_argument("--donnees", type=Path, default=DATA, help="directory containing the four snapshots and two calendars")
    args = parser.parse_args()
    data = args.donnees.resolve()
    for message in verify_folder(data):
        print(message, flush=True)
    if args.command == "recalibrer":
        if args.threads < 1 or (args.arch is not None and args.backend != "cuda"):
            parser.error("--threads must be positive and --arch applies only to the cuda backend")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = args.out or ROOT / "runs" / f"reproduction_{timestamp}"
        fit(args, data, output.resolve())
    elif args.calcul:
        audit(args.calcul / "market", args.calcul, data)
    else:
        audit(ROOT / "reference" / "market", ROOT / "reference_contrats", data)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Échec de la reproduction : {error}")
