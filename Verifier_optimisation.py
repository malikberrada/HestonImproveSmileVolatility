"""Verify a recalibration from its contract-level prices using the Python standard library."""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "EtenduSkewReduit"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row):
    return row["series"], row["expiry"], float(row["K"]), row["cp"]


def rmse(rows):
    return math.sqrt(
        math.fsum((float(r["price"]) - float(r["mid"])) ** 2 for r in rows) / len(rows)
    )


def slope(rows):
    rows = [r for r in rows if abs(float(r["k"])) <= 0.025 and r["iv_mid"] and r["iv_model"]]
    k = [float(r["k"]) for r in rows]
    if len(rows) < 4 or not min(k) < 0 < max(k):
        return None
    mean = math.fsum(k) / len(k)
    weights = [v - mean for v in k]
    denom = math.fsum(v * v for v in weights)
    return len(k), math.fsum(v * float(r["iv_model"]) for v, r in zip(weights, rows)) / denom


def check(run, date, evidence, expected):
    audit = load(run / date / "data_audit.json")
    case = expected[date + "/" + audit["trading_session"]]
    for name in ("raw_options_sha256", "raw_futures_sha256", "asof"):
        if case[name] != audit[name]:
            raise ValueError(f"entrée différente pour {name}")
    for name in ("calendar_sha256", "events_sha256"):
        if evidence[name] != case[name]:
            raise ValueError(f"calendrier différent pour {name}")
    with (run / date / (MODEL + "_prices.csv")).open(encoding="utf-8-sig", newline="") as f:
        actual = list(csv.DictReader(f))
    indexed = {key(r): r for r in actual}
    if len(actual) != len(indexed) or set(indexed) != {key(r) for r in case["contracts"]}:
        raise ValueError("contrats différents")
    deltas = []
    for ref in case["contracts"]:
        result = indexed[key(ref)]
        if result["test"] != ref["test"] or float(result["mid"]) != ref["mid"]:
            raise ValueError(f"réservation ou milieu différent à {key(ref)}")
        delta = abs(float(result["price"]) - ref["price"])
        if not math.isfinite(delta):
            raise ValueError(f"prix non fini à {key(ref)}")
        deltas.append(delta)
    holdout = [r for r in actual if r["test"] == "True"]
    groups = {"all": holdout}
    for expiry in sorted({r["expiry"] for r in holdout}):
        groups[expiry] = [r for r in holdout if r["expiry"] == expiry]
    same_rmse = set(groups) == set(case["rmse"]) and all(
        f"{rmse(rows):.2f}" == f"{case['rmse'][tag]:.2f}" for tag, rows in groups.items()
    )
    skew_deltas = []
    for sample, rows in (("all", actual), ("test", holdout)):
        observed = {}
        for series in {r["series"] for r in rows if float(r["T"]) * 365 <= 7}:
            cell = slope([r for r in rows if r["series"] == series])
            if cell is not None:
                observed[series] = cell
        if set(observed) != set(case["skew"][sample]):
            raise ValueError(f"séries différentes pour le skew {sample}")
        for series, (n, observed_slope) in observed.items():
            ref = case["skew"][sample][series]
            if n != ref["n"] or not math.isfinite(observed_slope):
                raise ValueError("effectif ou pente invalide")
            skew_deltas.append(abs(observed_slope - ref["value"]))
    fit = evidence["dates"][date]["models"][MODEL]
    diag = fit["structural_identification"]
    ranks = [
        diag["before"]["rank_at_spread_scale"],
        diag["after"]["rank_at_spread_scale"],
        diag["hybrid_vanilla_information"]["free_grid_spread_rank"],
    ]
    same_structure = ranks == case["spread_ranks"] and diag["active"] == case["active"]
    shape = not any(fit["strike_arbitrage_checks"].values())
    ok = (
        max(deltas) <= 0.01
        and max(skew_deltas, default=0) <= 0.001
        and same_rmse
        and same_structure
        and shape
    )
    print(
        f"{date} {audit['trading_session']} | {len(holdout)} prix de test | "
        f"RMSE au centième {same_rmse} | écart max prix {max(deltas):.6g} point | "
        f"écart max pente {max(skew_deltas, default=0):.6g} | structure {same_structure} | forme {shape}"
    )
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing results.json")
    args = parser.parse_args()
    evidence = load(args.run / "results.json")
    cases = load(ROOT / "Temoins_optimisation.json")
    checked = [check(args.run, date, evidence, cases) for date in evidence["dates"]]
    if not checked or not all(checked):
        raise SystemExit("Comparaison hors tolérance.")
    print("Reproduction numérique vérifiée.")


if __name__ == "__main__":
    main()
