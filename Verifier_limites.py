"""Verify prices, the skew limit and the forward variance intervals from a replay of the distributed results."""

import argparse
import csv
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

from Verifier_optimisation import key, rmse, slope

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_interval(book, interval):
    r = Fraction(interval["slow_multiplier"])
    corners = list(product(*[(Fraction(str(w["bid"])), Fraction(str(w["ask"]))) for w in book["windows"]]))
    # Enumerating the 16 vertices is an independent check of the affine sign elimination.
    def admissible(q):
        if not 0 < q < r:
            return False
        def value(z):
            return z[3] - (1+r+q)*z[2] + (r+(1+r)*q)*z[1] - r*q*z[0]
        values = list(map(value,corners))
        return min(values) <= 0 <= max(values)
    # All possible changes occur at zeros of a vertex, so checking intervals proves set equality.
    roots = {Fraction(0),r}
    for z in corners:
        intercept = z[3]-(1+r)*z[2]+r*z[1]
        gradient = -z[2]+(1+r)*z[1]-r*z[0]
        if gradient and 0 < -intercept/gradient < r:
            roots.add(-intercept/gradient)
    if interval["status"] != "empty":
        lo,hi = map(Fraction,interval["q_exact"])
        roots.update((lo,hi))
    cuts = sorted(roots)
    for q in [*cuts,*[(a+b)/2 for a,b in zip(cuts,cuts[1:])]]:
        if interval["status"] == "empty":
            claimed = False
        else:
            claimed = (lo < q or (q == lo and not interval["q_open"][0])) and (
                q < hi or (q == hi and not interval["q_open"][1]))
        require(claimed == admissible(q), "intervalle de persistance différent du calcul par sommets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    run = args.run
    d = read(run/"diagnostic_limites.json")
    fit = read(run/"results.json")
    day, = fit["dates"]
    ref = read(ROOT/"Temoins_optimisation.json")[day+"/"+d["session"]]
    folder = run/day
    audit = read(folder/"data_audit.json")
    for f in ("raw_options_sha256","raw_futures_sha256","asof"):
        require(audit[f] == ref[f],f"capture différente pour {f}")
    for f in ("events_sha256","calendar_sha256"):
        require(fit[f] == ref[f],f"calendrier différent pour {f}")
    with (folder/"EtenduLimite_prices.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    current = {key(v):v for v in rows}
    require(len(rows)==len(current)==len(ref["contracts"]),"nombre de contrats")
    deltas = []
    for record in ref["contracts"]:
        row = current[key(record)]
        require(row["test"] == record["test"] and float(row["mid"])==record["mid"],"réservation ou mid différent")
        delta = abs(float(row["price"])-record["price"])
        require(delta <= .01,"prix individuel différent de plus d’un centième")
        deltas.append(delta)
    test = [r for r in rows if r["test"]=="True"]
    for name, value in ref["rmse"].items():
        subset = test if name == "all" else [r for r in test if r["expiry"]==name]
        require(round(rmse(subset),2)==round(value,2),f"RMSE différente sur {name}")
    for series,expected in ref["skew"]["test"].items():
        n,observed = slope([r for r in test if r["series"]==series])
        require(n == expected["n"] and abs(expected["value"]-observed)<.001,"skew différent")
    for s,check in ((d["limit"],d["numerical_limit"]),(d["alternative_limit"],d["alternative_numerical_limit"])):
        coefficient = -math.sqrt(2*math.pi)*s["d"]/s["T0"]**s["H"]
        require(math.isclose(s["limit"],coefficient,rel_tol=1e-12,abs_tol=1e-12),"coefficient")
        last = check[-1]
        require(abs(last["scaled_skew_from_prices"]-coefficient)<.002*max(1,abs(coefficient)),"limite numérique")
    require(d["same_quote_price_max_delta_between_exponents"]<1e-8,"prix différents entre les deux exposants")
    for trial in d["synthetic_experiments"]:
        check_interval(trial["book"],trial["interval"])
    if "external_interval" in d:
        book = read(folder/"observations_fournies.json")
        check_interval(book,d["external_interval"])
        witness = d.get("physical_forward_witness")
        if witness:
            for w, z in zip(book["windows"],witness["predicted_window_rates"]):
                require(float(w["bid"])-2e-11 <= z <= float(w["ask"])+2e-11,"témoin hors des fourchettes")
    print(f"{day} {d['session']} | {len(rows)} prix, {len(test)} réservés | écart max {max(deltas):.7g} point")
    print("RMSE par échéance, skew, limites et intervalles vérifiés.")


if __name__ == "__main__":
    main()
