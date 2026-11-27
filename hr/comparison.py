"""Recompute the point RMSE from paired, held-out option books."""

import csv
import hashlib
import json
import math
from pathlib import Path


def held_out_prices(path):
    # Use the whole book and its pricing inputs as the key to catch data/forward drift.
    fields = (
        "date",
        "expiry",
        "series",
        "K",
        "cp",
        "bid",
        "ask",
        "F",
        "D",
        "T",
        "exposure",
        "scale",
    )
    out = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["test"] != "True":
                continue
            key = tuple(row[field] for field in fields)
            if key in out:
                raise ValueError(f"cotation de test dupliquée dans {path.name} : {key[:5]}")
            mid = (float(row["bid"]) + float(row["ask"])) / 2
            predicted = float(row["price"])
            if mid != float(row["mid"]) or not math.isfinite(predicted):
                raise ValueError(f"prix ou milieu invalide dans {path.name} : {key[:5]}")
            out[key] = (predicted - mid) ** 2
    if not out:
        raise ValueError(f"aucune observation de test dans {path}")
    return out


def paired_rmse(books, keys):
    n = len(keys)
    rmse = {
        model: math.sqrt(math.fsum(errors[k] for k in keys) / n) for model, errors in books.items()
    }
    return {"n": n, "rmse_points": rmse}


def compare_reference(root, progress):
    folder = root / "market"
    model_fits = json.loads((folder / "results.json").read_text(encoding="utf-8"))["dates"]
    locked_path = folder / "selection_figee.json"
    locked = (
        json.loads(locked_path.read_text(encoding="utf-8"))["dates"] if locked_path.exists() else {}
    )
    result = {}
    progress.stage(
        "Comparaison sur les mêmes cotations réservées", len(model_fits), "RMSE en points"
    )
    for i, (day, bundle) in enumerate(model_fits.items(), 1):
        books = {
            model: held_out_prices(folder / day / (model + "_prices.csv"))
            for model in ("Heston", "EtenduReg")
        }
        newer = ("EtenduEcheances", "EtenduHorloges", "EtenduCotations", "HestonReglements")
        for name in newer:
            if name in bundle["models"]:
                books[name] = held_out_prices(folder / day / (name + "_prices.csv"))
        legacy_path = root / "market_legacy" / day / "EtenduReg_prices.csv"
        if legacy_path.exists():
            books["EtenduReg_legacy"] = held_out_prices(legacy_path)
        common = books["Heston"].keys()
        if any(errors.keys() != common for errors in books.values()):
            raise ValueError(
                f"les modèles emploient des cotations ou des forwards différents pour {day}"
            )
        keys = sorted(common)
        all_quotes = paired_rmse(books, keys)
        fits = bundle["models"]
        if all_quotes["n"] != bundle["test"]:
            raise ValueError(f"effectif de validation incohérent pour {day}")
        for model in (k for k in books if k in fits):
            expected = fits[model]["metrics"]["test"]["all"]["rmse_points"]
            if not math.isclose(
                all_quotes["rmse_points"][model], expected, rel_tol=1e-12, abs_tol=1e-10
            ):
                raise ValueError(f"RMSE en points incohérente pour {day} {model}")
        stats = all_quotes["rmse_points"]
        gain = stats["Heston"] - stats["EtenduReg"]
        exp = sorted({k[1] for k in keys})
        row = {
            "all": all_quotes,
            "gain_vs_heston_points": gain,
            "reduction_vs_heston_pct": 100 * gain / stats["Heston"] if stats["Heston"] else None,
            "books_and_forwards_sha256": hashlib.sha256(
                json.dumps(keys, separators=(",", ":")).encode()
            ).hexdigest(),
            "per_expiry": {e: paired_rmse(books, [k for k in keys if k[1] == e]) for e in exp},
            "excluding_one_expiry": {
                e: paired_rmse(books, [k for k in keys if k[1] != e]) for e in exp if len(exp) > 1
            },
        }
        if day in locked:
            fit = fits["EtenduReg"]
            lock = locked[day]
            params = fit["parameters"]
            if (
                params.keys() != lock["parameters"].keys()
                or not all(
                    math.isclose(v, lock["parameters"][k], rel_tol=1e-9, abs_tol=2e-10)
                    for k, v in params.items()
                )
                or (
                    fit["regularization"]["lambda_selected"],
                    fit["regularization"]["price_weight_selected"],
                )
                != (lock["lambda"], lock["gamma"])
            ):
                raise ValueError(f"écart avec le calibrage figé sur les carnets masqués de {day}")
            row["matches_fit_with_masked_outer_books"] = True
        if "EtenduEcheances" in books:
            pairs = {
                name: sum(
                    bucket["rmse_points"][name] < bucket["rmse_points"]["Heston"]
                    for bucket in row["per_expiry"].values()
                )
                for name in newer
                if name in books
            }
            row.update(
                expiry_wins_vs_heston=pairs,
                number_of_expiries=len(exp),
                expiry_model_reduction_vs_heston_pct=100
                * (1 - stats["EtenduEcheances"] / stats["Heston"])
                if stats["Heston"]
                else None,
            )
            evidence = folder / "selection_echeances.json"
            if evidence.is_file():
                locked_fit = json.loads(evidence.read_text(encoding="utf-8"))["dates"].get(day)
                if locked_fit:
                    import numpy as np
                    from .native import NAMES

                    release = fits["EtenduEcheances"]
                    expected = locked_fit["variants"]["primary"]
                    actual = release["expiry_variant"]
                    if (
                        actual["family"] != expected["family"]
                        or actual.get("penalty") != expected.get("penalty")
                        or actual.get("mark_weight") != expected.get("mark_weight")
                    ):
                        raise ValueError(
                            "variante sélectionnée incompatible avec la sélection figée"
                        )
                    np.testing.assert_allclose(
                        [release["parameters"][k] for k in NAMES],
                        locked_fit["core_parameters"],
                        atol=1e-9,
                        rtol=1e-9,
                    )
                    for field in ("times", "rates", "strikes", "core_share", "time_value"):
                        if field in expected["curve"]:
                            np.testing.assert_allclose(
                                actual["curve"][field],
                                expected["curve"][field],
                                atol=1e-8,
                                rtol=1e-8,
                            )
                    row["matches_locked_expiry_model"] = True
        if "EtenduEcheances" in stats:
            gain = stats["Heston"] - stats["EtenduEcheances"]
        result[day] = row
        progress.tick(i, f"{day} | {len(keys)} contrats appariés | gain {gain:.2f} points")
    return result
