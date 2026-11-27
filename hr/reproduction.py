"""Reprice a saved fit and audit direct TXO calibrations on 2026-11-24."""

import csv
import hashlib
import json
import math

from .progress import atomic_json
from .market import ROOT

DAY = "2026-11-24"
MODELS = (
    "Heston", "DeuxFacteurs", "Etendu", "EtenduReg", "EtenduEcheances",
    "EtenduHorloges", "EtenduCotations", "HestonReglements",
)
CORE = MODELS[:4]
REFERENCE = ROOT / "reference" / "market"
PRICE_TOL = 1e-7  # Index points, absolute, for each individual price.
CASE_DIGEST = "0f0ab4b0e1a694bba9c3f0c3ceab2727d1616153f7f7a69e526a38cdfa905ddd"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reference_inputs():
    # Covers all inputs read from the frozen fit and all expected option prices.
    names = ["results.json", f"{DAY}/data_audit.json"]
    names += [f"{DAY}/{m}_identification.json" for m in CORE]
    names += [f"{DAY}/{m}_prices.csv" for m in MODELS]
    digest = hashlib.sha256()
    for name in names:
        data = (REFERENCE / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
    if digest.hexdigest() != CASE_DIGEST:
        raise ValueError("La référence du 24 novembre diffère de celle du projet distribué.")
    return load(REFERENCE / "results.json"), load(REFERENCE / DAY / "data_audit.json")


def inputs_match(reference, reference_audit, obtained, audit):
    for field in ("calendar_sha256", "events_sha256"):
        if obtained[field] != reference[field]:
            raise ValueError(f"Entrée différente de la référence : {field}")
    for field in ("date", "raw_options_sha256", "raw_futures_sha256", "trading_session", "asof"):
        if audit[field] != reference_audit[field]:
            raise ValueError(f"Capture différente de la référence : {field}")


def witness_parameters(fit, diagnostic, names):
    # Same local objective cut and same witnesses as in run.analyze.
    import numpy as np

    parameters = [[fit["parameters"][key] for key in names]]
    candidates = list(fit["multistart"])
    for profile in diagnostic["profiles"].values():
        candidates.extend(profile["grid"])
    for candidate in candidates:
        if candidate["objective"] <= 1.05 * fit["objective"] + 1e-12:
            parameters.append([candidate["parameters"][key] for key in names])
    return np.unique(parameters, axis=0)


def replay(args, engine, out, progress):
    """Rebuild the panel from the raw files. Only the fitted parameters and curves are frozen."""
    import numpy as np
    from .by_expiry import price_variant
    from .checks import check_engine
    from .market import load_events, make_panel, official_expiries
    from .native import NAMES, Pricer
    from .report import score_panel, shape_checks, summarize, table

    reference, ref_audit = reference_inputs()
    cfg = reference["configuration"]
    data = ROOT / "data"
    options = args.snapshot or data / "20261124.csv.gz"
    futures = args.futures or options.with_name(options.name.split(".")[0] + "_futures.csv.gz")
    calendar, events = data / "expiries.csv", data / "events.csv"
    order = max(32, cfg["order"])
    report = {
        "configuration": {
            "cmd": "replay", "backend": args.backend, "threads": args.threads, "arch": args.arch,
            "snapshot": [str(options)], "futures": [str(futures)],
            "events": "data/events.csv", "calendar": "data/expiries.csv",
            **{k: cfg[k] for k in ("order", "rate", "window_days", "jump_share", "session", "objective")},
        },
        "calibration_source": "reference/market/results.json",
        "optimization_performed": False,
        "hardware_cuda": engine.devices()[1],
        "calendar_sha256": hashlib.sha256(calendar.read_bytes()).hexdigest(),
        "events_sha256": hashlib.sha256(events.read_bytes()).hexdigest(),
    }
    panel, audit = make_panel(
        options, futures, official_expiries(calendar), load_events(events),
        cfg["rate"], cfg["window_days"], cfg["jump_share"], progress, session=cfg["session"],
    )
    inputs_match(reference, ref_audit, report, audit)
    atomic_json(out / "tests.json", check_engine(engine, args.backend, args.threads, progress))
    dest = out / DAY
    dest.mkdir()
    atomic_json(dest / "data_audit.json", audit)
    table(dest / "contracts.csv", panel)
    fits = reference["dates"][DAY]["models"]
    n_test = sum(bool(r["test"]) for r in panel)
    day = {"train": len(panel) - n_test, "test": n_test, "models": {}}
    report["dates"] = {DAY: day}
    summary = []
    progress.stage("Revalorisation avec les paramètres de référence", len(MODELS), engine.devices()[1])
    with Pricer(engine, args.backend, args.threads, panel, order=order, dense=True) as pr:
        for idx, name in enumerate(MODELS, 1):
            fit = fits[name]
            physical = np.array([fit["parameters"][k] for k in NAMES])
            prices = pr.price(physical)[0]
            if "expiry_variant" in fit:
                prices = price_variant(engine, args.backend, args.threads, panel, physical,
                                       fit["expiry_variant"], order, True, prices)
            rows = score_panel(panel, prices, name)
            scores = summarize(rows)
            shape = shape_checks(rows)
            if any(shape.values()):
                raise ValueError(f"Contrôle de forme en échec pour {name} : {shape}")
            if name in CORE:
                diagnostic = load(REFERENCE / DAY / (name + "_identification.json"))
                bands = pr.price(witness_parameters(fit, diagnostic, NAMES))
                for row, low, high in zip(rows, bands.min(axis=0), bands.max(axis=0), strict=True):
                    row.update(sample_price_min=float(low), sample_price_max=float(high))
            payload = {"parameters": fit["parameters"], "metrics": scores, "strike_arbitrage_checks": shape}
            if "expiry_variant" in fit:
                payload["expiry_variant"] = fit["expiry_variant"]
            day["models"][name] = payload
            table(dest / (name + "_prices.csv"), rows)
            for split, buckets in scores.items():
                summary.append(dict(date=DAY, model=name, split=split, **buckets["all"]))
            progress.tick(idx, name, force=True)
    held_series = {r["series"] for r in panel if r["test"]}
    held = {m: day["models"][m]["metrics"]["test"] for m in ("Heston", "EtenduEcheances")}
    day["expiry_wins_vs_heston"] = {
        "won": sum(held["EtenduEcheances"][s]["rmse_points"] < held["Heston"][s]["rmse_points"]
                   for s in held_series), "evaluated": len(held_series),
    }
    table(out / "metrics.csv", summary)
    atomic_json(out / "results.json", report)
    return verify_run(out, out, progress)


def read_quotes(path):
    quotes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["date"], r["expiry"], r["series"], float(r["K"]), r["cp"])
            if key in quotes or r["test"] not in ("True", "False"):
                raise ValueError(f"Contrat dupliqué ou partition invalide dans {path}")
            quotes[key] = r
    if not quotes:
        raise ValueError(f"Table de prix vide : {path}")
    return quotes


def inspect_prices(expected_file, actual_file):
    expected, actual = read_quotes(expected_file), read_quotes(actual_file)
    if expected.keys() != actual.keys():
        raise ValueError(f"Contrats différents pour {actual_file.name}")
    max_price = max_band = 0.0
    buckets = {}
    book_fields = ("bid", "ask", "mid", "volume", "F", "T", "D", "k", "scale", "exposure")
    for key in sorted(expected):
        e, a = expected[key], actual[key]
        if e["test"] != a["test"] or e["model"] != a["model"]:
            raise ValueError(f"Partition ou modèle différent pour {key}")
        if not all(math.isclose(float(e[c]), float(a[c]), rel_tol=2e-14, abs_tol=1e-13)
                   for c in book_fields):
            raise ValueError(f"Cotation ou géométrie différente pour {key}")
        price, ref = float(a["price"]), float(e["price"])
        if not (math.isfinite(price) and math.isfinite(ref)):
            raise ValueError(f"Prix non fini pour {key}")
        max_price = max(max_price, abs(price - ref))
        for field in ("sample_price_min", "sample_price_max"):
            if field in e:
                v, r = float(a[field]), float(e[field])
                if not (math.isfinite(v) and math.isfinite(r)):
                    raise ValueError(f"Enveloppe non finie pour {key}")
                max_band = max(max_band, abs(v - r))
        split = "test" if a["test"] == "True" else "train"
        mid = (float(a["bid"]) + float(a["ask"])) / 2
        if mid != float(a["mid"]):
            raise ValueError(f"Milieu du carnet incohérent pour {key}")
        for group in ("all", a["expiry"]):
            pair = buckets.setdefault(split, {}).setdefault(group, ([], []))
            pair[0].append((price - mid)**2)
            pair[1].append((ref - mid)**2)
    scores = {}
    for split, groups in buckets.items():
        scores[split] = {}
        for group, (prices, refs) in groups.items():
            n = len(prices)
            result = math.sqrt(math.fsum(prices) / n)
            original = math.sqrt(math.fsum(refs) / n)
            scores[split][group] = {"n": n, "obtained": result, "reference": original,
                                    "same_two_decimals": f"{result:.2f}" == f"{original:.2f}"}
    actual_bytes = actual_file.read_bytes()
    return {"contracts": len(expected), "max_abs_price_points": max_price, "max_abs_band_points": max_band,
            "price_csv_identical_bytes": expected_file.read_bytes() == actual_bytes,
            "price_csv_sha256": hashlib.sha256(actual_bytes).hexdigest(), "rmse": scores}


def verify_run(run, out, progress, level="prices"):
    reference, ref_audit = reference_inputs()
    actual = load(run / "results.json")
    inputs_match(reference, ref_audit, actual, load(run / DAY / "data_audit.json"))
    expected = reference["dates"][DAY]["models"]
    observed = actual["dates"][DAY]["models"]
    models = {}
    progress.stage("Comparaison avec les prix de référence", len(MODELS), DAY)
    for j, name in enumerate(MODELS, 1):
        key = name + "_prices.csv"
        row = inspect_prices(REFERENCE / DAY / key, run / DAY / key)
        fit, ref = observed[name], expected[name]
        for split in row["rmse"]:
            all_rows = row["rmse"][split]["all"]
            metric = fit["metrics"][split]["all"]
            if metric["n"] != all_rows["n"] or not math.isclose(
                    metric["rmse_points"], all_rows["obtained"], rel_tol=1e-13, abs_tol=1e-9):
                raise ValueError(f"RMSE des prix incompatible avec results.json pour {name} ({split})")
        row["parameters_identical"] = fit["parameters"] == ref["parameters"]
        variant, baseline = fit.get("expiry_variant", {}), ref.get("expiry_variant", {})
        row["curve_identical"] = variant.get("curve") == baseline.get("curve")
        row["selection_identical"] = all(variant.get(f) == baseline.get(f)
                                         for f in ("family", "penalty", "mark_weight"))
        models[name] = row
        progress.tick(j, name, force=True)
    heston = models["Heston"]["rmse"]["test"]
    extended = models["EtenduEcheances"]["rmse"]["test"]
    expiries = sorted(k for k in heston if k != "all")
    wins = sum(extended[k]["obtained"] < heston[k]["obtained"] for k in expiries)
    matched = all(row["same_two_decimals"] for m in models.values() for groups in m["rmse"].values()
                  for row in groups.values())
    # Four columns of the published table and the aggregate benchmark.
    paper_models = ("Heston", "EtenduReg", "EtenduHorloges", "EtenduEcheances")
    main_table = all(models[m]["rmse"]["test"][group]["same_two_decimals"]
                     for m in paper_models for group in ("all", *expiries))
    paper = []
    for group in (*expiries, "all"):
        h, m = heston[group], extended[group]
        gain = h["obtained"] - m["obtained"]
        gain_ref = h["reference"] - m["reference"]
        pct = 100 * gain / h["obtained"] if h["obtained"] else None
        pct_ref = 100 * gain_ref / h["reference"]
        decimals = 2 if group == "all" else 1
        same_pct = pct is not None and f"{pct:.{decimals}f}" == f"{pct_ref:.{decimals}f}"
        main_table = main_table and same_pct
        if group == "all":
            main_table = main_table and f"{gain:.2f}" == f"{gain_ref:.2f}"
        values = {m: models[m]["rmse"]["test"][group]["obtained"] for m in paper_models}
        paper.append({"expiry": group, "test_quotes": h["n"], **values,
                      "gain_points": gain, "reduction_pct": pct})
    with (out / "tableau_quatre_echeances.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=paper[0])
        writer.writeheader()
        writer.writerows(paper)
    max_price = max(v["max_abs_price_points"] for v in models.values())
    max_band = max(v["max_abs_band_points"] for v in models.values())
    strict = (main_table and matched and max(max_price, max_band) <= PRICE_TOL
              and all(v["selection_identical"] for v in models.values()) and wins == len(expiries) == 4)
    exact = all(v["price_csv_identical_bytes"] for v in models.values())
    params = all(v["parameters_identical"] and v["curve_identical"] for v in models.values())
    decisions = {"table": main_table and wins == len(expiries) == 4, "prices": strict,
                 "bytes": strict and exact and params}
    changed_settings = None
    if actual["configuration"]["cmd"] == "run":
        settings = ("rate", "window_days", "jump_share", "session", "objective", "market_regularization",
                    "skip_expiry", "starts", "max_nfev", "profile_grid", "profile_budget", "order", "seed")
        changed_settings = {k: {"obtained": actual["configuration"].get(k), "reference": reference["configuration"][k]}
                            for k in settings if actual["configuration"].get(k) != reference["configuration"][k]}
    report = {
        "verification_level": level, "verified": decisions[level],
        "calibration_setting_differences": changed_settings,
        "date": DAY, "mode": actual["configuration"]["cmd"], "backend": actual["configuration"]["backend"],
        "reference_sha256": CASE_DIGEST, "test_quotes": heston["all"]["n"],
        "expiries_won": wins, "expiries_evaluated": len(expiries),
        "paper_table_identical_at_two_decimals": main_table, "all_rmse_identical_at_two_decimals": matched,
        "max_abs_price_points": max_price, "max_abs_band_points": max_band,
        "absolute_tolerance_points": PRICE_TOL, "strict_price_reproduction": strict,
        "all_eight_price_csv_identical_bytes": exact,
        "all_parameters_and_curves_identical": params,
        "models": models,
    }
    atomic_json(out / "comparaison_reference.json", report)
    print("Échéance     N    Heston    EtenduEcheances   (RMSE en points)")
    for k in [*expiries, "all"]:
        print(f"{k:<10}  {extended[k]['n']:>2}   {heston[k]['obtained']:>8.2f}   {extended[k]['obtained']:>10.2f}")
    print(f"Échéances gagnées {wins}/{len(expiries)} | tableau au centième {main_table} | "
          f"écart max des prix {max_price:.3g} point | CSV identiques octet par octet {exact}", flush=True)
    if not decisions[level]:
        raise ValueError(f"Contrôle {level} en échec. Détails dans {out / 'comparaison_reference.json'}")
    return report
