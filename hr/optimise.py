"""Calibrate the reduced core and fit a short-maturity quote slope before scoring held-out strikes."""

import hashlib
from types import SimpleNamespace

import numpy as np

from .by_expiry import price_variant
from .calibration import Loss, specification
from .expiry_clock import settlement_rows
from .marginals import MarginalFit, interpolation
from .market import load_events, make_panel, official_expiries
from .native import NAMES, Pricer
from .progress import atomic_json
from .reduced_core import fit_reduced
from .report import score_panel, shape_checks, skews, summarize, table
from .reproduction import inputs_match, load
from .short_skew import fit_skew_surface

MODEL = "EtenduSkewReduit"


def marginal_settings(variants):
    # The central quote-only prior also works when inner folds have insufficient observations.
    return variants.get("marginals", {"penalty": 0.3, "mark_weight": 0.0})


def hybrid_information(pricer, physical, curve, train, active_names):
    """Measure quote sensitivity after allowing the interior marginal nodes to compensate."""
    spec = specification("Etendu", any(r["exposure"] > 0 for r in train))
    data = Loss(pricer, spec, "market")
    active = [spec.ids.index(NAMES.index(name)) for name in active_names]
    if not active:
        return {
            "coordinates": 0,
            "fixed_grid": [],
            "free_grid": [],
            "fixed_grid_spread_rank": 0,
            "free_grid_spread_rank": 0,
        }
    weight = curve["core_share"]
    j = weight * data.jacobian(spec.unit(physical), active, raw=True) / np.sqrt(len(train))
    times, strikes = np.array(curve["times"]), np.array(curve["strikes"])
    design = (
        interpolation(times, strikes, train).toarray().reshape(len(train), len(times), len(strikes))
    )
    design = design[:, :, 1:-1].reshape(len(train), -1)
    df = np.array([r["D"] * r["F"] for r in train])
    design *= ((1 - weight) * df / (100 * data.scale * np.sqrt(len(train))))[:, None]
    coefficients = np.linalg.lstsq(design, j, rcond=None)[0]
    residual = j - design @ coefficients
    fixed = np.linalg.svd(j, compute_uv=False)
    free = np.linalg.svd(residual, compute_uv=False)
    cutoff = max(1.0, 1e-4 * fixed[0])
    return {
        "coordinates": len(active),
        "fixed_grid": fixed.tolist(),
        "free_grid": free.tolist(),
        "common_cutoff": float(cutoff),
        "fixed_grid_spread_rank": int(sum(fixed >= cutoff)),
        "free_grid_spread_rank": int(sum(free >= cutoff)),
        "interpretation": "Sensibilité linéaire des prix hybrides sur le train. La grille libre relâche les contraintes de forme et les pénalités. Le rang obtenu est conservateur.",
    }


def calibrate(native, args, train, marks, baseline, marginal_choice, progress):
    physical, diagnostic = fit_reduced(native, args, train, baseline, progress)
    progress.stage(
        "Surface et pente courte", 2, "carnets d’apprentissage et règlements admissibles"
    )
    fitter = MarginalFit(native, args, train, marks, physical)
    initial_curve = fitter.fit(marginal_choice["penalty"], marginal_choice["mark_weight"])
    progress.tick(1, "projection convexe du noyau réduit")
    with Pricer(
        native, args.backend, args.threads, train, order=max(32, args.order), dense=True
    ) as pr:
        curve, slopes = fit_skew_surface(fitter, initial_curve, train, pr.price(physical)[0])
        diagnostic["hybrid_vanilla_information"] = hybrid_information(
            pr, physical, curve, train, diagnostic["active"]
        )
    progress.tick(2, "pentes ajustées")
    return physical, curve, slopes, diagnostic


def score_model(native, args, panel, name, physical, variant):
    order = max(32, args.order)
    prices = price_variant(
        native, args.backend, args.threads, panel, physical, variant, order, True
    )
    rows = score_panel(panel, prices, name)
    skew = {
        group: skews(subset)
        for group, subset in (
            ("all", rows),
            ("train", [r for r in rows if not r["test"]]),
            ("test", [r for r in rows if r["test"]]),
        )
    }
    return rows, summarize(rows), skew


def estimate_and_evaluate(args, native, source, panel, baseline, marginal_choice, dest, progress):
    train = [r for r in panel if not r["test"]]
    marks = settlement_rows(source, train, session=args.session)
    physical, curve, slopes, diagnostic = calibrate(
        native, args, train, marks, baseline["EtenduReg"], marginal_choice, progress
    )
    variant = {
        "family": "marginal",
        "curve": curve,
        "penalty": marginal_choice["penalty"],
        "mark_weight": marginal_choice["mark_weight"],
    }
    fitted = {
        "parameters": dict(zip(NAMES, physical.tolist())),
        "expiry_variant": variant,
        "short_skew_calibration": slopes,
        "structural_identification": diagnostic,
        "settlement_count": len(marks),
    }
    # Only here do benchmark models and evaluation quotes enter the calculation.
    progress.stage(
        "Évaluation des prix et des pentes", 3, "Heston, modèle antérieur, variante réduite"
    )
    comparison = {}
    for i, (name, model) in enumerate(
        (
            ("Heston", baseline["Heston"]),
            ("EtenduEcheances", baseline["EtenduEcheances"]),
            (MODEL, fitted),
        ),
        1,
    ):
        params = [model["parameters"][n] for n in NAMES]
        style = model.get("expiry_variant", {"family": "identity"})
        rows, metrics, skew = score_model(native, args, panel, name, params, style)
        comparison[name] = {"metrics": metrics, "skews": skew}
        if name == MODEL:
            shapes = shape_checks(rows)
            if any(shapes.values()):
                raise ValueError(f"contrôle de forme du modèle réduit : {shapes}")
            coarse = price_variant(
                native, args.backend, args.threads, panel, params, style, args.order
            )
            delta = np.abs(coarse - np.array([r["price"] for r in rows]))
            scaled = float(np.max(delta / np.array([r["scale"] for r in rows])))
            if scaled > 0.05:
                raise ValueError(f"quadrature insuffisante : {scaled:g} échelle de prix")
            fitted.update(
                metrics=metrics,
                atm_skews=skew["all"],
                skews_by_split=skew,
                strike_arbitrage_checks=shapes,
                grid_max_diff_scaled=scaled,
            )
            table(dest / (name + "_prices.csv"), rows)
        progress.tick(i, name)
    atomic_json(dest / "identification_skew.json", diagnostic)
    atomic_json(dest / "comparaison_skew.json", comparison)
    return fitted, comparison


def optimize_saved(args, native, out, progress):
    saved = load(args.base / "results.json")
    config = saved["configuration"]
    if config.get("objective") != "market" or config.get("market_regularization") != "price":
        raise ValueError(
            "--base doit contenir un calibrage run --objective market avec les modèles par échéance"
        )
    cal_hash = hashlib.sha256(args.calendar.read_bytes()).hexdigest()
    event_hash = hashlib.sha256(args.events.read_bytes()).hexdigest()
    session = config["session"]
    options = args.snapshot
    futures = args.futures
    if futures is None:
        sibling = options.with_name(options.name.split(".")[0][:8] + "_futures.csv.gz")
        futures = sibling if sibling.exists() else None
    panel, audit = make_panel(
        options,
        futures,
        official_expiries(args.calendar),
        load_events(args.events),
        config["rate"],
        config["window_days"],
        config["jump_share"],
        progress,
        session=session,
    )
    date = audit["date"]
    if date not in saved["dates"]:
        raise ValueError("cette date est absente du calibrage fourni")
    hashes = {"calendar_sha256": cal_hash, "events_sha256": event_hash}
    inputs_match(saved, load(args.base / date / "data_audit.json"), hashes, audit)
    models = saved["dates"][date]["models"]
    variants = load(args.base / date / "calibrage_echeances.json")["variants"]
    settings = SimpleNamespace(**{**config, "threads": args.threads, "backend": args.backend})
    choice = marginal_settings(variants)
    dest = out / date
    dest.mkdir()
    fit, comparison = estimate_and_evaluate(
        settings, native, options, panel, models, choice, dest, progress
    )
    atomic_json(dest / "data_audit.json", audit)
    table(dest / "contracts.csv", panel)
    n = sum(bool(r["test"]) for r in panel)
    report = dict(
        configuration={
            **config,
            "cmd": "optimise",
            "base": str(args.base),
            "backend": args.backend,
            "arch": args.arch,
            "threads": args.threads,
            "out": str(out),
            "events": str(args.events.resolve()),
            "calendar": str(args.calendar.resolve()),
            "snapshot": [str(options)],
            "futures": [str(futures)] if futures else None,
        },
        **hashes,
        hardware_cuda=native.devices()[1],
        dates={date: {"train": len(panel) - n, "test": n, "models": {MODEL: fit}}},
    )
    atomic_json(out / "results.json", report)
    rows = []
    for name, evidence in comparison.items():
        for bucket, cell in evidence["metrics"]["test"].items():
            rows.append(dict(date=date, model=name, bucket=bucket, **cell))
    table(out / "metrics.csv", rows)
    for name, cells in comparison.items():
        print(f"{name} | RMSE de test {cells['metrics']['test']['all']['rmse_points']:.4f} points")
    diag = fit["structural_identification"]
    print(
        f"{MODEL} | rang conditionnel à l’échelle de prix {diag['after']['rank_at_spread_scale']}/{len(diag['active'])}"
    )
