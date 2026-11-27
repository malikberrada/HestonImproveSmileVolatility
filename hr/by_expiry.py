"""Select one surface for the whole trading date using per-expiry training folds."""

import numpy as np

from .calibration import Loss, fit, specification
from .expiry_clock import (
    OPTIONS,
    ClockFit,
    clock_prices,
    clock_validation,
    group_folds,
    score_candidates,
    settlement_rows,
)
from .marginals import S_OPTIONS, MarginalFit, surface_prices
from .market import make_panel
from .native import Pricer
from .progress import Silent


def score_marginals(args, native, source, cal, events, train, audit, folds, progress, label):
    assignment, _ = group_folds(source[0], train, audit)
    output = []
    for fold in folds:
        j = fold["fold"]
        panel, _ = make_panel(
            *source,
            cal,
            events,
            args.rate,
            args.window_days,
            args.jump_share,
            Silent(),
            session=getattr(args, "session", "regular"),
            inner_fold=j,
            fold_map=assignment,
        )
        tr = [r for r in panel if not r["test"]]
        val = [r for r in panel if r["test"]]
        marks = settlement_rows(
            source[0], tr, assignment, j, session=getattr(args, "session", "regular")
        )
        phys = np.asarray(fold["physical"])
        model = MarginalFit(native, args, tr, marks, phys)
        with Pricer(native, args.backend, args.threads, val, order=args.order) as engine:
            base = engine.price(phys)[0]
        predictions = []
        progress.stage(
            f"{label} | projection convexe pli {j + 1}/3",
            len(S_OPTIONS),
            "strikes du pli exclus des règlements",
        )
        for i, candidate in enumerate(S_OPTIONS, 1):
            surface = model.fit(*candidate)
            predictions.append(surface_prices(val, base, surface))
            progress.tick(i, f"pénalité={candidate[0]:g} poids des règlements={candidate[1]:g}")
        error = np.vstack(predictions) - np.array([r["mid"] for r in val])
        cells = {}
        for series, data in fold["by_series"].items():
            ix = np.array([r["series"] == series for r in val])
            cells[series] = dict(
                n=data["n"],
                heston_sse=data["heston_sse"],
                candidate_sse=np.sum(error[:, ix] ** 2, axis=1).tolist(),
            )
        output.append(dict(fold=j, by_series=cells))
    return output


class EnrichedHestonLoss(Loss):
    def __init__(self, engine, train, marks, mark_weight):
        super().__init__(engine, specification("Heston", False), "points")
        total = len(train) + len(marks)
        times = sorted({r["T"] for r in train})
        weights = np.zeros(total)
        for t in times:
            it = np.array([i for i, r in enumerate(train) if r["T"] == t], dtype=int)
            im = np.array([i + len(train) for i, r in enumerate(marks) if r["T"] == t], dtype=int)
            spread = np.array([train[i]["scale"] for i in it])
            med = float(np.median(spread))
            scale = max(med, 0.00025 * train[it[0]]["F"])
            w = 1 / (spread + med)
            weights[it] = np.sqrt(min(1, len(it) / 6) * w / w.sum()) / scale
            if len(im):
                weights[im] = np.sqrt(mark_weight / len(im)) / scale
        self.root_weights = weights * np.sqrt(total / len(times))

    def residuals(self, unit):
        return super().residuals(unit) * self.root_weights


def enriched_heston(args, native, train, marks, weight, warm, progress, label):
    # Settlement rows use the same scales and weighting rule as the selected procedure.
    rows = train + [dict(r, scale=1.0) for r in marks]
    with Pricer(native, args.backend, args.threads, rows, order=args.order) as pr:
        loss = EnrichedHestonLoss(pr, train, marks, weight)
        u, _, _ = fit(
            loss,
            args.starts,
            args.max_nfev,
            args.seed,
            progress,
            label + " | Heston mêmes informations",
            loss.spec.unit(warm),
        )
        return loss.spec.pack(u)[0]


def determine_fit(args, native, source, train, audit, physical, heston, foldsets, progress, label):
    marks = settlement_rows(source[0], train, session=getattr(args, "session", "regular"))
    candidates = []
    summary = {}
    for family, folds, options in (
        ("clock", foldsets[0], OPTIONS),
        ("marginal", foldsets[1], S_OPTIONS),
    ):
        peak, avg = score_candidates(folds)
        summary[family] = dict(
            options=options, max_ratios=peak.tolist(), mean_ratios=avg.tolist(), folds=folds
        )
        candidates.extend(
            (float(peak[i]), float(avg[i]), family, i, *o) for i, o in enumerate(options)
        )
    winners = {
        k: min(v)
        for k, v in {
            "primary": candidates,
            "quotes_only": [v for v in candidates if v[-1] == 0],
            "affine_clocks": [v for v in candidates if v[2] == "clock"],
            "marginals": [v for v in candidates if v[2] == "marginal"],
        }.items()
    }
    variants = {}
    cache = {}
    with ClockFit(native, args, train, marks, physical) as clock_engine:
        marginal_engine = MarginalFit(native, args, train, marks, physical)
        for name, choice in winners.items():
            peak, avg, family, i, penalty, weight = choice
            progress.stage(
                f"{label} | estimation finale {name}",
                1,
                f"{family}, pénalité {penalty:g}, règlements {weight:g}",
            )
            if choice not in cache:
                curve = (
                    clock_engine.fit(penalty, weight, min(65, args.max_nfev))
                    if family == "clock"
                    else marginal_engine.fit(penalty, weight)
                )
                cache[choice] = dict(
                    family=family,
                    penalty=penalty,
                    mark_weight=weight,
                    max_inner_ratio=peak,
                    mean_inner_ratio=avg,
                    curve=curve,
                )
            variants[name] = cache[choice]
            progress.tick(1, name)
    hfit = enriched_heston(
        args, native, train, marks, variants["primary"]["mark_weight"], heston, progress, label
    )
    return dict(
        variants=variants,
        enriched_heston_parameters=hfit.tolist(),
        selection=summary,
        settlement_count=len(marks),
        settlements_per_series={
            s: sum(r["series"] == s for r in marks) for s in sorted({r["series"] for r in train})
        },
        rule="Minimize worst pooled within-expiry validation RMSE / Heston RMSE among expiries with at least three validation rows. Break ties by mean ratio; select once per date.",
    )


def fit_by_expiry(
    args, native, source, cal, events, train, audit, physical, heston, progress, label
):
    folds, pinned = clock_validation(
        args, native, source, cal, events, train, audit, progress, label
    )
    if not folds:
        return dict(
            variants={"primary": {"family": "identity", "curve": None}},
            status="insufficient_inner_data",
            pinned_forwards=pinned,
        )
    marg = score_marginals(args, native, source, cal, events, train, audit, folds, progress, label)
    result = determine_fit(
        args, native, source, train, audit, physical, heston, (folds, marg), progress, label
    )
    result["pinned_forwards"] = pinned
    return result


def price_variant(
    native, backend, threads, rows, physical, variant, order=24, dense=False, base_prices=None
):
    if variant["family"] == "short_limit":
        from .short_limit import prices
        return prices(native, backend, threads, rows, physical, variant, order, dense)
    if variant["family"] == "clock":
        return clock_prices(
            native, backend, threads, rows, physical, variant["curve"], order, dense
        )
    if base_prices is None:
        with Pricer(native, backend, threads, rows, order=order, dense=dense) as engine:
            base_prices = engine.price(physical)[0]
    if variant["family"] == "identity":
        return base_prices
    if variant["family"] != "marginal":
        raise ValueError("famille de calibrage inconnue")
    return surface_prices(rows, base_prices, variant["curve"])


def write_expiry_models(
    args,
    native,
    source,
    cal,
    events,
    panel,
    audit,
    today,
    report,
    rows_out,
    dst,
    out,
    progress,
    day,
):
    from .native import NAMES
    from .progress import atomic_json
    from .report import score_panel, shape_checks, skews, summarize, table

    train = [r for r in panel if not r["test"]]
    base = today["EtenduReg"]
    fit = fit_by_expiry(
        args, native, source, cal, events, train, audit, base, today["Heston"], progress, day
    )
    atomic_json(dst / "calibrage_echeances.json", fit)
    variants = fit["variants"]
    entries = [("EtenduEcheances", base, variants["primary"])]
    for name, key in (("EtenduHorloges", "affine_clocks"), ("EtenduCotations", "quotes_only")):
        if key in variants:
            entries.append((name, base, variants[key]))
    if "enriched_heston_parameters" in fit:
        entries.append(
            (
                "HestonReglements",
                np.asarray(fit["enriched_heston_parameters"]),
                {"family": "identity", "curve": None},
            )
        )
    published = report["dates"][day]["models"]
    with (
        Pricer(native, args.backend, args.threads, panel, order=args.order) as coarse,
        Pricer(
            native, args.backend, args.threads, panel, order=max(32, args.order), dense=True
        ) as dense,
    ):
        for name, physical, variant in entries:
            progress.stage(
                f"{day} {name} | vérification et export",
                3,
                "quadrature, prix par échéance, comparaison",
            )
            normal = price_variant(
                native,
                args.backend,
                args.threads,
                panel,
                physical,
                variant,
                args.order,
                False,
                coarse.price(physical)[0],
            )
            prices = price_variant(
                native,
                args.backend,
                args.threads,
                panel,
                physical,
                variant,
                max(32, args.order),
                True,
                dense.price(physical)[0],
            )
            diff = np.abs(prices - normal)
            ratio = float(np.max(diff / np.array([r["scale"] for r in panel])))
            if ratio > 0.05:
                raise ValueError(f"{name} : écart de quadrature {ratio:g}, augmenter --order")
            progress.tick(1, f"double quadrature, écart maximal {float(diff.max()):.4g} point")
            assessed = score_panel(panel, prices, name)
            shapes = shape_checks(assessed)
            if any(shapes.values()):
                raise ValueError(f"{name} : grille de prix incohérente {shapes}")
            scores = summarize(assessed)
            progress.tick(2, f"RMSE {scores['test']['all']['rmse_points']:.4f} points")
            table(dst / (name + "_prices.csv"), assessed)
            published[name] = dict(
                parameters=dict(zip(NAMES, physical.tolist())),
                expiry_variant=variant,
                metrics=scores,
                grid_max_diff_points=float(diff.max()),
                grid_max_diff_scaled=ratio,
                strike_arbitrage_checks=shapes,
                atm_skews=skews(assessed),
            )
            for split, metrics in scores.items():
                rows_out.append(dict(date=day, model=name, split=split, **metrics["all"]))
            progress.tick(3, name + " enregistré")
    ref = published["Heston"]["metrics"]["test"]
    here = published["EtenduEcheances"]["metrics"]["test"]
    exps = sorted({(r["expiry"], r["series"]) for r in panel if r["test"]})
    wins = 0
    for expiry, series in exps:
        b = ref[series]["rmse_points"]
        m = here[series]["rmse_points"]
        wins += int(m < b)
        print(
            f"{day} | échéance {expiry} | n={here[series]['n']} | Heston {b:.3f} | EtenduEcheances {m:.3f} | gain {b - m:+.3f} points",
            flush=True,
        )
    print(
        f"{day} | EtenduEcheances devant Heston sur {wins}/{len(exps)} échéances | RMSE globale {here['all']['rmse_points']:.4f} contre {ref['all']['rmse_points']:.4f} points",
        flush=True,
    )
    report["dates"][day]["expiry_wins_vs_heston"] = {"won": wins, "evaluated": len(exps)}
    atomic_json(out / "results.json", report)
    table(out / "metrics.csv", rows_out)
    progress.milestone()
