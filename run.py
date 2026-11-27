"""Calibrate, validate and monitor TXO volatility models."""

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

# The CPU pricer parallelizes batches of candidates. Avoid nested BLAS thread pools.
for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

from hr.progress import Progress, atomic_json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ("Heston", "DeuxFacteurs", "Etendu", "EtenduReg")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, summary in (
        ("run", "Calibrate the models and compare prices on held-out strikes."),
        ("test", "Run the numerical pricing checks for the selected backend."),
        ("bench", "Benchmark pricing on the selected backend."),
        ("doctor", "Inspect the runtime and pricing backend."),
        ("price", "Price a CSV of contracts using a saved fit."),
        ("replay", "Reprice the November 24, 2026 panel using the reference fits."),
        ("optimise", "Fit the reduced core and adjust short-dated skew."),
        ("limites", "Extend skew below the first expiry and test fast-factor persistence."),
        ("discriminer", "Compare two fast mean-reversion speeds on held-out vanilla options."),
        ("par-contrat", "Recalibrate and compare the two speeds contract by contract."),
    ):
        q = sub.add_parser(name, help=summary, description=summary)
        q.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
        q.add_argument("--arch", type=int, default=None, help="minimum CUDA compute capability (86 for an RTX 3090, automatically detected by default)")
        q.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
        q.add_argument("--out", type=Path, help="new output directory")
        if name in ("optimise", "limites", "discriminer", "par-contrat"):
            if name not in ("discriminer","par-contrat"):
                q.add_argument("--base", type=Path, default=ROOT / "reference" / "market",
                               help="directory containing a full market calibration on the same inputs")
            q.add_argument("--snapshot", type=Path, required=True)
            q.add_argument("--futures", type=Path)
            q.add_argument("--calendar", type=Path, default=DATA / "expiries.csv")
            q.add_argument("--events", type=Path, default=DATA / "events.csv")
        if name in ("discriminer","par-contrat"):
            q.add_argument("--vitesses", type=float, nargs=2, default=[104.8,120.], metavar=("K1","K2"))
        if name == "limites":
            q.add_argument("--fit", type=Path, help="results.json from an earlier optimization on the same snapshot")
            q.add_argument("--exposant", "--hurst", dest="hurst", type=float, default=0.25, help="exponent of the short-maturity extension, 0 < H <= 0.5")
            q.add_argument("--variances", type=Path, help="four independent forward variance quotes in JSON format")
            q.add_argument("--vitesses", type=float, nargs=2, default=[104.8, 120.0], metavar=("K1","K2"))
        if name == "replay":
            q.add_argument("--snapshot", type=Path, help="TXO snapshot for November 24, 2026")
            q.add_argument("--futures", type=Path, help="TAIFEX futures from the same trading date")
        if name == "run":
            q.add_argument("--skew-id", action="store_true",
                           help="include the reduced core and short-dated skew calibration in market mode")
            q.add_argument(
                "--compare-reference", nargs="?", const="prices", choices=("table", "prices", "bytes"),
                help="check November 24 against the published table, individual prices, or exact CSV bytes and parameters",
            )
            q.add_argument(
                "--snapshot", type=Path, action="append", help="TAIFEX CSV or .csv.gz snapshot (repeatable)"
            )
            q.add_argument(
                "--futures",
                type=Path,
                action="append",
                help="provide in the same order as --snapshot (otherwise detected by filename)",
            )
            q.add_argument(
                "--session",
                choices=("regular", "night"),
                default="regular",
                help="regular session or overnight session ending at 05:00 Taipei time",
            )
            q.add_argument("--calendar", type=Path, default=DATA / "expiries.csv")
            q.add_argument("--events", type=Path, default=DATA / "events.csv")
            q.add_argument(
                "--rate", type=float, default=0.02, help="annualized continuously compounded discount rate"
            )
            q.add_argument("--window-days", type=float, default=2.0)
            q.add_argument("--jump-share", type=float, default=0.75)
            q.add_argument(
                "--objective",
                choices=("market", "points"),
                default="market",
                help="spread-scaled pseudo-Huber loss with expiry weights, or mean squared price error in points",
            )
            q.add_argument(
                "--market-regularization",
                choices=("price", "legacy"),
                default="price",
                help="in market mode, use price and structural penalties or the original structural-only penalty",
            )
            q.add_argument(
                "--skip-expiry",
                action="store_true",
                help="skip the additional expiry-specific models",
            )
            q.add_argument("--starts", type=int, default=6)
            q.add_argument("--max-nfev", type=int, default=160)
            q.add_argument(
                "--profile-grid",
                type=int,
                default=5,
                help="number of profile grid points (0 to disable, otherwise at least 3)",
            )
            q.add_argument("--profile-budget", type=int, default=65)
            q.add_argument("--order", type=int, default=24)
            q.add_argument("--seed", type=int, default=20261125)
        if name == "price":
            q.add_argument(
                "--fit", type=Path, required=True, help="results.json from a calibration"
            )
            q.add_argument("--fit-date", help="ISO date (defaults to the latest date in the calibration)")
            q.add_argument(
                "--model", help="defaults to EtenduLimite, EtenduSkewReduit, EtenduEcheances or EtenduReg according to the calibration"
            )
            q.add_argument("--events", type=Path, help="explicit scenario calendar")
            q.add_argument(
                "--contracts",
                type=Path,
                required=True,
                help="CSV with columns asof,expiry,forward,strike,side[,discount]",
            )
        if name == "bench":
            q.add_argument("--repeat", type=int, default=15)
    q = sub.add_parser("compare", help="check a calibration run or replay for November 24, 2026")
    q.add_argument("--run-dir", type=Path, required=True)
    q.add_argument("--level", choices=("table", "prices", "bytes"), default="prices")
    q.add_argument("--out", type=Path)
    q = sub.add_parser("verify", help="verify the published calibration and pricing references")
    q.add_argument("--reference", type=Path, default=ROOT / "reference")
    q.add_argument("--out", type=Path)
    q = sub.add_parser("collect", help="collect a new TAIFEX snapshot")
    q.add_argument("--dir", type=Path, default=ROOT / "captures")
    q.add_argument("--out", type=Path)
    q = sub.add_parser("status", help="display or follow the progress of a run")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--follow", action="store_true")
    return p.parse_args()


def expiry_enabled(args):
    return (
        args.objective == "market"
        and args.market_regularization == "price"
        and not args.skip_expiry
    )


def monitor(path, follow):
    path = path / "progress.json"
    previous = ""
    while True:
        if path.is_file():
            msg = path.read_text(encoding="utf-8")
            if msg != previous:
                s = json.loads(msg)
                previous = msg
                print(
                    f"{s['timestamp_utc']} | {s['status']} | total {s.get('overall_done', 0)}/{s.get('overall_total', 0)} | {s['stage']} | {s['done']}/{s['total'] or '?'} | {s['detail']} | ETA {s.get('eta_stage_s')} s",
                    flush=True,
                )
            if s["status"] != "running" or not follow:
                return
        elif not follow:
            raise FileNotFoundError(path)
        time.sleep(1)


def embedded(previous, target):
    from hr.native import BASE

    p = BASE.copy()
    if target.key == "DeuxFacteurs":
        if previous[2] <= 7.9:
            p[:5] = previous[:5]
            p[5:7] = 0.0002
        else:
            p[5:10] = previous[:5]
            p[0:2] = 0.0002
    else:
        p[:10] = previous[:10]
        p[[10, 13, 15]] = 0
    return target.unit(p)


def benchmark(native, args, progress):
    import numpy as np
    from hr.checks import instrument
    from hr.native import BASE, Pricer

    rs = [
        instrument(t, k) for t in (1 / 365, 7 / 365, 0.1, 0.5) for k in np.linspace(-0.15, 0.15, 51)
    ]
    ps = np.tile(BASE, (32, 1))
    ps[:, 0] *= np.linspace(0.85, 1.15, len(ps))
    results = {}
    ref = None
    for backend in ["cpu", "cuda"] if args.backend == "cuda" else ["cpu"]:
        with Pricer(native, backend, args.threads, rs) as pr:
            last = pr.price(ps)
            if ref is not None and not np.allclose(last, ref, atol=1e-7, rtol=1e-9):
                raise ValueError("désaccord CPU/CUDA au benchmark")
            ref = last
            progress.stage(f"Benchmark {backend}", args.repeat, "lots de 32 vecteurs x 204 prix")
            samples = []
            for i in range(1, args.repeat + 1):
                start = time.perf_counter()
                pr.price(ps)
                samples.append(time.perf_counter() - start)
                progress.tick(i, f"lot en {samples[-1] * 1000:.2f} ms")
            dt = float(np.median(samples))
            results[backend] = {
                "median_batch_ms": dt * 1000,
                "prices_per_second": len(ps) * len(rs) / dt,
                "batch": len(ps),
                "contracts": len(rs),
                "repeat": args.repeat,
            }
    if "cuda" in results:
        results["cpu_time_div_gpu_time"] = (
            results["cpu"]["median_batch_ms"] / results["cuda"]["median_batch_ms"]
        )
    return results


def display_configuration(args, out):
    def portable(value):
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, Path):
            resolved = value.resolve()
            return (
                resolved.relative_to(ROOT).as_posix()
                if resolved.is_relative_to(ROOT)
                else str(resolved)
            )
        return value

    return {k: portable(out if k == "out" else v) for k, v in vars(args).items()}


def analyze(args, native, out, progress):
    import numpy as np
    import scipy
    from hr.calibration import Loss, diagnose, fit, refine, specification, transfer
    from hr.checks import check_engine
    from hr.market import load_events, make_panel, official_expiries
    from hr.native import NAMES, Pricer
    from hr.report import score_panel, shape_checks, skews, summarize, table
    from hr.shrinkage import regularize
    from hr.spread_prior import regularize_spreads

    if (
        args.starts < 1
        or min(args.max_nfev, args.profile_budget) < 1
        or not 8 <= args.order <= 128
        or args.profile_grid not in (0, *range(3, 32))
    ):
        raise ValueError("budgets, grille ou ordre invalides")
    if not (
        0 <= args.jump_share <= 1
        and args.window_days > 0
        and np.isfinite([args.rate, args.window_days, args.jump_share]).all()
    ):
        raise ValueError("paramètres de calendrier ou de taux invalides")
    if args.skew_id and not expiry_enabled(args):
        raise ValueError("--skew-id utilise --objective market avec le calibrage par échéance et la régularisation price")
    tests = check_engine(native, args.backend, args.threads, progress)
    atomic_json(out / "tests.json", tests)
    progress.milestone()
    snapshots = args.snapshot or [DATA / "20241115.csv.gz", DATA / "20261124.csv.gz"]
    if args.futures and len(args.futures) != len(snapshots):
        raise ValueError("autant de --futures que de --snapshot requis")
    cal = official_expiries(args.calendar)
    events = load_events(args.events)
    panels = []
    for i, snap in enumerate(snapshots):
        if args.futures:
            fut = args.futures[i]
        else:
            fut = snap.with_name(snap.name.split(".")[0][:8] + "_futures.csv.gz")
            if not fut.exists():
                fut = None
        panel, audit = make_panel(
            snap,
            fut,
            cal,
            events,
            args.rate,
            args.window_days,
            args.jump_share,
            progress,
            session=args.session,
        )
        if not any(r["test"] for r in panel) or not any(not r["test"] for r in panel):
            raise ValueError(f"jeu train/test vide : {audit['date']}")
        panels.append((audit["date"], panel, audit, (snap, fut)))
        progress.milestone()
    if len({p[0] for p in panels}) != len(panels):
        raise ValueError("dates dupliquées")
    panels.sort(key=lambda x: x[0])
    import hashlib

    report = {
        "configuration": display_configuration(args, out),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "calendar_sha256": hashlib.sha256(args.calendar.read_bytes()).hexdigest(),
        "events_sha256": hashlib.sha256(args.events.read_bytes()).hexdigest(),
        "hardware_cuda": native.devices()[1],
        "dates": {},
    }
    summary = []
    old_models = {}
    old_day = None
    for day, panel, audit, source in panels:
        dst = out / day
        dst.mkdir()
        atomic_json(dst / "data_audit.json", audit)
        table(dst / "contracts.csv", panel)
        train = [r for r in panel if not r["test"]]
        report["dates"][day] = {"train": len(train), "test": len(panel) - len(train), "models": {}}
        today = {}
        prev = None
        with (
            Pricer(native, args.backend, args.threads, train, order=args.order) as pr,
            Pricer(native, args.backend, args.threads, panel, order=args.order) as normal,
            Pricer(
                native, args.backend, args.threads, panel, order=max(args.order, 32), dense=True
            ) as fine,
        ):
            for model in MODELS:
                label = f"{day} {model}"
                spec = specification(
                    "Etendu" if model == "EtenduReg" else model,
                    any(r["exposure"] > 0 for r in train),
                )
                loss = Loss(pr, spec, args.objective)
                cv = None
                if model == "EtenduReg":
                    fit_regularized = (
                        regularize_spreads
                        if args.objective == "market" and args.market_regularization == "price"
                        else regularize
                    )
                    x, obj, cv = fit_regularized(
                        args, native, source, cal, events, loss, today["Etendu"], progress, label
                    )
                    if "pooled_inner_rmse_points" in cv:
                        inner_rmse = cv["pooled_inner_rmse_points"][cv["winner_index"]]
                        detail = (
                            f"λ={cv['lambda_selected']:g}, γ={cv['price_weight_selected']:g}, "
                            f"RMSE interne {inner_rmse:.2f} points"
                        )
                        progress.stage(f"{label} | sélection interne terminée", 1, detail)
                        progress.tick(1, detail, force=True)
                    records = []
                else:
                    x, obj, records = fit(
                        loss,
                        args.starts,
                        args.max_nfev,
                        args.seed,
                        progress,
                        label,
                        embedded(prev, spec) if prev is not None else None,
                    )
                diag = diagnose(
                    loss, x, args.profile_budget, 0 if cv else args.profile_grid, progress, label
                )
                witnesses = [r for profile in diag["profiles"].values() for r in profile["grid"]]
                # Any superior nuisance fit is a valid new starting point, selected with train prices only.
                if witnesses:
                    alt = min(witnesses, key=lambda v: v["objective"])
                    if alt["objective"] < obj * (1 - 1e-4):
                        alt_x = spec.unit([alt["parameters"][n] for n in NAMES])
                        progress.stage(f"{label} | amélioration issue des profils", args.max_nfev)
                        x, obj, nb, reason = refine(
                            loss, alt_x, range(len(x)), args.max_nfev, progress, "raffinement libre"
                        )
                        records.append(
                            {
                                "start": "profile",
                                "objective": obj,
                                "evaluations": nb,
                                "stop": str(reason),
                                "parameters": dict(zip(NAMES, spec.pack(x)[0].tolist())),
                            }
                        )
                        # Refresh sensitivity and local profiles for the new reference point.
                        diag = diagnose(
                            loss,
                            x,
                            args.profile_budget,
                            args.profile_grid,
                            progress,
                            label + " final",
                        )
                        witnesses = [
                            r for profile in diag["profiles"].values() for r in profile["grid"]
                        ]
                phys = spec.pack(x)[0]
                prev = phys
                today[model] = phys
                atomic_json(dst / (model + "_identification.json"), diag)
                ref_params = [phys]
                for candidate in [*records, *witnesses]:
                    if candidate["objective"] <= 1.05 * obj + 1e-12:
                        ref_params.append(np.array([candidate["parameters"][n] for n in NAMES]))
                ref_params = np.unique(np.array(ref_params), axis=0)
                for tag, pars, extra in [(model, phys, {})] + (
                    [
                        (
                            model + "_transfert",
                            *transfer(loss, old_models[model], args.max_nfev, progress, label),
                        )
                    ]
                    if model in old_models
                    else []
                ):
                    progress.stage(
                        f"{day} {tag} | validation", 3, "quadrature, strikes réservés, export"
                    )
                    prices = fine.price(pars)[0]
                    delta = abs(prices - normal.price(pars)[0])
                    ratio = float(np.max(delta / np.array([r["scale"] for r in panel])))
                    if ratio > 0.05:
                        raise RuntimeError(
                            f"quadrature {tag} : écart {ratio:.4g} échelles de spread ; augmenter --order"
                        )
                    progress.tick(1, f"écart de quadrature max {max(delta):.4g} point")
                    assessed = score_panel(panel, prices, tag)
                    scores = summarize(assessed)
                    shapes = shape_checks(assessed)
                    if any(shapes.values()):
                        raise RuntimeError(
                            f"{tag} : contrôle de forme sur grille échoué {shapes} ; augmenter --order"
                        )
                    progress.tick(2, f"test RMSE {scores['test']['all']['rmse_points']:.3f} points")
                    info = {
                        "parameters": dict(zip(NAMES, pars.tolist())),
                        "metrics": scores,
                        "grid_max_diff_points": float(max(delta)),
                        "grid_max_diff_scaled": ratio,
                        "strike_arbitrage_checks": shapes,
                        "atm_skews": skews(assessed),
                    }
                    if tag == model:
                        info.update(
                            objective=obj,
                            free_parameters=[NAMES[j] for j in spec.ids],
                            multistart=records,
                            scaled_rank=diag["rank_relative_1e_4"],
                            envelope_witnesses=len(ref_params),
                        )
                        if cv:
                            info["regularization"] = cv
                            if cv.get("pilot"):
                                pilot = cv["pilot"]["pilot_parameters"]
                                pilot_prices = fine.price([pilot[n] for n in NAMES])[0]
                                errors = [
                                    v - r["mid"] for v, r in zip(pilot_prices, panel) if r["test"]
                                ]
                                info["pilot_test"] = {
                                    "n": len(errors),
                                    "rmse_points": float(np.sqrt(np.mean(np.square(errors)))),
                                }
                        bands = fine.price(ref_params)
                        for r, lo, hi in zip(assessed, bands.min(axis=0), bands.max(axis=0)):
                            r.update(sample_price_min=float(lo), sample_price_max=float(hi))
                    else:
                        info.update(transfer_from=old_day, state_fit=extra)
                    table(dst / (tag + "_prices.csv"), assessed)
                    report["dates"][day]["models"][tag] = info
                    for fold, vals in scores.items():
                        summary.append(dict(date=day, model=tag, split=fold, **vals["all"]))
                    print(
                        f"{day} {tag:24s} | test N={scores['test']['all']['n']} | RMSE={scores['test']['all']['rmse_points']:.4f} pts | dans bid-ask={scores['test']['all']['inside_bid_ask_pct']:.1f}%",
                        flush=True,
                    )
                    atomic_json(out / "results.json", report)
                    table(out / "metrics.csv", summary)
                    progress.tick(3, f"{tag} écrit")
                    progress.milestone()
        fitted = report["dates"][day]["models"]
        heston = fitted["Heston"]["metrics"]["test"]["all"]["rmse_points"]
        regularized = fitted["EtenduReg"]["metrics"]["test"]["all"]["rmse_points"]
        print(
            f"{day} | RMSE globale sur {len(panel) - len(train)} cotations de test : "
            f"EtenduReg {regularized:.4f}, Heston {heston:.4f}, "
            f"gain du modèle régularisé {heston - regularized:+.4f} points",
            flush=True,
        )
        if expiry_enabled(args):
            from hr.by_expiry import write_expiry_models

            write_expiry_models(
                args,
                native,
                source,
                cal,
                events,
                panel,
                audit,
                today,
                report,
                summary,
                dst,
                out,
                progress,
                day,
            )
        if args.skew_id:
            from hr.optimise import MODEL, estimate_and_evaluate, marginal_settings
            from hr.reproduction import load
            choice = marginal_settings(load(dst / "calibrage_echeances.json")["variants"])
            fit, _ = estimate_and_evaluate(args, native, source[0], panel, fitted, choice, dst, progress)
            fitted[MODEL] = fit
            for split, buckets in fit["metrics"].items():
                summary.append(dict(date=day, model=MODEL, split=split, **buckets["all"]))
            atomic_json(out / "results.json", report)
            table(out / "metrics.csv", summary)
            print(f'{day} | {MODEL} RMSE de test {fit["metrics"]["test"]["all"]["rmse_points"]:.4f} points', flush=True)
            progress.milestone()
        old_models = today
        old_day = day
    return report


def main():
    args = cli()
    if args.cmd == "status":
        return monitor(args.out, args.follow)
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    out = (args.out or ROOT / "runs" / name).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.mkdir()
    except FileExistsError:
        raise ValueError(f"choisir un nouveau répertoire de sortie : {out}") from None
    print(f"Résultats et journal : {out}", flush=True)
    progress = Progress(out)
    try:
        if args.cmd == "compare":
            from hr.reproduction import verify_run
            verify_run(args.run_dir, out, progress, args.level)
        elif args.cmd == "verify":
            from hr.checks import verify_reference
            from hr.comparison import compare_reference

            evidence = verify_reference(args.reference, progress)
            atomic_json(out / "validation_prix_ode.json", evidence)
            comparison = compare_reference(args.reference, progress)
            atomic_json(out / "comparaison_rmse.json", comparison)
            print(
                f"{len(evidence)} prix vérifiés | RMSE recalculées sur {len(comparison)} séances",
                flush=True,
            )
        elif args.cmd == "collect":
            from hr.market import collect

            for f in collect(args.dir, progress):
                print(f, flush=True)
        else:
            from hr.native import Engine

            if args.cmd == "run":
                count = len(args.snapshot) if args.snapshot else 2
                progress.plan(
                    2
                    + count
                    + len(MODELS) * count
                    + len(MODELS) * (count - 1)
                    + count * int(expiry_enabled(args))
                    + count * int(args.skew_id)
                    + int(bool(args.compare_reference))
                )
            if args.threads < 1 or (args.arch is not None and args.arch < 50):
                raise ValueError("threads ou architecture invalides")
            progress.stage(
                "Chargement du moteur", 1, "CuPy / NVRTC" if args.backend == "cuda" else "NumPy"
            )
            native = Engine(args.backend, args.arch)
            devices = native.devices()
            progress.tick(1, devices[1], force=True)
            progress.milestone()
            print(
                f"Backend {args.backend.upper()} | threads CPU {args.threads} | {devices[1]}",
                flush=True,
            )
            if args.backend == "cuda" and not devices[0]:
                raise RuntimeError(f"CUDA demandé et indisponible : {devices[1]}")
            if args.cmd == "run":
                analyze(args, native, out, progress)
                if args.compare_reference:
                    from hr.reproduction import verify_run
                    verify_run(out, out, progress, args.compare_reference)
                    progress.milestone()
            elif args.cmd == "par-contrat":
                from hr.contract_run import run_contracts
                run_contracts(args, native, out, progress)
            elif args.cmd == "discriminer":
                from hr.discriminate import run_experiment
                run_experiment(args, native, out, progress)
            elif args.cmd == "limites":
                from hr.limits_run import run_limits
                run_limits(args, native, out, progress)
            elif args.cmd == "optimise":
                from hr.optimise import optimize_saved
                optimize_saved(args, native, out, progress)
            elif args.cmd == "replay":
                from hr.reproduction import replay
                replay(args, native, out, progress)
            elif args.cmd == "price":
                from hr.valuation import price_file

                price_file(native, args, out, progress)
            elif args.cmd == "test":
                from hr.checks import check_engine

                result = check_engine(native, args.backend, args.threads, progress)
                atomic_json(out / "tests.json", result)
                print(json.dumps(result, indent=2))
            elif args.cmd == "bench":
                if args.repeat < 1:
                    raise ValueError("--repeat doit être positif")
                result = benchmark(native, args, progress)
                atomic_json(out / "benchmark.json", result)
                print(json.dumps(result, indent=2))
            else:
                atomic_json(
                    out / "doctor.json",
                    {
                        "backend": args.backend,
                        "cuda": devices[1],
                        "devices": devices[0],
                        "threads": args.threads,
                    },
                )
    except BaseException as e:
        progress.close(error=e)
        raise
    else:
        progress.close()


if __name__ == "__main__":
    main()
