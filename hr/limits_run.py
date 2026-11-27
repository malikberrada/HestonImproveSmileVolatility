"""Fit and verify the short-tenor continuation and diagnose the information on fast persistence."""

import copy
import hashlib
import math
from datetime import datetime
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from .by_expiry import price_variant
from .expiry_clock import settlement_rows
from .marginals import MarginalFit
from .market import load_events, make_panel, official_expiries
from .native import NAMES, Pricer, black
from .optimise import MODEL, optimize_saved, score_model
from .persistence import compatible_core, input_interval, pilot_design, synthetic_book
from .progress import atomic_json
from .report import shape_checks, table
from .reproduction import inputs_match, load
from .short_limit import exact_skew, make_variant
from .short_skew import fit_skew_surface
from .vanilla_witness import compare_speeds


def numerical_limit(native, cfg, physical, variant):
    s = variant["short"]
    records = []
    for power in (0, 2, 4, 6, 8, 10, 12):
        t = s["T0"]/2**power
        step = 1e-4*math.sqrt(t)
        offsets = [-step, -step/2, step/2, step]
        rows = [dict(F=1., K=math.exp(k), k=k, T=t, cp="P" if k<0 else "C", D=1., exposure=0.)
                for k in offsets]
        values = price_variant(native,cfg.backend,cfg.threads,rows,physical,variant,32,True)
        ivs = [brentq(lambda v: float(black(k,t,v,k>0))-p,1e-8,25.,xtol=5e-14)
               for k,p in zip(offsets,values)]
        fd = 2*(ivs[2]-ivs[1])/step - (ivs[3]-ivs[0])/(2*step)
        # The second strike derivative may jump at the forward, so the leading error is O(step).
        exact = exact_skew(s,t)
        records.append({"seconds": t*365*86400, "skew_from_prices": fd, "skew_formula": exact,
                        "scaled_skew_from_prices": fd*t**(.5-s["H"]),
                        "scaled_theoretical_limit": s["limit"]})
        if abs(fd-exact) > .001 * max(1,abs(exact)):
            raise ArithmeticError("la pente des prix diverge de la formule analytique")
    return records


def run_limits(args,native,out,progress):
    if not 0 < args.hurst <= 0.5:
        raise ValueError("--hurst dans ]0, 0.5] requis")
    if args.fit is None:
        fit_dir = out / "calibrage_reduit"
        fit_dir.mkdir()
        optimize_saved(args,native,fit_dir,progress)
        fit_path = fit_dir / "results.json"
    else:
        fit_path = args.fit
    old = load(fit_path)
    cfg = old["configuration"]
    settings = SimpleNamespace(**{**cfg, "backend":args.backend, "threads": args.threads})
    events = load_events(args.events)
    sibling = args.snapshot.with_name(args.snapshot.name.split(".")[0][:8]+"_futures.csv.gz")
    futures = args.futures or (sibling if sibling.exists() else None)
    panel,audit = make_panel(args.snapshot,futures,official_expiries(args.calendar),events,cfg["rate"],
                             cfg["window_days"],cfg["jump_share"],progress,session=cfg["session"])
    date = audit["date"]
    if date not in old["dates"] or MODEL not in old["dates"][date]["models"]:
        raise ValueError("calibrage EtenduSkewReduit requis pour cette séance")
    hashes = {k+"_sha256": hashlib.sha256(v.read_bytes()).hexdigest()
              for k,v in (("calendar",args.calendar),("events",args.events))}
    inputs_match(old, load(fit_path.parent/date/"data_audit.json"), hashes, audit)
    asof = datetime.fromisoformat(audit["asof"])
    original = old["dates"][date]["models"][MODEL]
    params = original["parameters"]
    physical = [params[k] for k in NAMES]
    pair = tuple(args.vitesses)
    if not all(math.isfinite(k) and k > params["kappa_s"] for k in pair) or pair[0] == pair[1]:
        raise ValueError("deux vitesses rapides distinctes et supérieures à la lente sont requises")
    train = [r for r in panel if not r["test"]]
    dst = out/date
    dst.mkdir()
    progress.stage("Raccord du skew et vérification des prix", 2)
    variant = make_variant(native,args.backend,args.threads,original,train,args.hurst,max(32,cfg["order"]))
    variant["anchor_asof"] = audit["asof"]
    rows,metrics,skews = score_model(native,settings,panel,"EtenduLimite",physical,variant)
    previous = price_variant(native,args.backend,args.threads,panel,physical,original["expiry_variant"],
                             max(32,cfg["order"]),True)
    diff = np.array([r["price"] for r in rows])-previous
    shapes = shape_checks(rows)
    if any(shapes.values()):
        raise ArithmeticError(f"contrôle de forme sur les cotations : {shapes}")
    dmax = float(max(abs(diff)))
    check = numerical_limit(native,settings,physical,variant)
    other_h = .5 if args.hurst != .5 else .25
    alternative = make_variant(native,args.backend,args.threads,original,train,other_h,max(32,cfg["order"]))
    alt_check = numerical_limit(native,settings,physical,alternative)
    alt_prices = price_variant(native,args.backend,args.threads,panel,physical,alternative,max(32,cfg["order"]),True)
    diff_h = float(max(abs(alt_prices-np.array([r["price"] for r in rows]))))
    if diff_h > 1e-8:
        raise ArithmeticError("les deux exposants ont modifié les échéances observées")
    table(dst/"EtenduLimite_prices.csv",rows)
    table(dst/"convergence_skew.csv",check)
    atomic_json(dst/"data_audit.json",audit)
    progress.tick(2,"différences finies, alternative de même prix et contrôles de forme")
    diagnostics = {"asof":audit["asof"], "session":cfg["session"], "train":len(train), "test":len(panel)-len(train),
                   "price_max_delta_points_vs_v3":dmax, "alternative_H":other_h,
                   "same_quote_price_max_delta_between_exponents":diff_h,
                   "limit":variant["short"], "numerical_limit":check,
                   "alternative_limit":alternative["short"],"alternative_numerical_limit":alt_check,
                   "test_rmse_points":metrics["test"]["all"]["rmse_points"], "test_skews":skews["test"]}
    diagnostics["quoted_prices_with_identical_cents"] = sum(
        format(float(new["price"]), ".2f") == format(float(prior), ".2f")
        for new, prior in zip(rows, previous)
    )
    comparison_path = fit_path.parent/date/"comparaison_skew.json"
    if comparison_path.exists():
        baseline = load(comparison_path)["EtenduEcheances"]["skews"]["test"]
        by_series = {v["series"]: v for v in baseline}
        gains = []
        for entry in skews["test"]:
            old_skew = by_series.get(entry["series"])
            if old_skew and entry["n"] == old_skew["n"]:
                before = abs(old_skew["model_skew"] - old_skew["market_skew"])
                after = abs(entry["model_skew"] - entry["market_skew"])
                if before > 0:
                    gains.append({**entry,"previous_model":"EtenduEcheances","error_before":before,
                                  "error_after":after,"relative_reduction":1-after/before})
        diagnostics["skew_gain_vs_EtenduEcheances"] = gains
    if "kappa_f" in original["structural_identification"]["active"]:
        progress.stage("Témoins à vitesses concurrentes",2,"réestimation et programme linéaire sur le train")
        witnesses = compare_speeds(native,settings,panel,original,variant["curve"],pair)
        atomic_json(dst/"temoins_vanilles.json",witnesses)
        diagnostics["vanilla_witnesses"] = witnesses["differences"]
        diagnostics["minimum_extra_halfspreads_train"] = [
            v["least_extra_halfspreads_to_fit_all_train_books_at_this_core"] for v in witnesses["fits"]]
        progress.tick(2,"deux jeux de paramètres et deux surfaces de forme admissible")
    else:
        diagnostics["vanilla_speed_status"] = "fixée par convention dans la calibration réduite de cette séance"
    design = pilot_design(params,asof,events,cfg,pair)
    diagnostics["design"] = design
    chosen = design["selected"]
    experiments = []
    if chosen and chosen["guaranteed_half_width_below"] > 1e-10:
        width = min(.0001, chosen["guaranteed_half_width_below"]/4)
        for truth, h in ((pair[0],width),(pair[1],width),(pair[0],max(.01,8*chosen["guaranteed_half_width_below"]))):
            book = synthetic_book(params,truth,h,chosen["window_days"],asof)
            interval = input_interval(book,asof,params,events,cfg,pair)
            experiments.append({"book":book, "interval":interval})
        atomic_json(dst/"exemple_variances_simulees.json",experiments[0]["book"])
    diagnostics["synthetic_experiments"] = experiments
    diagnostics["independent_market_variance_observations"] = 0
    conditional_models = {}
    if args.variances:
        record = load(args.variances)
        diagnostics["external_interval"] = input_interval(record,asof,params,events,cfg,pair)
        if record["kind"] == "market":
            diagnostics["independent_market_variance_observations"] = 4
        atomic_json(dst/"observations_fournies.json",record)
        example = compatible_core(record, diagnostics["external_interval"], params, pair)
        diagnostics["physical_forward_witness"] = example
        if example:
            name = "EtenduVarianceSimulee" if record["kind"] == "synthetic" else "EtenduVarianceConditionnelle"
            p = [example["parameters"][k] for k in NAMES]
            style = original["expiry_variant"]
            marks = settlement_rows(args.snapshot, train, session=cfg["session"])
            fitter = MarginalFit(native,settings,train,marks,p)
            seed = fitter.fit(style["penalty"],style["mark_weight"])
            with Pricer(native,args.backend,args.threads,train,order=max(32,cfg["order"]),dense=True) as pr:
                grid, slopes = fit_skew_surface(fitter,seed,train,pr.price(p)[0])
            candidate = {"parameters":example["parameters"], "short_skew_calibration":slopes,
                         "expiry_variant":{"family":"marginal","curve":grid}}
            variant2 = make_variant(native,args.backend,args.threads,candidate,train,args.hurst,max(32,cfg["order"]))
            variant2["anchor_asof"] = audit["asof"]
            sample, m2, s2 = score_model(native,settings,panel,name,p,variant2)
            shape2 = shape_checks(sample)
            if any(shape2.values()):
                raise ArithmeticError(f"contrôle de forme après mesure de variance : {shape2}")
            conditional_models[name] = {**candidate,"expiry_variant":variant2,"metrics":m2,"skews_by_split":s2,
                                        "strike_arbitrage_checks":shape2,
                                        "speed_observations_kind":record["kind"],
                                        "external_interval":diagnostics["external_interval"]}
            diagnostics["physical_forward_witness"]["test_rmse_points"] = m2["test"]["all"]["rmse_points"]
            table(dst/(name+"_prices.csv"),sample)
    # The vanilla fit is versioned separately from the externally measured speed interval.
    fitted = {"parameters":params,"expiry_variant":variant,"metrics":metrics,"skews_by_split":skews,
              "strike_arbitrage_checks":shapes, "fast_rate_role":"representant du calibrage vanille",
              "structural_identification":original["structural_identification"]}
    exported = copy.deepcopy(old)
    exported["configuration"].update(cmd="limites", backend=args.backend, threads=args.threads,
                                      out=str(out), events=str(args.events.resolve()), calendar=str(args.calendar.resolve()))
    exported["dates"] = {date:{"train":len(train),"test":len(panel)-len(train),"models":{"EtenduLimite":fitted,**conditional_models}}}
    atomic_json(out/"results.json",exported)
    atomic_json(out/"diagnostic_limites.json",diagnostics)
    print(f"EtenduLimite | {date}, {cfg['session']} | test {len(panel)-len(train)} options, RMSE {diagnostics['test_rmse_points']:.4f}")
    print(f"Skew | H={args.hurst}, limite normalisée {variant['short']['limit']:.8g}, écart de prix coté entre exposants {diff_h:.4g}")
    if args.variances:
        print("Intervalle externe |",diagnostics["external_interval"])
