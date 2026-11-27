"""Estimate and test a vanilla-only comparison of two distinct fast variance half-lives."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import market
from .by_expiry import price_variant
from .marginals import surface_prices
from .native import NAMES, Pricer
from .progress import atomic_json
from .report import score_panel, shape_checks, skews, summarize, table
from .reproduction import load
from .short_limit import make_variant
from .vanilla_baskets import basket_report, traded_baskets
from .vanilla_certificate import issue_certificate
from .vanilla_data import Dataset
from .vanilla_envelopes import profile_envelopes
from .vanilla_resolution import impulse_bucket, shaped_advantage, width_resolution
from .vanilla_fit import Correction, fit_sample
from .vanilla_scores import assess, book_masks, choose, digest, labels, transitions

ROOT=Path(__file__).resolve().parents[1]


def predict(native,settings,rows,physical,curve):
    with Pricer(native,settings.backend,settings.threads,rows,order=max(32,settings.order),dense=True) as engine:
        raw=engine.price(physical)
    return np.stack([surface_prices(rows,p,curve) for p in raw])


def name_for(speed):
    return "Vanilles_"+format(speed,".12g").replace(".","_")


def quote_key(r):
    return r["series"], r["expiry"], r["K"], r["cp"]


def full_variant(native,settings,model,train,predictions,physical,asof):
    training_scores=skews(score_panel(train,predictions,"train"))
    slopes=[{"days":x["tenor_days"],"used":True,"fitted_training_slope":x["model_skew"]} for x in training_scores]
    args={"expiry_variant":{"family":"marginal","curve":model["curve"]},
          "parameters":dict(zip(NAMES,physical.tolist())),"short_skew_calibration":slopes}
    variant=make_variant(native,settings.backend,settings.threads,args,train,.25,max(32,settings.order))
    variant["anchor_asof"]=asof
    return variant


def prior_prices(native,settings,rows,audit,pair):
    if list(pair)!=[104.8,120.] or audit["asof"]!="2026-11-24T13:45:00+08:00":
        return None
    case=load(ROOT/"Temoins_optimisation.json")["2026-11-24/regular"]
    if any(audit[k]!=case[k] for k in ("raw_options_sha256","raw_futures_sha256")):
        return None
    ref=load(ROOT/"evidence_limites"/"temoins_vanilles_20261124.json")
    result=[]
    for witness in ref["fits"]:
        p=[witness["parameters"][n] for n in NAMES]
        result.append(predict(native,settings,rows,[p],witness["curve"])[0])
    return np.stack(result)


def run_experiment(args,native,out,progress):
    speeds=tuple(sorted(args.vitesses))
    if speeds[0]<=1.4 or speeds[0]==speeds[1] or not all(map(math.isfinite,speeds)):
        raise ValueError("deux vitesses finies distinctes au-dessus de 1,4/an sont requises")
    cfg={"rate":.02,"window_days":2.,"jump_share":.75,"session":"regular","order":24}
    settings=SimpleNamespace(threads=args.threads,backend=args.backend,**cfg)
    events=market.load_events(args.events)
    candidate=args.snapshot.with_name(args.snapshot.name.split(".")[0][:8]+"_futures.csv.gz")
    fut=args.futures or (candidate if candidate.is_file() else None)
    ds=Dataset(args.snapshot,fut,market.official_expiries(args.calendar),events,cfg)
    report={"speeds":list(speeds),"half_lives_days":[math.log(2)*365/s for s in speeds],"folds":[]}
    records={}
    for j in range(3):
        progress.stage(f"Comparaison vanilles, pli interne {j+1}/3",1,"forwards et estimations recalculés")
        sample=ds.sample(j)
        fits,info=fit_sample(native,settings,sample,speeds)
        for key, fit in fits.items():
            prediction=predict(native,settings,sample.validation,fit["physical"],fit["curve"])
            records.setdefault(key,[]).append((sample.validation,prediction))
        report["folds"].append({"n_validation":len(sample.validation),"enrichment":sample.enrichment,
                                "local_design":info})
        progress.tick(1,"prévisions internes enregistrées")
    chosen,ranking,threshold=choose(records)
    key=chosen["scheme"],chosen["share"]
    favorite=chosen["favorite"]
    report.update(chosen=chosen,cv_candidates=ranking,cv_quality_ceiling=threshold,
                  selection_uses_reserved_quotes=False)
    crossfits=[]
    for (scheme,share),blocks in records.items():
        for fold,(block,prices) in enumerate(blocks):
            for i,row in enumerate(block):
                crossfits.append(dict(fold=fold,scheme=scheme,share=share,series=row["series"],K=row["K"],
                                      cp=row["cp"],bid=row["bid"],ask=row["ask"],mid=row["mid"],scale=row["scale"],
                                      price_a=float(prices[0,i]),price_b=float(prices[1,i])))
    table(out/"validation_interne.csv",crossfits)
    progress.stage("Réestimation finale sur les vanilles d’apprentissage",1,chosen["scheme"])
    outer=ds.sample(None)
    train=outer.sessions["day"]
    fits,info=fit_sample(native,settings,outer,speeds,selection=key)
    fit=fits[key]
    rows=outer.validation
    p=predict(native,settings,rows,fit["physical"],fit["curve"])
    train_p=predict(native,settings,train,fit["physical"],fit["curve"])
    # Freeze the model and predictions before any outer assessment or baseline comparison.
    date=outer.audit["date"]
    dst=out/date
    dst.mkdir()
    forecasts=[dict(series=r["series"],expiry=r["expiry"],K=r["K"],cp=r["cp"],
                    a=float(x),b=float(y)) for r,x,y in zip(rows,p[0],p[1])]
    atomic_json(dst/"previsions_gelees.json",forecasts)
    report.update(asof=outer.audit["asof"],session="regular",snapshot_sha256=outer.audit["raw_options_sha256"],
                  futures_sha256=outer.audit["raw_futures_sha256"],test_forecasts_sha256=digest(forecasts),
                  test_books_sha256=digest([[*quote_key(r),r["bid"],r["ask"]] for r in rows]),
                  design=info,enrichment=outer.enrichment,profiles=fit["diagnostics"],
                  physical_by_session=fit["by_session"],
                  train=assess(train,train_p,favorite),test=assess(rows,p,favorite))
    atomic_json(dst/"data_audit.json",outer.audit)
    progress.tick(1,"prix gelés avant la comparaison des carnets réservés")
    progress.stage("Comparaison des prix avec les carnets réservés",3)
    report["per_expiry"]={}
    for series in sorted({r["series"] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r["series"]==series]
        report["per_expiry"][series]=assess([rows[i] for i in ids],p[:,ids],favorite)
    # Sensitivity controls chosen before the outer scoring: frozen nuisance, then a separately
    # recalibrated grid for each speed. Neither changes the primary selection.
    frozen=np.tile(fit["pilot"],(2,1))
    frozen[:,7]=speeds
    frozen_prices=predict(native,settings,rows,frozen,fit["curve"])
    report["fixed_nuisance"]=assess(rows,frozen_prices,favorite)
    correction=Correction(native,settings,train,fit["pilot"])
    with Pricer(native,settings.backend,settings.threads,train,order=32,dense=True) as engine:
        train_raw=engine.price(fit["physical"])
    free=[]
    for core,params in zip(train_raw,fit["physical"]):
        separate=correction.fit(core,key[1])
        free.append(predict(native,settings,rows,[params],separate)[0])
    free=np.stack(free)
    report["separate_grids"]=assess(rows,free,favorite)
    # Additional structural specification. Only training strikes determine the baskets.
    # Keep the primary comparison and the unconstrained controls regardless of its outcome.
    baskets,series_names=traded_baskets(train)
    moment_curves=[correction.fit(core,key[1],baskets=baskets) for core in train_raw]
    moment_prices=np.stack([predict(native,settings,rows,[p0],c)[0]
                            for p0,c in zip(fit["physical"],moment_curves)])
    moment_train=np.stack([surface_prices(train,v,c) for v,c in zip(train_raw,moment_curves)])
    basket_checks=basket_report(train,baskets,series_names,train_raw,moment_train)
    if any(x["max_replication_error_points"]>1e-3 for x in basket_checks):
        raise ArithmeticError("prix du panier de vanilles différent du prix affine imposé")
    report["variance_baskets"]={"training_baskets":basket_checks,
                                "test":assess(rows,moment_prices,favorite)}
    atomic_json(dst/"courbes_paniers.json",{"speeds":list(speeds),
                "parameters":[r.tolist() for r in fit["physical"]],"curves":moment_curves})
    for label,series_prices in (("surface_commune",p),("paniers",moment_prices)):
        certificate=issue_certificate(rows,series_prices,favorite)
        atomic_json(dst/("certificat_"+label+".json"),certificate)
        report.setdefault("exact_certificates",{})[label]=certificate.get("diagnostic",{"reason":certificate.get("reason")})
    report["precision_required"]=width_resolution(rows,p,favorite)
    report["book_shape_audit"]=shaped_advantage(rows,p,favorite)
    target,days,series,ids=impulse_bucket(rows,speeds)
    focused=[rows[i] for i in ids]
    report["impulse_horizon"]={"target_days":target,"listed_days":days,"series":series,
                               "profiled":assess(focused,p[:,ids],favorite),
                               "own_grid":assess(focused,free[:,ids],favorite),
                               "type":"secondary_maturity_diagnostic"}
    lp_report,intervals,witness_curves,wpr=profile_envelopes(
        native,settings,correction,rows,fit["physical"],fit["curve"],train_raw)
    lp_report["witness_on_reserved_books"]=assess(rows,wpr,favorite)
    report["profile_envelopes"]=lp_report
    table(dst/"enveloppes_individuelles.csv",intervals)
    atomic_json(dst/"temoins_simultanes.json",{"speeds":list(speeds),
                "parameters":[r.tolist() for r in fit["physical"]],"curves":witness_curves,
                "raw_options_sha256":outer.audit["raw_options_sha256"],"diagnostic":lp_report})
    old=prior_prices(native,settings,rows,outer.audit,speeds)
    current_labels=labels(book_masks(rows,p))
    prior_labels=labels(book_masks(rows,old)) if old is not None else None
    if old is not None:
        report["previous"]=assess(rows,old,favorite)
        report["transition_from_previous"]=transitions(prior_labels,current_labels)
        report["variance_baskets"]["transition_from_previous"]=transitions(prior_labels,labels(book_masks(rows,moment_prices)))
    progress.tick(1,"diagnostics de sensibilité et comparaison avec les anciens témoins")
    models={}
    original_panel=ds.bases["day"][0]
    entries=[(name_for(speed),i,fit["curve"],train_p[i],p[i]) for i,speed in enumerate(speeds)]
    entries.extend((name_for(speed).replace("Vanilles_","VanillesPaniers_"),i,moment_curves[i],
                    moment_train[i],moment_prices[i]) for i,speed in enumerate(speeds))
    for name,i,model_curve,training_values,held_predictions in entries:
        params=fit["physical"][i]
        variant=full_variant(native,settings,{"curve":model_curve},train,training_values,params,outer.audit["asof"])
        ref_prices=price_variant(native,settings.backend,settings.threads,original_panel,params,variant,32,True)
        assessed=score_panel(original_panel,ref_prices,name)
        res=shape_checks(assessed)
        if any(res.values()):
            raise ValueError(f"contrôles de forme: {res}")
        reserved_rows=[r for r in assessed if r["test"]]
        if max(abs(np.array([r["price"] for r in reserved_rows])-held_predictions))>1.e-4:
            raise ArithmeticError("les prix exportés diffèrent des prévisions gelées")
        models[name]={"parameters":dict(zip(NAMES,params.tolist())),"expiry_variant":variant,
                      "metrics":summarize(assessed),"skew_test":skews(reserved_rows),"strike_arbitrage_checks":res}
        table(dst/(name+"_prices.csv"),assessed)
    progress.tick(2,"prix individuels et contrôle des surfaces")
    report["preferred_from_training"]=speeds[favorite]
    report["basket_models"]=[name_for(s).replace("Vanilles_","VanillesPaniers_") for s in speeds]
    report["test_skews"]={name:m["skew_test"] for name,m in models.items()}
    testrows=[]
    for i,row in enumerate(rows):
        testrows.append({**row,"price_a":p[0,i],"price_b":p[1,i],"outcome":current_labels[i],
                         "previous_a":old[0,i] if old is not None else None,"previous_b":old[1,i] if old is not None else None,
                         "previous_outcome":prior_labels[i] if old is not None else None,
                         "separate_grid_a":free[0,i],"separate_grid_b":free[1,i],
                         "frozen_nuisance_a":frozen_prices[0,i],"frozen_nuisance_b":frozen_prices[1,i],
                         "witness_a":wpr[0,i],"witness_b":wpr[1,i],
                         "basket_a":moment_prices[0,i],"basket_b":moment_prices[1,i]})
    table(dst/"test_vanilles.csv",testrows)
    table(dst/"train_vanilles.csv",[dict(**r,observed_session=label) for label,data in outer.sessions.items() for r in data])
    report["strong_separation"]=(bool(report["test"]["favorite_preferred_over_entire_box"])
                                 and bool(report["separate_grids"]["favorite_preferred_over_entire_box"]))
    conf={**cfg,"cmd":"discriminer","backend":args.backend,"arch":args.arch,"threads":args.threads,
          "default_model":name_for(speeds[favorite]),"calendar":str(args.calendar.resolve()),"events":str(args.events.resolve())}
    result={"configuration":conf,"dates":{date:{"models":models}},
            "events_sha256":hashlib.sha256(args.events.read_bytes()).hexdigest(),
            "calendar_sha256":hashlib.sha256(args.calendar.read_bytes()).hexdigest()}
    atomic_json(out/"results.json",result)
    atomic_json(out/"discrimination.json",report)
    progress.tick(3,"comparaison de chaque contrat dans sa fourchette d’origine")
    t=report["test"]
    print(f"{t['n']} options | les deux {t['both']} | {speeds[0]:g} seul {t['only_a']} | {speeds[1]:g} seul {t['only_b']} | aucun {t['neither']}")
    print(f"Choix interne {speeds[favorite]:g}/an | préférence sur toute la boîte bid-ask dans les deux calibrages de grille : {report['strong_separation']}")
    pooled=report["exact_certificates"]["paniers"]
    if "lower" in pooled:
        print(f"Paniers | avantage en perte pondérée de la vitesse choisie sous contraintes de forme : [{pooled['lower']:.9f}, {pooled['upper']:.9f}]")
