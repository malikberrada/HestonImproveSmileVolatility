"""Per-contract recalibration, nested cross-fitting and assessment on the original TXO books."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import market
from .contract_bases import BASIS, geometry, ordered_speeds, predict_bases, train_bases
from .progress import atomic_json
from .vanilla_data import Dataset


def prepare(args,native,progress):
    speeds = ordered_speeds(args.vitesses)
    cfg = {"rate":.02,"window_days":2.,"jump_share":.75,"session":"regular","order":24}
    settings = SimpleNamespace(threads=args.threads,backend=args.backend,**cfg)
    path = args.snapshot.with_name(args.snapshot.name.split(".")[0][:8]+"_futures.csv.gz")
    futures = args.futures or (path if path.is_file() else None)
    ds = Dataset(args.snapshot,futures,market.official_expiries(args.calendar),market.load_events(args.events),cfg)
    internal,prices,folds = [],[],[]
    for j in range(3):
        progress.stage(f"Recalibrage interne {j+1}/3",1,"deux vitesses, mêmes strikes exclus des deux séances")
        sample = ds.sample(j)
        model = train_bases(native,settings,sample.sessions,speeds)
        basis = predict_bases(native,settings,[geometry(r) for r in sample.validation],model)
        internal.extend(dict(r,fold=j) for r in sample.validation)
        prices.extend(basis.tolist())
        folds.append({"counts":{k:len(v) for k,v in sample.sessions.items()},"diagnostics":model["diagnostics"]})
        progress.tick(1,"prévisions hors pli enregistrées")
    progress.stage("Recalibrage des cinq variantes sur les strikes d’apprentissage",1)
    outer = ds.sample(None)
    model = train_bases(native,settings,outer.sessions,speeds)
    panel = ds.bases["day"][0]
    contract_definitions = [geometry(r) for r in panel]
    target_prices = predict_bases(native,settings,contract_definitions,model)
    progress.tick(1,"surfaces et paramètres estimés")
    return {"speeds":list(speeds),"internal":internal,"cv_basis":prices,"folds":folds,"model":model,
            "contracts":contract_definitions,"outer_basis":target_prices.tolist(),"books":panel,
            "audit":outer.audit,"train_counts":{k:len(v) for k,v in outer.sessions.items()}}


def freeze(internal, cv_basis, targets, basis):
    from .contract_select import Selector, enforce_shape
    selector=Selector(internal,cv_basis)
    local_info=[selector.choose(r) for r in targets]
    local=np.array([entry[0] for entry in local_info])
    final,keep,prices=enforce_shape(targets,basis,local)
    frozen=[{**r,"price_a":float(p[0]),"price_b":float(p[1]),"weights":w.tolist(),
             "local_weights":v.tolist(),"local_share":float(lam),"eligible":audit["eligible"]}
            for r,p,w,v,lam,(_,audit) in zip(targets,prices,final,local,keep,local_info)]
    return selector,frozen


def old_prices(rows,audit,speeds):
    import csv
    if speeds!=[104.8,120.]:
        return {}
    root=Path(__file__).resolve().parents[1]
    day=audit["date"]
    run=root/"reference_vanilles"/day.replace("-","")
    if not (run/"discrimination.json").is_file():
        return {}
    from .reproduction import load
    prior=load(run/"discrimination.json")
    if (audit["asof"],audit["raw_options_sha256"],audit["raw_futures_sha256"])!=(prior["asof"],prior["snapshot_sha256"],prior["futures_sha256"]):
        return {}
    with (run/day/"test_vanilles.csv").open(encoding="utf-8",newline="") as f:
        previous={(r["series"],float(r["K"]),r["cp"]):r for r in csv.DictReader(f)}
    output={}
    for i,r in enumerate(rows):
        p=previous[r["series"],r["K"],r["cp"]]
        if (float(p["bid"]),float(p["ask"]))!=(r["bid"],r["ask"]):
            raise ValueError("le carnet archivé diffère du carnet de test")
        output[i]={}
        for stem in ("previous","price","witness","separate_grid","basket","frozen_nuisance"):
            if p[stem+"_a"]:
                output[i][stem]=[float(p[stem+"_a"]),float(p[stem+"_b"])]
    return output


def save_csv(path, rows, speeds):
    import csv
    names={"both":"les deux","only_a":f"{speeds[0]:g} seul".replace(".",","),
           "only_b":f"{speeds[1]:g} seul".replace(".",","),"neither":"aucun","unresolved":"indéterminé",
           "a":f"{speeds[0]:g}".replace(".",","),"b":f"{speeds[1]:g}".replace(".",",")}
    fields=[("expiry","Échéance"),("series","Série TXO"),("cp","Type"),("K","Strike"),("bid","Bid TAIFEX"),
            ("ask","Ask TAIFEX"),("price_a",f"Prix {speeds[0]:g}/an"),("price_b",f"Prix {speeds[1]:g}/an"),
            ("verdict","Dans le carnet"),("previous","Verdict du calibrage initial"),("baseline","Verdict surface commune"),
            ("margin","Marge d’exclusivité en points"),("buffer","Marge requise en validation"),
            ("robust","Exclusivité sur tous les recalibrages admissibles"),("fair_low","Borne basse du prix compatible"),
            ("fair_high","Borne haute du prix compatible"),("closer","Plus proche pour tout prix compatible"),
            ("closer_robust","Plus proche pour tout prix et recalibrage admis"),
            ("closer_archives","Préférence également commune aux variantes archivées disponibles"),("min_a","Prix minimum A"),
            ("max_a","Prix maximum A"),("min_b","Prix minimum B"),("max_b","Prix maximum B"),
            ("global_a","Prix A avec poids globaux"),("global_b","Prix B avec poids globaux"),
            ("global_verdict","Verdict avec poids globaux"),("global_local_ok","Poids globaux admis dans le voisinage"),
            ("possible_margin","Exclusivité avec marge possible a posteriori dans la relaxation"),
            ("stability","Plis omis un à un donnant le même verdict sur 3")]
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f,delimiter=";")
        writer.writerow([k for _,k in fields]+["Source des cotations","Licence des cotations"])
        for row in rows:
            def display(value):
                if value is None: return ""
                if isinstance(value,(bool,np.bool_)): return "oui" if value else "non"
                if isinstance(value,str): return names.get(value,value)
                return str(value).replace(".",",")
            writer.writerow([display(row.get(k)) for k,_ in fields]+[
                "Securities and Futures Bureau / Taiwan Futures Exchange. https://data.gov.tw/en/datasets/11320",
                "Open Government Data License, version 1.0 (Taiwan). https://data.gov.tw/en/license"])


def finish(data,out,progress):
    from collections import Counter
    from .contract_select import classifications, edge_buffer, RISK_FACTOR, GRID_STEPS
    from .contract_robustness import RiskRegion, mark_projection, closer_for_region
    from .contract_marks import verify_marks, closer_on_interval
    from .report import score_panel, shape_checks, skews
    from .vanilla_certificate import rational
    from .vanilla_scores import digest, assess
    out.mkdir(parents=True,exist_ok=True)
    internal=data["internal"]
    cv=np.array(data["cv_basis"])
    basis=np.array(data["outer_basis"])
    targets=data["contracts"]
    speeds=data["speeds"]
    progress.stage("Choix local et raccord en strike",1,"carnets réservés masqués")
    selector,frozen=freeze(internal,cv,targets,basis)
    # Persist the complete strip before consulting any reserved book for assessment.
    calibration={"speeds":speeds,"surfaces":data["model"],"cv_rows":internal,"cv_basis":data["cv_basis"],
                 "folds":data["folds"],"train_counts":data["train_counts"],"basis_names":list(BASIS)}
    atomic_json(out/"calibrage.json",calibration)
    atomic_json(out/"previsions_gelees.json",frozen)
    progress.tick(1,"prévisions gelées")
    ids=[i for i,r in enumerate(data["books"]) if r["test"]]
    rows=[data["books"][i] for i in ids]
    p=np.array([[frozen[i]["price_a"],frozen[i]["price_b"]] for i in ids])
    labels=classifications(rows,p)
    ref=basis[ids,:,0]
    reference_labels=classifications(rows,ref)
    books=digest([[r["series"],r["expiry"],r["K"],r["cp"],r["bid"],r["ask"]] for r in rows])
    original=old_prices(rows,data["audit"],speeds)
    global_w,global_info=selector.choose()
    global_p=basis[ids]@global_w
    global_labels=classifications(rows,global_p)
    global_index=int(np.flatnonzero((selector.weights==global_w).all(axis=1))[0])
    leave_labels=[]
    for fold in range(3):
        mask=np.array([r["fold"]!=fold for r in internal])
        _,strips=freeze([r for r,ok in zip(internal,mask) if ok],cv[mask],targets,basis)
        leave_labels.append(classifications(rows,np.array([[strips[i]["price_a"],strips[i]["price_b"]] for i in ids])))
    certs, bounds = {},{}
    for series in sorted({r["series"] for r in rows}):
        subset=[i for i,r in enumerate(rows) if r["series"]==series]
        strip=[rows[i] for i in subset]
        certs[series]=mark_projection(strip)
        band=(verify_marks(strip,certs[series]) if certs[series] is not None else
              [(rational(r["bid"]),rational(r["ask"])) for r in strip])
        bounds.update(zip(subset,band))
    atomic_json(out/"certificats_prix.json",certs)
    progress.stage("Profil des prix et demi-vies par contrat",len(rows),"budgets globaux et locaux symétriques")
    records=[]
    region=RiskRegion(selector)
    buffers=edge_buffer(rows)
    for i,(j,r,x,y,label,baseline,buf) in enumerate(zip(ids,rows,p[:,0],p[:,1],labels,reference_labels,buffers)):
        proximity=selector.local_weights(targets[j])
        check=region.assess(proximity,basis[j],r)
        local_risk_global=selector.risk(proximity)
        global_ok_here=selector.within(local_risk_global)[global_index]
        l,u=bounds[i]
        bid,ask=r["bid"],r["ask"]
        clearance=None
        if label in ("only_a","only_b"):
            inside,other=(x,y) if label=="only_a" else (y,x)
            clearance=float(min(inside-bid,ask-inside,max(bid-other,other-ask)))
        legacy=original.get(i,{})
        prev=classifications([r],np.array(legacy["previous"])[None,:])[0] if "previous" in legacy else None
        flexible=classifications([r],np.array(legacy["witness"])[None,:])[0] if "witness" in legacy else None
        region_closer=closer_for_region(check,l,u)
        comparisons={k:closer_on_interval(pair[0],pair[1],l,u) for k,pair in legacy.items()}
        consensus=(region_closer if comparisons and all(c==region_closer for c in comparisons.values()) else
                   "unresolved" if comparisons else None)
        z={**r,"price_a":x,"price_b":y,"verdict":str(label),"baseline":str(baseline),"previous":prev,
           "profile_a":ref[i,0],"profile_b":ref[i,1],"flexible_witness":flexible,
           "global_a":global_p[i,0],"global_b":global_p[i,1],"global_verdict":str(global_labels[i]),"global_local_ok":bool(global_ok_here),
           "buffer":float(buf),"margin":clearance,**check,"fair_low":float(l),"fair_high":float(u),
           "closer":closer_on_interval(x,y,l,u),"closer_raw":closer_on_interval(x,y,rational(bid),rational(ask)),
           "closer_robust":region_closer,"closer_archives":consensus,"archived_pairs":legacy,"archived_closer":comparisons,
           "stability":sum(int(leave[i]==label) for leave in leave_labels),
           "fold_omissions":[str(leave[i]) for leave in leave_labels],"weights":frozen[j]["weights"]}
        records.append(z)
        progress.tick(i+1,r["series"]+" "+r["cp"]+" "+format(r["K"],"g"))
    def counts(field, subset=records):
        return dict(Counter(str(r[field]) for r in subset))
    def overview(pair):
        s=assess(rows,pair.T,0)
        return {k:s[k] for k in ("n","both","only_a","only_b","neither","coverage","rmse_points","mean_distance_to_book_points")}
    old25=[r for r in records if r["previous"]=="both"]
    shape={}
    for h,tag in enumerate(("a","b")):
        full=score_panel(data["books"],[r["price_"+tag] for r in frozen],tag)
        shape[tag]=shape_checks(full)
        if any(shape[tag].values()):
            raise ValueError("échec du contrôle indépendant des strikes")
    report={"audit":data["audit"],"basis_names":list(BASIS),"speeds":speeds,"half_days":[365*math.log(2)/s for s in speeds],
            "risk_factor":RISK_FACTOR,"simplex_divisions":GRID_STEPS,"num_candidates":len(selector.weights),"n_cv":len(internal),
            "n_test":len(rows),"forecast_sha256":digest(frozen),"test_books_sha256":books,"train_counts":data["train_counts"],
            "primary":overview(p),"baseline":overview(ref),"global_weights":global_w.tolist(),"global":overview(global_p),
            "global_choice":global_info,"shape":shape,"original_both":counts("verdict",old25),
            "original_both_possible_margin":sum(bool(r["possible_margin"]) for r in old25),
            "closer":counts("closer"),"closer_raw":counts("closer_raw"),"closer_robust":counts("closer_robust"),
            "closer_archives":counts("closer_archives"),
            "robust":counts("robust"),"possible_margin":sum(bool(r["possible_margin"]) for r in records),
            "exclusive_with_margin":sum(r["margin"] is not None and r["margin"]>=r["buffer"] for r in records),
            "by_series":{s:counts("verdict",[r for r in records if r["series"]==s]) for s in sorted({r["series"] for r in rows})},
            "skews":{tag:skews(score_panel(rows,pr,tag)) for tag,pr in (("local_a",p[:,0]),("local_b",p[:,1]),
                                                                         ("profile_a",ref[:,0]),("profile_b",ref[:,1]))},
            "mark_certificates":{k:v is not None for k,v in certs.items()}}
    atomic_json(out/"contrats.json",records)
    atomic_json(out/"bilan.json",report)
    save_csv(out/"Contrats_TXO.csv",records,speeds)
    print(f"{len(rows)} contrats | {speeds[0]:g} seul {sum(labels=='only_a')} | {speeds[1]:g} seul {sum(labels=='only_b')} | "
          f"les deux {sum(labels=='both')} | aucun {sum(labels=='neither')}",flush=True)
    return report


def run_contracts(args,native,out,progress):
    return finish(prepare(args,native,progress),out,progress)
