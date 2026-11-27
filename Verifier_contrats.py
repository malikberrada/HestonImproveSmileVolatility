"""Verify observed bid–ask quotes, contract-level calculations and rational certificates."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from hr.contract_marks import verify_marks, closer_on_interval
from hr.vanilla_certificate import rational
from Verifier_vanilles import is_reserved

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def rawfile(path, expected):
    data=path.read_bytes()
    if path.suffix==".gz":
        data=gzip.decompress(data)
    require(hashlib.sha256(data).hexdigest()==expected,f"empreinte des cotations {path.name}")
    return data


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def category(r,a,b):
    x,y=[r["bid"]<=p<=r["ask"] for p in (a,b)]
    return "both" if x and y else "only_a" if x else "only_b" if y else "neither"


def key(r):
    return r["series"],float(r["K"]),r["cp"]


def check(run,snapshot=None, recompute=False, futures=None):
    report=read(run/"bilan.json")
    fitted=read(run/"calibrage.json")
    raw_rows=read(run/"contrats.json")
    frozen=read(run/"previsions_gelees.json")
    certs=read(run/"certificats_prix.json")
    stamp=report["audit"]
    day=stamp["date"].replace("-","")
    snapshot=snapshot or ROOT/"data"/(day+".csv.gz")
    raw=rawfile(snapshot,stamp["raw_options_sha256"])
    if stamp["raw_futures_sha256"]:
        futures=futures or snapshot.with_name(day+"_futures.csv.gz")
        rawfile(futures,stamp["raw_futures_sha256"])
    for encoding in ("utf-8-sig","cp950"):
        try:
            source=raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("encodage du relevé")
    books={}
    for r in csv.DictReader(io.StringIO(source)):
        if r["契約"].strip()=="TXO" and r["交易時段"].strip()=="一般":
            cp={"買權":"C","賣權":"P"}.get(r["買賣權"].strip())
            books[r["到期月份(週別)"].strip(),float(r["履約價"]),cp]=r
    expected=read(ROOT/"Temoins_optimisation.json").get(stamp["date"]+"/regular")
    if expected and expected["raw_options_sha256"]==stamp["raw_options_sha256"]:
        require({key(r) for r in raw_rows}=={key(r) for r in expected["contracts"] if r["test"]=="True"},"strikes réservés historiques")
    require(digest(frozen)==report["forecast_sha256"],"empreinte des prévisions")
    require(len(raw_rows)==len(set(map(key,raw_rows)))==report["n_test"],"effectif de test")
    seen={key(r):r for r in frozen}
    require(len(seen)==len(frozen),"doublon de prévision")
    require({key(r) for r in frozen if is_reserved(r["series"],r["K"])}==set(map(key,raw_rows)),"partage apprentissage/test")
    cv=fitted["cv_rows"]
    require(len(cv)==len(fitted["cv_basis"])==report["n_cv"] and
            all(not is_reserved(r["series"],r["K"]) for r in cv),"fuite d’un strike de test")
    require(len(set(map(key,cv)))==len(cv) and set(r["fold"] for r in cv)=={0,1,2},"plis internes")
    require(all(k not in r for r in frozen for k in ("bid","ask","mid")),"cotations dans les prévisions gelées")
    hist=Counter()
    for r in raw_rows:
        quote=books[key(r)]
        require(r["bid"]==float(quote["最後最佳買價"]) and r["ask"]==float(quote["最後最佳賣價"]),"fourchette TAIFEX")
        f=seen[key(r)]
        require(all(r[k]==f[k] for k in ("expiry","T","F","D","k","price_a","price_b","weights")),"valorisation gelée")
        require(all(-1e-12<=w<=1+1e-12 for w in f["weights"]) and abs(sum(f["weights"])-1)<1e-10,"poids invalides")
        a,b=r["price_a"],r["price_b"]
        nominal=category(r,a,b)
        require(nominal==r["verdict"],"verdict nominal")
        require(category(r,r["profile_a"],r["profile_b"])==r["baseline"],"témoin profilé")
        require(category(r,r["global_a"],r["global_b"])==r["global_verdict"],"témoin à poids communs")
        hist[nominal]+=1
        for tag,value in (("a",a),("b",b)):
            require(r["min_"+tag]-1e-6<=value<=r["max_"+tag]+1e-6,"prix hors du domaine annoncé")
        if nominal in ("only_a","only_b"):
            inside,outside=(a,b) if nominal=="only_a" else (b,a)
            gap=min(inside-r["bid"],r["ask"]-inside,max(r["bid"]-outside,outside-r["ask"]))
            require(abs(r["margin"]-gap)<1e-11,"marge d’exclusivité incorrecte")
        else:
            require(r["margin"] is None,"marge sans exclusivité")
    for s,certificate in certs.items():
        rows=[r for r in raw_rows if r["series"]==s]
        intervals=(verify_marks(rows,certificate) if certificate is not None else
                   [(rational(r["bid"]),rational(r["ask"])) for r in rows])
        for r,(lo,hi) in zip(rows,intervals):
            require((float(lo),float(hi))==(r["fair_low"],r["fair_high"]),"prix admissibles")
            require(closer_on_interval(r["price_a"],r["price_b"],lo,hi)==r["closer"],"préférence sur l’intervalle")
            historical={name:closer_on_interval(*pair,lo,hi) for name,pair in r["archived_pairs"].items()}
            require(historical==r["archived_closer"],"préférences des calibrages archivés")
            consensus=(r["closer_robust"] if historical and all(c==r["closer_robust"] for c in historical.values()) else
                       "unresolved" if historical else None)
            require(consensus==r["closer_archives"],"préférence commune aux calibrages historiques")
    require(set(certs)=={r["series"] for r in raw_rows},"séries des certificats")
    require(digest([[r["series"],r["expiry"],r["K"],r["cp"],r["bid"],r["ask"]] for r in raw_rows])==report["test_books_sha256"],"empreinte des carnets")
    for tag in ("both","only_a","only_b","neither"):
        require(hist[tag]==report["primary"][tag],"comptage de la comparaison")
    for label in ("robust","closer","closer_robust","closer_archives"):
        require(dict(Counter(str(r[label]) for r in raw_rows))==report[label],"comptage "+label)
    require(sum(r["margin"] is not None and r["margin"]>=r["buffer"] for r in raw_rows)==report["exclusive_with_margin"],"marges")
    require(sum(r["possible_margin"] for r in raw_rows)==report["possible_margin"],"relaxation")
    if recompute:
        import numpy as np
        from types import SimpleNamespace
        from hr.contract_bases import geometry,predict_bases
        from hr.contract_run import freeze
        from hr.contract_robustness import RiskRegion,closer_for_region
        from hr.native import Engine
        settings=SimpleNamespace(backend="cpu",threads=2,order=24)
        targets=[geometry(r) for r in frozen]
        basis=predict_bases(Engine("cpu"),settings,targets,fitted["surfaces"])
        selector,replay=freeze(cv,fitted["cv_basis"],targets,basis)
        region=RiskRegion(selector)
        by_key={key(r):(i,r) for i,r in enumerate(replay)}
        for r in raw_rows:
            j,f=by_key[key(r)]
            require(np.max(np.abs(np.array([f["price_a"]-r["price_a"],f["price_b"]-r["price_b"]])))<=2e-5,
                    "écart de revalorisation CPU")
            reg=region.assess(selector.local_weights(targets[j]),basis[j],r)
            for field in ("min_a","max_a","min_b","max_b","min_center","max_center","min_gap","max_gap","best_edge_a","best_edge_b"):
                x,y=r[field],reg[field]
                require(x==y if x is None or y is None else abs(x-y)<3e-5,"optimisation des bornes "+field)
            require(reg["robust"]==r["robust"] and reg["possible_margin"]==r["possible_margin"],"exclusivité après profilage")
            require(closer_for_region(reg,r["fair_low"],r["fair_high"])==r["closer_robust"],"préférence après profilage")
    print(f"{stamp['date']} | {len(raw_rows)} carnets d’origine vérifiés | deux={hist['both']}, A seul={hist['only_a']}, "
          f"B seul={hist['only_b']}, aucun={hist['neither']} | certificats et prévisions vérifiés")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--futures",type=Path)
    p.add_argument("--recalculer",action="store_true",help="reprice the five base fits and solve the linear programs again using NumPy and SciPy")
    args=p.parse_args()
    check(args.run,args.snapshot,args.recalculer,args.futures)


if __name__=="__main__":
    main()
