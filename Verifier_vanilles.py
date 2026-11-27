"""Recalculer la sélection, les comptes et les certificats sur les cotations TAIFEX d’origine."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from hr.vanilla_certificate import verify_certificate

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def insist(ok,reason):
    if not ok:
        raise ValueError(reason)


def is_reserved(series,k):
    s=f"TXO-split-v1/{series}/{float(k):.8f}".encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8],"little")%5 == 0


def check_training_selection(path,report):
    groups=defaultdict(list)
    for r in records(path):
        insist(not is_reserved(r["series"],r["K"]),"strike de test en validation interne")
        groups[r["scheme"],float(r["share"])].append(r)
    ranking=[]
    for (scheme,share),block in groups.items():
        sizes=Counter(r["series"] for r in block)
        total=sum(min(8,n) for n in sizes.values())
        risk=[0.,0.]
        coverage=[0.,0.]
        union=0.
        for row in block:
            n=sizes[row["series"]]
            w=min(8,n)/(total*n)
            bid,ask,mid,scale=map(float,[row[k] for k in ("bid","ask","mid","scale")])
            inside=[]
            for i,key in enumerate(("price_a","price_b")):
                value=float(row[key])
                u=(value-mid)/scale
                risk[i]+=w*2*u*u/(math.hypot(1,u)+1)
                inside.append(bid<=value<=ask)
                coverage[i]+=w*inside[-1]
            union+=w*any(inside)
        winner=0 if risk[0]<=risk[1] else 1
        ranking.append(((risk[0]+risk[1])/2,coverage[winner]-coverage[1-winner],union,scheme,share,winner))
    cutoff=1.05*min(v[0] for v in ranking)+1e-12
    selected=min((v for v in ranking if v[0]<=cutoff),key=lambda v:(-v[1],-v[2],v[0],v[3],v[4]))
    chosen=report["chosen"]
    insist((chosen["scheme"],chosen["share"],chosen["favorite"])==selected[3:],"sélection interne différente")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--repricer",action="store_true",help="revaloriser les surfaces avec le moteur NumPy installé")
    args=parser.parse_args()
    d=read(args.run/"discrimination.json")
    check_training_selection(args.run/"validation_interne.csv",d)
    day=d["asof"][:10]
    snap=args.snapshot or ROOT/"data"/(day.replace("-","")+".csv.gz")
    raw=gzip.decompress(snap.read_bytes()) if snap.suffix==".gz" else snap.read_bytes()
    insist(hashlib.sha256(raw).hexdigest()==d["snapshot_sha256"],"capture différente")
    directory=args.run/day
    for encoding in ("utf-8-sig","cp950"):
        try:
            text=raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    raw_books={}
    for r in csv.DictReader(io.StringIO(text)):
        if r["契約"].strip()=="TXO" and r["交易時段"].strip()=="一般":
            cp={"買權":"C","賣權":"P"}.get(r["買賣權"].strip())
            raw_books[r["到期月份(週別)"].strip(),float(r["履約價"]),cp]=r
    rows=records(directory/"test_vanilles.csv")
    keys={(r["series"],float(r["K"]),r["cp"]) for r in rows}
    insist(len(keys)==len(rows)==d["test"]["n"],"doublon ou effectif différent")
    archive=read(ROOT/"Temoins_optimisation.json").get(day+"/regular")
    if archive and archive["raw_options_sha256"]==d["snapshot_sha256"]:
        expected={(r["series"],r["K"],r["cp"]) for r in archive["contracts"] if r["test"]=="True"}
        insist(keys==expected,"panel de test différent du panel historique")
    def digest(value):
        raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()
    frozen=read(directory/"previsions_gelees.json")
    insist(digest(frozen)==d["test_forecasts_sha256"] and len(frozen)==len(rows),"empreinte des prévisions")
    canonical=[]
    for r,v in zip(rows,frozen):
        insist((r["series"],r["expiry"],float(r["K"]),r["cp"],float(r["price_a"]),float(r["price_b"]))==
               (v["series"],v["expiry"],v["K"],v["cp"],v["a"],v["b"]),"prévision différente du gel")
        canonical.append([r["series"],r["expiry"],float(r["K"]),r["cp"],float(r["bid"]),float(r["ask"])])
    insist(digest(canonical)==d["test_books_sha256"],"empreinte des fourchettes")
    train=records(directory/"train_vanilles.csv")
    insist(all(not is_reserved(r["series"],r["K"]) for r in train),"strike réservé dans le train")
    for row in rows:
        series,k,cp=row["series"],float(row["K"]),row["cp"]
        insist(is_reserved(series,k),"clé de réservation différente")
        source=raw_books[series,k,cp]
        insist(float(row["bid"])==float(source["最後最佳買價"]) and float(row["ask"])==float(source["最後最佳賣價"]),
               "fourchette de test modifiée")
    favorite=d["chosen"]["favorite"]
    for stem,name,stats in (("price","surface_commune",d["test"]),("basket","paniers",d["variance_baskets"]["test"])):
        prices=[[float(r[stem+"_"+c]) for r in rows] for c in ("a","b")]
        counts=Counter()
        for i,row in enumerate(rows):
            a,b=[float(row["bid"])<=p[i]<=float(row["ask"]) for p in prices]
            counts["both" if a and b else "only_a" if a else "only_b" if b else "neither"]+=1
        insist(all(counts[k]==stats[k] for k in ("both","only_a","only_b","neither")),"comptage incohérent")
        c=read(directory/("certificat_"+name+".json"))
        if c["verified"]:
            verdict=verify_certificate(rows,prices,favorite,c)
            print(f"{name} | borne exacte arrondie [{verdict['lower']:.9f}, {verdict['upper']:.9f}]")
            expected=d["exact_certificates"][name]
            insist(all(verdict[k]==expected[k] for k in ("lower","upper","both_rankings_possible","certified_preference_for_selected")),
                   "certificat incompatible avec le rapport")
        else:
            print(f"{name} | {c['reason']}")
    if args.repricer:
        import numpy as np
        from hr.by_expiry import price_variant
        from hr.marginals import surface_prices
        from hr.native import Engine, NAMES, Pricer
        native=Engine("cpu")
        panel=[{**r,**{k:float(r[k]) for k in ("F","D","K","T","k","exposure")}} for r in rows]
        fit=read(args.run/"results.json")["dates"][day]["models"]
        for name,model in fit.items():
            col="basket_" if name.startswith("VanillesPaniers_") else "price_"
            key=col+("a" if model["parameters"]["kappa_f"]==d["speeds"][0] else "b")
            pp=price_variant(native,"cpu",2,panel,[model["parameters"][n] for n in NAMES],model["expiry_variant"],32,True)
            insist(max(abs(pp-[float(r[key]) for r in rows]))<1.e-4,"modèle exporté différent des prix mesurés")
        other=read(directory/"temoins_simultanes.json")
        with Pricer(native,"cpu",2,panel,order=32,dense=True) as core:
            samples=core.price(other["parameters"])
        for c,curve,p0 in zip(("a","b"),other["curves"],samples):
            predicted=surface_prices(panel,p0,curve)
            insist(np.max(abs(predicted-[float(r["witness_"+c]) for r in rows]))<1.e-4,"témoin simultané différent")
    print(f"{day} | {len(rows)} fourchettes de test vérifiées sur le fichier brut | {len(train)} vanilles d’apprentissage")


if __name__=="__main__":
    main()
