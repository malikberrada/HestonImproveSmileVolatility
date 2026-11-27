import csv
import hashlib
import json
import math
from datetime import datetime, time, timedelta
from pathlib import Path

from .market import ROOT, TW, YEAR, event_exposure, load_events
from .native import NAMES
from .report import iv, table


def price_file(native, args, out, progress):
    run = json.loads(args.fit.read_text(encoding="utf-8"))
    day = args.fit_date or max(run["dates"])
    models = run["dates"][day]["models"]
    if args.model is not None:
        model = args.model
    elif run["configuration"].get("default_model") in models:
        model = run["configuration"]["default_model"]
    elif "EtenduLimite" in models:
        model = "EtenduLimite"
    elif "EtenduSkewReduit" in models:
        model = "EtenduSkewReduit"
    else:
        model = "EtenduEcheances" if "EtenduEcheances" in models else "EtenduReg"
    fitted = models[model]
    p = fitted["parameters"]
    cfg = run["configuration"]
    expected = run["events_sha256"]
    if args.events is None:
        matches = [
            path
            for path in (Path(cfg["events"]), ROOT / "data" / "events.csv")
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected
        ]
        if not matches:
            raise ValueError("fournir le calendrier des annonces du calibrage avec --events")
        eventfile = matches[0]
    else:
        eventfile = args.events
    same_events = hashlib.sha256(eventfile.read_bytes()).hexdigest() == expected
    events = load_events(eventfile)
    with args.contracts.open(encoding="utf-8-sig", newline="") as f:
        inputs = list(csv.DictReader(f))
    if not inputs:
        raise ValueError("fichier de contrats vide")
    progress.stage("Lecture des contrats à valoriser", len(inputs))
    panel = []
    for i, r in enumerate(inputs, 1):
        start, end = (datetime.fromisoformat(r[k]) for k in ("asof", "expiry"))
        if (
            start.tzinfo is None
            or end.tzinfo is None
            or end <= start
            or str(start.astimezone(TW).date()) != day
        ):
            raise ValueError(f"contrat {i} : échéance future, fuseaux et date du calibrage requis")
        if cfg.get("session") == "night" and start.astimezone(TW).time().replace(
            tzinfo=None
        ) != time(5, 0):
            raise ValueError("un calibrage nocturne valorise à 05 h à Taipei")
        t = (end - start).total_seconds() / YEAR
        f, k = float(r["forward"]), float(r["strike"])
        side = r["side"].upper()
        discount = float(r["discount"]) if r.get("discount") else math.exp(-cfg["rate"] * t)
        if not all(math.isfinite(x) and x > 0 for x in (f, k, discount)) or side not in ("C", "P"):
            raise ValueError(f"contrat {i} invalide")
        variant = fitted.get("expiry_variant", {})
        if variant.get("family") == "short_limit" and t < variant["short"]["T1"]:
            # The bridge conditions on the digital and terminal affine law at the calibration instant.
            reference = datetime.fromisoformat(variant["anchor_asof"])
            anchor_end = start + timedelta(seconds=variant["short"]["T1"] * YEAR)
            exposure = event_exposure(start, anchor_end, events, cfg["window_days"], cfg["jump_share"])
            if start != reference or abs(exposure-variant["short"]["anchor_exposure"]) > 1e-12:
                raise ValueError("le raccord court exige le même instant de valorisation et la même exposition au premier terme ; recalibrer pour ce scénario")
        a = event_exposure(start, end, events, cfg["window_days"], cfg["jump_share"])
        panel.append(
            {"F": f, "K": k, "T": t, "k": math.log(k / f), "D": discount, "exposure": a, "cp": side}
        )
        if i % 250 == 0 or i == len(inputs):
            progress.tick(i, r.get("id", str(i)))
    result = []
    progress.stage("Valorisation native", len(panel), "lots de 1 024 contrats")
    for start in range(0, len(panel), 1024):
        chunk = panel[start : start + 1024]
        from .by_expiry import price_variant
        variant = fitted.get("expiry_variant", {"family": "identity"})
        vals = price_variant(native, args.backend, args.threads, chunk, [p[n] for n in NAMES],
                             variant, max(32, cfg["order"]), True)
        for j, (r, value) in enumerate(zip(chunk, vals), start):
            result.append(
                dict(
                    **inputs[j],
                    model=model,
                    fit_date=day,
                    price_points=float(value),
                    implied_vol=iv(r, value),
                    event_exposure=r["exposure"],
                    events_match_fit=same_events,
                )
            )
        progress.tick(start + len(vals), f"{len(result)} prix calculés", force=True)
    table(out / "valuation.csv", result)
    print(f"{len(result)} contrat(s) valorisé(s) dans {out / 'valuation.csv'}", flush=True)
