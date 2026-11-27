"""Vanilla-only training panels with a fixed external strike split across sessions."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass


from . import market
from .expiry_clock import group_folds, option_records
from .progress import Silent


@dataclass
class Sample:
    sessions: dict
    validation: list
    audit: dict
    enrichment: dict


def fold_assignment(path, panels):
    # A strike has the same role in calls, puts and both sessions.
    assignment = {}
    pinned = set()
    for panel, audit in panels:
        train = [r for r in panel if not r["test"]]
        local, anchors = group_folds(path, train, audit)
        for series, strikes in anchors.items():
            pinned.update((series, k) for k in strikes)
        per_series = defaultdict(list)
        for r in train:
            per_series[r["series"]].append(r["K"])
        for series, strikes in per_series.items():
            if len(strikes) == 1:
                pinned.add((series, strikes[0]))
        for key, index in local.items():
            assignment.setdefault(key, index)
    assignment.update(dict.fromkeys(pinned, -1))
    return assignment


def parity_panel(raw_records, train, audit, fold, assignments):
    if any(r["test"] or market.reserved(r["series"], r["K"]) for r in train):
        raise ValueError("strike réservé dans les cotations d’apprentissage")
    originals = {(r["series"], r["K"]): dict(r) for r in train}
    examples = {r["series"]: r for r in train}
    pairs = defaultdict(dict)
    for series, k, row in raw_records:
        if series not in examples or market.reserved(series, k):
            continue
        if fold is not None and assignments.get((series, k), market.inner_fold_id(series,k)) == fold:
            continue
        bid, ask = market.num(row[market.BID]), market.num(row[market.ASK])
        if not market.book(bid,ask):
            continue
        cp = {"買權": "C", "賣權": "P"}.get(row["買賣權"].strip())
        if cp:
            pairs[series,k][cp] = (bid,ask,market.num(row["成交量"]))
    # Dispersion of training parity intervals from the fixed forward, augmented by own quote widths.
    errors = defaultdict(list)
    for (series,k), books in pairs.items():
        if set(books) != {"C","P"}:
            continue
        ref = examples[series]
        D, F = ref["D"], ref["F"]
        c, p = books["C"], books["P"]
        left, right = k+(c[0]-p[1])/D, k+(c[1]-p[0])/D
        half = (right-left)/2
        errors[series].append((abs((right+left)/2-F)+half, 1/max(2.,2*half)**2))
    padding = {}
    for series, values in errors.items():
        if len(values) >= 3:
            half, weights = zip(*values)
            padding[series] = examples[series]["D"]*market.weighted_median(half,weights)
    counts = Counter(direct=len(originals))
    for (series,k), sides in sorted(pairs.items()):
        ref = examples[series]
        F, D = ref["F"], ref["D"]
        logk = math.log(k/F)
        cp = "C" if k >= F else "P"
        opposite = sides.get("P" if cp == "C" else "C")
        if opposite is None or not (opposite[2] > 0) or series not in padding or abs(logk) > .25:
            continue
        shift = D*(F-k)*(1 if cp == "C" else -1)
        low = opposite[0] + shift - padding[series]
        high = opposite[1] + shift + padding[series]
        direct = originals.get((series,k))
        if direct:
            a, b = max(low, direct["bid"]), min(high,direct["ask"])
            if a > b:
                counts["inconsistent_parity_intervals"] += 1
                continue
            if a == direct["bid"] and b == direct["ask"]:
                continue
            counts["tightened_training_intervals"] += 1
        else:
            a, b = low, high
            if not market.book(a,b) or b-a > .60*(b+a)/2 or a >= D*min(k,F):
                continue
            counts["new_parity_only"] += 1
        mid = (a+b)/2
        originals[series,k] = dict(direct or ref, K=k, k=logk, cp=cp, bid=a, ask=b, mid=mid,
                                   scale=max((b-a)/2, market.tick(mid), .0001*F),
                                   volume=direct["volume"] if direct else opposite[2], test=False)
    return list(originals.values()), {**counts,"total":len(originals),"parity_padding_points":padding}


class Dataset:
    def __init__(self, opt, fut, calendar, events, cfg):
        self.opt = opt
        self.args = (opt, fut, calendar, events, cfg["rate"], cfg["window_days"], cfg["jump_share"], Silent())
        self.bases = {}
        self.records = {}
        self.bases["day"] = market.make_panel(*self.args,session="regular")
        # A valid after-hours panel may be unavailable when no forward can be recovered.
        try:
            self.bases["night"] = market.make_panel(*self.args,session="night")
        except ValueError as exc:
            if "aucune échéance exploitable" not in str(exc):
                raise
        for key in self.bases:
            self.records[key] = list(option_records(opt, "regular" if key=="day" else "night"))
        self.assign = fold_assignment(opt,list(self.bases.values()))

    def sample(self, fold):
        sessions, enrichment = {}, {}
        validation = []
        for key, base in self.bases.items():
            if fold is None:
                panel, audit = base
            else:
                panel, audit = market.make_panel(*self.args, inner_fold=fold, fold_map=self.assign,
                                                 session="regular" if key=="day" else "night")
            train = [r for r in panel if not r["test"]]
            if key == "day":
                validation = [r for r in panel if r["test"]]
            if train:
                sessions[key], enrichment[key] = parity_panel(self.records[key], train, audit, fold, self.assign)
        if "day" not in sessions or not validation:
            raise ValueError("pli sans apprentissage ou évaluation de jour")
        return Sample(sessions, validation, self.bases["day"][1], enrichment)
