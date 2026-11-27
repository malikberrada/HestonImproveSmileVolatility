"""Monotone deterministic time changes of the two independent affine factors."""

from collections import defaultdict
from contextlib import ExitStack
import hashlib
import math

import numpy as np
from scipy.optimize import least_squares

from . import market
from .native import Pricer


PENALTIES = (0.03, 0.3, 3.0)
MARK_WEIGHTS = (0.0, 0.25, 1.0, 4.0, 16.0)
OPTIONS = tuple((p, m) for p in PENALTIES for m in MARK_WEIGHTS)


def clock_scales(times, clock):
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise ValueError("temps optionnel strictement positif requis")
    knots = np.asarray(clock["times"], dtype=float)
    rates = np.asarray(clock["rates"], dtype=float)
    if (
        not len(knots)
        or rates.shape != (len(knots), 2)
        or not np.isfinite(rates).all()
        or not np.isfinite(knots).all()
        or np.any(np.diff(np.r_[0.0, knots]) <= 0)
        or np.any(rates <= 0)
    ):
        raise ValueError("horloges invalides")
    left = np.r_[0.0, knots[:-1]]
    durations = np.clip(times[:, None] - left, 0, knots - left)
    # Beyond the last observation, both clocks revert to unit forward speed.
    return (durations @ rates + np.maximum(0, times - knots[-1])[:, None]) / times[:, None]


def scale_factors(physical, scales):
    scales = np.atleast_2d(scales)
    result = np.repeat(np.asarray(physical)[None, :], len(scales), axis=0)
    for col, start in enumerate((0, 5)):
        result[:, start : start + 4] *= scales[:, col, None]
    return result


def clock_prices(native, backend, threads, rows, physical, clock, order=24, dense=False):
    out = np.empty(len(rows))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["T"]].append(i)
    times = sorted(groups)
    for t, scale in zip(times, clock_scales(times, clock)):
        ix = groups[t]
        with Pricer(
            native, backend, threads, [rows[i] for i in ix], order=order, dense=dense
        ) as engine:
            out[ix] = engine.price(scale_factors(physical, scale))[0]
    return out


def option_records(source, session="regular"):
    # Ignore every field at an external strike before using any quote or settlement value.
    data, _ = market.read_snapshot(source)
    for r in market.rows(data):
        if (
            r["契約"].strip() != "TXO"
            or r[market.SESSION].strip() != {"regular": "一般", "night": "盤後"}[session]
        ):
            continue
        series = r[market.SERIES].strip()
        k = market.num(r["履約價"])
        if math.isfinite(k) and k > 0 and not market.reserved(series, k):
            yield series, k, r


def group_folds(source, train, audit):
    session = audit.get("trading_session", "regular")
    eligible = defaultdict(set)
    pairs = defaultdict(lambda: defaultdict(set))
    for r in train:
        eligible[r["series"]].add(r["K"])
    for series, k, r in option_records(source, session):
        if series in eligible and market.book(market.num(r[market.BID]), market.num(r[market.ASK])):
            pairs[series][k].add(r["買賣權"].strip())

    def key(series, k):
        return hashlib.sha256(f"TXO-clock-cv-v1/{series}/{k:.8f}".encode()).digest()

    result = {}
    pinned = {}
    for meta in audit["series"]:
        series = meta["series"]
        if series not in eligible:
            continue
        ks = sorted(
            (k for k, sides in pairs[series].items() if sides == {"買權", "賣權"}),
            key=lambda v: key(series, v),
        )
        keep = (
            set(ks[:3]) if meta.get("matched_futures_settlement") is None and len(ks) < 7 else set()
        )
        pinned[series] = sorted(keep)
        result.update({(series, k): -1 for k in keep})
        ordered = sorted(eligible[series] - keep, key=lambda v: key(series, v))
        for i, k in enumerate(ordered):
            result[series, k] = i % 3
    return result, pinned


def settlement_rows(source, train, fold_map=None, fold=None, session="regular"):
    if session == "night":
        return []
    by_series = {r["series"]: r for r in train}
    strikes = defaultdict(set)
    for row in train:
        strikes[row["series"]].add(row["K"])
    support = {series: (min(ks), max(ks)) for series, ks in strikes.items() if len(ks) >= 2}
    by_time = defaultdict(list)
    for series, k, r in option_records(source, session):
        if series not in support or not support[series][0] <= k <= support[series][1]:
            continue
        if fold is not None and fold_map.get((series, k), market.inner_fold_id(series, k)) == fold:
            continue
        ref = by_series[series]
        f = ref["F"]
        logk = math.log(k / f)
        cp = "C" if k >= f else "P"
        if r["買賣權"].strip() != ("買權" if cp == "C" else "賣權") or abs(logk) > 0.25:
            continue
        mark = market.num(r["結算價"])
        if not math.isfinite(mark) or not 0 < mark < ref["D"] * min(f, k):
            continue
        by_time[ref["T"]].append(
            dict(
                series=series,
                K=k,
                k=logk,
                cp=cp,
                mid=mark,
                F=f,
                D=ref["D"],
                T=ref["T"],
                exposure=ref["exposure"],
            )
        )
    samples = []
    for group in by_time.values():
        ordered = sorted(group, key=lambda r: r["k"])
        # Cap clustering of administrative marks and use one equal-weight term per maturity.
        ids = np.round(np.linspace(0, len(ordered) - 1, min(41, len(ordered)))).astype(int)
        samples.extend(ordered[i] for i in ids)
    return samples


class ClockFit:
    def __init__(self, native, args, train, marks, physical):
        self.geometry = ExitStack()
        self.physical = np.asarray(physical)
        self.times = np.array(sorted({r["T"] for r in train}))
        previous = np.r_[0.0, self.times[:-1]]
        self.durations = (
            np.clip(self.times[:, None] - previous, 0, self.times - previous) / self.times[:, None]
        )
        self.groups = []
        try:
            for t in self.times:
                obs = [r for r in train if r["T"] == t]
                aux = [r for r in marks if r["T"] == t]
                group = obs + aux
                engine = self.geometry.enter_context(
                    Pricer(native, args.backend, args.threads, group, order=args.order)
                )
                spread = np.asarray([r["scale"] for r in obs])
                med = float(np.median(spread))
                weight = 1 / (spread + med)
                scale = max(med, 0.00025 * obs[0]["F"])
                obs_weight = np.sqrt(weight / weight.sum() * min(1, len(obs) / 6)) / scale
                mark_weight = np.full(len(aux), 1 / math.sqrt(max(len(aux), 1)) / scale)
                self.groups.append(
                    (engine, np.array([r["mid"] for r in group]), obs_weight, mark_weight)
                )
        except BaseException:
            self.geometry.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.geometry.close()

    def fit(self, penalty, mark_weight, budget=65):
        m = len(self.times)
        memo = {}

        def evaluate(x):
            if "x" in memo and np.array_equal(x, memo["x"]):
                return memo["value"]
            rates = np.exp(x.reshape(m, 2))
            averages = self.durations @ rates
            resid = []
            jac = []
            for j, (engine, mid, w, v) in enumerate(self.groups):
                a = averages[j]
                h = 2.0e-4
                moves = np.array([[0.0, 0.0], [h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]])
                prices = engine.price(scale_factors(self.physical, a * np.exp(moves)))
                local_grad = np.column_stack(
                    (
                        (prices[1] - prices[2]) / (2 * h * a[0]),
                        (prices[3] - prices[4]) / (2 * h * a[1]),
                    )
                )
                weights = np.r_[w, math.sqrt(mark_weight) * v]
                resid.append((prices[0] - mid) * weights)
                deriv = (self.durations[j, :, None] * rates)[None, :, :] * local_grad[:, None, :]
                jac.append(deriv.reshape(len(mid), 2 * m) * weights[:, None])
            shrink = math.sqrt(penalty) / 0.35
            resid.append(shrink * x)
            jac.append(np.eye(2 * m) * shrink)
            value = (np.concatenate(resid), np.vstack(jac))
            memo.update(x=x.copy(), value=value)
            return value

        result = least_squares(
            lambda x: evaluate(x)[0],
            np.zeros(2 * m),
            jac=lambda x: evaluate(x)[1],
            bounds=(math.log(0.15), math.log(4.0)),
            max_nfev=budget,
            ftol=2e-8,
            xtol=2e-8,
            gtol=1e-6,
        )
        return dict(
            times=self.times.tolist(),
            rates=np.exp(result.x.reshape(m, 2)).tolist(),
            cost=float(2 * result.cost),
            evaluations=result.nfev,
        )


def hide_fold_books(source, path, fold_map, fold):
    import csv

    raw, _ = market.read_snapshot(source)
    rows = list(market.rows(raw))
    for r in rows:
        k = market.num(r["履約價"])
        if r["契約"].strip() != "TXO" or not math.isfinite(k):
            continue
        series = r[market.SERIES].strip()
        if (
            market.reserved(series, k)
            or fold_map.get((series, k), market.inner_fold_id(series, k)) == fold
        ):
            for field in (market.BID, market.ASK, "結算價"):
                r[field] = "-"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def inner_physical(args, native, source, cal, events, train, fold_map, index, progress, label):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .calibration import Loss, fit, specification
    from .spread_prior import regularize_spreads

    with (
        TemporaryDirectory() as temp,
        Pricer(native, args.backend, args.threads, train, order=args.order) as engine,
    ):
        masked = Path(temp) / "apprentissage.csv"
        hide_fold_books(source[0], masked, fold_map, index)
        has_event = any(r["exposure"] > 0 for r in train)
        hspec = specification("Heston", has_event)
        h, _, _ = fit(
            Loss(engine, hspec, "market"),
            args.starts,
            args.max_nfev,
            args.seed,
            progress,
            label + " | Heston",
        )
        spec = specification("Etendu", has_event)
        loss = Loss(engine, spec, "market")
        unit, _, _ = fit(
            loss,
            min(4, args.starts),
            args.max_nfev,
            args.seed,
            progress,
            label + " | structure libre",
        )
        u, _, _ = regularize_spreads(
            args,
            native,
            (masked, source[1]),
            cal,
            events,
            loss,
            spec.pack(unit)[0],
            progress,
            label + " | structure régularisée",
        )
        return spec.pack(u)[0], hspec.pack(h)[0]


def score_candidates(folds):
    total = defaultdict(lambda: [0, 0.0, np.zeros(len(OPTIONS))])
    for fold in folds:
        for series, d in fold["by_series"].items():
            cell = total[series]
            cell[0] += d["n"]
            cell[1] += d["heston_sse"]
            cell[2] += d["candidate_sse"]
    ratios = []
    for n, h, sse in total.values():
        if n >= 3 and h > 1e-12:
            ratios.append(np.sqrt(sse / h))
    if not ratios:
        ratios = [
            np.sqrt(
                sum(v[2] for v in total.values()) / max(sum(v[1] for v in total.values()), 1e-12)
            )
        ]
    matrix = np.vstack(ratios)
    return matrix.max(axis=0), matrix.mean(axis=0)


def clock_validation(args, native, source, cal, events, train, audit, progress, label):
    from .progress import Silent

    assignment, pinned = group_folds(source[0], train, audit)
    folds = []
    for j in range(3):
        name = f"{label} | horloges pli {j + 1}/3"
        progress.stage(name, detail="reconstruction des forwards et des deux calibrages internes")
        panel, _ = market.make_panel(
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
        if len(tr) < 16 or not val:
            continue
        physical, heston = inner_physical(
            args, native, source, cal, events, tr, assignment, j, progress, name
        )
        marks = settlement_rows(
            source[0], tr, assignment, j, session=getattr(args, "session", "regular")
        )
        with Pricer(native, args.backend, args.threads, val, order=args.order) as pr:
            benchmark = pr.price(heston)[0]
        candidates = []
        with ClockFit(native, args, tr, marks, physical) as engine:
            progress.stage(
                name + " | pénalités et règlements",
                len(OPTIONS),
                "évaluation en points par échéance",
            )
            for i, (penalty, weight) in enumerate(OPTIONS, 1):
                clock = engine.fit(penalty, weight, min(65, args.max_nfev))
                candidates.append(
                    clock_prices(
                        native, args.backend, args.threads, val, physical, clock, args.order
                    )
                )
                progress.tick(i, f"pénalité={penalty:g}, poids des règlements={weight:g}")
        prices = np.vstack(candidates)
        mid = np.array([r["mid"] for r in val])
        details = {}
        for series in sorted({r["series"] for r in val}):
            ix = np.array([r["series"] == series for r in val])
            details[series] = dict(
                n=int(ix.sum()),
                heston_sse=float(np.sum((benchmark[ix] - mid[ix]) ** 2)),
                candidate_sse=np.sum((prices[:, ix] - mid[ix]) ** 2, axis=1).tolist(),
            )
        folds.append(
            dict(
                fold=j,
                train=len(tr),
                validation=len(val),
                by_series=details,
                physical=physical.tolist(),
                heston=heston.tolist(),
            )
        )
    return folds, pinned
