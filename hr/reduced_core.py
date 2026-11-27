"""Conditional, data-resolution-limited estimation of the affine core."""

from contextlib import ExitStack

import numpy as np
from scipy.linalg import qr

from .calibration import Loss, refine, specification
from .native import NAMES, Pricer
from .shrinkage import Ridge
from .spread_prior import PriceRidge


def spectrum(matrix):
    values = np.linalg.svd(matrix, compute_uv=False)
    cutoff = max(1.0, 1e-4 * values[0]) if len(values) else 1.0
    return {
        "coordinates": matrix.shape[1],
        "singular_values": values.tolist(),
        "numerical_rank": int(sum(values > 1e-4 * values[0])) if len(values) else 0,
        "rank_at_spread_scale": int(sum(values >= cutoff)),
        "spread_cutoff": float(cutoff),
    }


def supported(matrix, active):
    """Keep named columns whose joint smallest singular value clears the noise convention."""
    if not active:
        return []
    block = matrix[:, active]
    stats = spectrum(block)
    _, _, order = qr(block, mode="economic", pivoting=True)
    keep = order[: stats["rank_at_spread_scale"]]
    while (
        len(keep) and np.linalg.svd(block[:, keep], compute_uv=False)[-1] < stats["spread_cutoff"]
    ):
        keep = keep[:-1]
    return sorted(active[i] for i in keep)


def profile_speeds(loss, unit, active, budget, points, progress):
    """Local data-only profiles over physical mean reversion speeds in the restricted model."""
    profiles = {}
    if points == 0:
        return profiles
    start, optimum, _, _ = refine(loss, unit, active, budget, progress, "profil | prix seuls")
    for j in active:
        name = NAMES[loss.spec.ids[j]]
        if name not in ("kappa_s", "kappa_f"):
            continue
        nuisance = [i for i in active if i != j]
        around_optimum = start[j] + np.array([-0.10, -0.05, -0.025, 0.025, 0.05, 0.10])
        grid = np.unique(
            np.round(
                np.clip(np.r_[np.linspace(0, 1, points), start[j], unit[j], around_optimum], 0, 1),
                12,
            )
        )
        records = []
        for g in grid:
            trial = start.copy()
            trial[j] = g
            trial, cost, calls, stop = refine(loss, trial, nuisance, budget, progress, name)
            value = loss.spec.pack(trial)[0, loss.spec.ids[j]]
            records.append(
                {"value": float(value), "data_loss": cost, "evaluations": calls, "stop": str(stop)}
            )
        limit = 1.05 * min(optimum, *(r["data_loss"] for r in records)) + 1e-12
        profiles[name] = {
            "grid": records,
            "cutoff": limit,
            "accepted_grid": [r["value"] for r in records if r["data_loss"] <= limit],
        }
    return profiles


def book_stress(data, objective, initial, fitted, active, train, budget, progress):
    """Repeat conditional fits after coherent moves of the training mids inside their books."""
    mid = data.mid.copy()
    width = 0.5 * np.array([r["ask"] - r["bid"] for r in train])
    log_t = np.log([r["T"] for r in train])
    centered = log_t - np.median(log_t)
    shocks = {
        "niveau": np.ones(len(train)),
        "pente": np.clip(np.array([r["k"] for r in train]) / 0.025, -1, 1),
        "échéance": centered / max(np.max(np.abs(centered)), 1e-12),
        "strikes": np.random.default_rng(20261125).choice([-1.0, 1.0], len(train)),
    }
    records = []
    try:
        for name, pattern in shocks.items():
            for sign in (-1, 1):
                data.mid = mid + sign * width * pattern
                record = {"scenario": name, "sign": sign}
                for key, fit, ids in (
                    ("complet", initial, range(len(fitted))),
                    ("réduit", fitted, active),
                ):
                    progress.stage(
                        "Sensibilité aux fourchettes", budget, f"{name}, {sign:+d}, {key}"
                    )
                    unit, _, calls, reason = refine(objective, fit, ids, budget, progress, name)
                    physical = data.spec.pack(unit)[0]
                    record[key] = {
                        "parameters": dict(zip(NAMES, physical.tolist())),
                        "evaluations": calls,
                        "stop": str(reason),
                    }
                records.append(record)
    finally:
        data.mid = mid
    return records


def fit_reduced(native, args, train, baseline, progress):
    if not train or any(r["test"] for r in train):
        raise ValueError("le noyau doit être estimé uniquement sur les contrats d’apprentissage")
    spec = specification("Etendu", any(r["exposure"] > 0 for r in train))
    initial = spec.unit([baseline["parameters"][name] for name in NAMES])
    anchors = spec.unit(spec.base)
    names = [NAMES[i] for i in spec.ids]
    meta = baseline["regularization"]
    history = []
    with ExitStack() as stack:

        def pricer(rows):
            return stack.enter_context(
                Pricer(native, args.backend, args.threads, rows, order=args.order)
            )

        data = Loss(pricer(train), spec, "market")
        structural, price = meta["lambda_selected"], meta["price_weight_selected"]
        free_loss = meta.get("reference_train_loss", float(data.score(initial)[0]))
        if price:
            pilot = meta["pilot"]
            grid = Loss(pricer(pilot["anchor_contracts"]), spec, "points")
            objective = PriceRidge(
                data, grid, structural, price, free_loss, pilot["price_scale_points"]
            )
        else:
            objective = Ridge(data, structural, free_loss) if structural else data
        unit = initial.copy()
        active = list(range(len(unit)))
        fixed = {}
        j_c, j_y = names.index("C"), names.index("Y")
        scale = np.sqrt(len(train))
        matrix = data.jacobian(unit, raw=True) / scale
        before = spectrum(matrix)
        while True:
            if j_c in active:
                muted = unit.copy()
                muted[j_c] = 0.0
                muted[j_y] = anchors[j_y]
                paired = data.pricer.price(spec.pack([unit, muted]))
                delta = float(np.max(np.abs(paired[1] - paired[0]) / data.scale))
                if delta <= 0.10:
                    unit = muted
                    for j in (j_c, j_y):
                        if j in active:
                            active.remove(j)
                        fixed[names[j]] = "petits sauts retirés sous 0,10 échelle de prix"
                    history.append({"zero_C_max_scaled_price_change": delta})
            matrix = data.jacobian(unit, raw=True) / scale
            keep = supported(matrix, active)
            if j_c in active and j_c not in keep and j_y in keep:
                keep.remove(j_y)
            dropped = sorted(set(active) - set(keep))
            for j in dropped:
                unit[j] = anchors[j]
                fixed[names[j]] = "convention du noyau, direction faiblement sensible"
            active = keep
            progress.stage(
                "Noyau réduit | estimation conditionnelle",
                args.max_nfev,
                ", ".join(names[i] for i in active),
            )
            unit, cost, calls, stop = refine(
                objective, unit, active, args.max_nfev, progress, "noyau réduit"
            )
            matrix = data.jacobian(unit, raw=True) / scale
            after = spectrum(matrix[:, active])
            history.append(
                {
                    "active": [names[i] for i in active],
                    "objective": cost,
                    "evaluations": calls,
                    "stop": str(stop),
                    "spectrum": after,
                }
            )
            # Check the finite jump deletion again after the constrained refit.
            muted = unit.copy()
            muted[j_c], muted[j_y] = 0, anchors[j_y]
            prices = data.pricer.price(spec.pack([unit, muted]))
            still_negligible = (
                j_c in active and np.max(np.abs(prices[0] - prices[1]) / data.scale) <= 0.10
            )
            if after["rank_at_spread_scale"] == len(active) and not still_negligible:
                break
        phys = spec.pack(unit)[0]
        profiles = profile_speeds(
            data, unit, active, args.profile_budget, args.profile_grid, progress
        )
        stress = book_stress(data, objective, initial, unit, active, train, args.max_nfev, progress)
        info = {
            "quote_stress": stress,
            "before": before,
            "after": after,
            "active": [names[i] for i in active],
            "fixed": {
                n: {"value": float(phys[NAMES.index(n)]), "reason": why} for n, why in fixed.items()
            },
            "data_loss_before": float(data.score(initial)[0]),
            "data_loss_after": float(data.score(unit)[0]),
            "active_at_bounds": [names[i] for i in active if min(unit[i], 1 - unit[i]) < 1e-3],
            "history": history,
            "speed_profiles": profiles,
            "profile_rule": "Perte des seuls carnets du train, autres coordonnées actives réestimées, grille à +5 % du minimum exploré.",
            "interpretation": "Rang local des prix du noyau conditionnel aux conventions, avant la projection marginale.",
        }
        return phys, info
