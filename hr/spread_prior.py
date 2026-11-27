"""Shrink ill-constrained option prices toward a diffusion pilot estimated from training books."""

from itertools import product
import math

import numpy as np

from .calibration import Loss, fit, refine, specification
from .market import make_panel
from .native import NAMES, Pricer
from .progress import Silent
from .shrinkage import Ridge


CANDIDATES = tuple(product((0.1, 1.0), (0.0, 0.1, 1.0, 10.0, 100.0)))


class PilotLoss(Loss):
    """Weighted squared point errors with a median spread floor added to each scale."""

    def __init__(self, pricer):
        super().__init__(pricer, specification("DeuxFacteurs", False), "points")
        weights = 1.0 / (self.scale + np.median(self.scale))
        self.root_precision = np.sqrt(weights / weights.mean())

    def residuals(self, unit):
        return super().residuals(unit) * self.root_precision


def pilot_grid(training, physical):
    # Training geometry only, including maturities with a single training contract.
    by_series = {row["series"]: row for row in training}
    result = []
    for key in sorted(by_series):
        row = by_series[key]
        t, f = row["T"], row["F"]
        integral = 0.0
        for i in (0, 5):
            v, theta, kappa = physical[i : i + 3]
            integral += theta * t + (v - theta) * (-math.expm1(-kappa * t)) / kappa
        width = min(0.2, math.sqrt(max(integral, 0.0)))
        for multiple in (-1.25, -0.625, 0.0, 0.625, 1.25):
            k = multiple * width
            result.append(
                dict(
                    series=key,
                    T=t,
                    exposure=row["exposure"],
                    D=row["D"],
                    F=f,
                    K=f * math.exp(k),
                    k=k,
                    cp="P" if k < 0 else "C",
                    scale=1.0,
                    mid=0.0,
                )
            )
    return result


class PriceRidge:
    def __init__(self, data, grid_loss, structural_weight, price_weight, free_loss, price_scale):
        self.structure = Ridge(data, structural_weight, free_loss)
        self.grid_loss = grid_loss
        n_base = len(data.mid) + len(self.structure.ids)
        n_grid = len(grid_loss.mid)
        self.amplitude = (
            math.sqrt(n_base * price_weight * max(free_loss, 1e-12) / n_grid) / price_scale
        )
        self.normalization = math.sqrt((n_base + n_grid) / n_base)

    def residuals(self, unit):
        return self.normalization * np.hstack(
            [self.structure.residuals(unit), self.amplitude * self.grid_loss.residuals(unit)]
        )

    def jacobian(self, unit, mask):
        return self.normalization * np.vstack(
            [
                self.structure.jacobian(unit, mask),
                self.amplitude * self.grid_loss.jacobian(unit, mask),
            ]
        )


def fit_candidates(data, base, free_score, args, native, candidates, seed, progress, label):
    pilot_loss = PilotLoss(data.pricer)
    pilot_unit, pilot_score, _ = fit(
        pilot_loss,
        min(6, args.starts),
        min(150, args.max_nfev),
        seed,
        progress,
        label + " | pilote à deux facteurs",
    )
    pilot = pilot_loss.spec.pack(pilot_unit)[0]
    pilot_prices = data.pricer.price(pilot)[0]
    pilot_rmse = float(np.sqrt(np.mean((pilot_prices - data.mid) ** 2)))
    price_scale = max(pilot_rmse, float(np.median(data.scale)))
    grid = pilot_grid(data.pricer.panel, pilot)
    params, scores = [], []
    warm = pilot.copy()
    warm[10:] = data.spec.base[10:]
    warm = data.spec.unit(warm)
    with Pricer(native, args.backend, args.threads, grid, order=args.order) as grid_pricer:
        marks = grid_pricer.price(pilot)[0]
        for row, mark in zip(grid, marks):
            row["mid"] = float(mark)
        grid_loss = Loss(grid_pricer, data.spec, "points")
        for i, (structural_weight, price_weight) in enumerate(candidates, 1):
            objective = (
                PriceRidge(
                    data, grid_loss, structural_weight, price_weight, free_score, price_scale
                )
                if price_weight
                else Ridge(data, structural_weight, free_score)
            )
            attempts = []
            for j, initial in enumerate((base, warm), 1):
                text = f"{label} | variante {i}/{len(candidates)} λ={structural_weight:g} γ={price_weight:g} départ {j}/2"
                progress.stage(text, args.max_nfev, "objectif par spreads et régularisation")
                u, score, _, _ = refine(
                    objective, initial, range(len(base)), args.max_nfev, progress, text
                )
                attempts.append((score, u))
            score, u = min(attempts, key=lambda item: item[0])
            scores.append(float(score))
            params.append(u)
    return (
        np.array(params),
        scores,
        dict(
            pilot_parameters=dict(zip(NAMES, pilot.tolist())),
            pilot_training_rmse_points=pilot_rmse,
            pilot_weighted_mse=pilot_score,
            median_training_scale_points=float(np.median(data.scale)),
            price_scale_points=price_scale,
            anchor_contracts=grid,
        ),
    )


def select_candidates(args, native, source, cal, events, spec, progress, label):
    folds = []
    for j in range(3):
        fold_label = f"{label} | pli interne {j + 1}/3"
        progress.stage(fold_label, detail="construction des contrats et forwards d'apprentissage")
        panel, _ = make_panel(
            *source,
            cal,
            events,
            args.rate,
            args.window_days,
            args.jump_share,
            Silent(),
            session=getattr(args, "session", "regular"),
            inner_fold=j,
        )
        train = [r for r in panel if not r["test"]]
        val = [r for r in panel if r["test"]]
        if len(train) < len(spec.ids) + 1 or not val:
            return None, folds
        with (
            Pricer(native, args.backend, args.threads, train, order=args.order) as pr,
            Pricer(native, args.backend, args.threads, val, order=args.order) as pv,
        ):
            tr = Loss(pr, spec, "market")
            va = Loss(pv, spec, "market")
            base, score, _ = fit(
                tr,
                min(3, args.starts),
                min(100, args.max_nfev),
                args.seed + j + 1,
                progress,
                fold_label + " | libre",
            )
            pars, _, metadata = fit_candidates(
                tr, base, score, args, native, CANDIDATES, args.seed + j + 1, progress, fold_label
            )
            raw_errors = pv.price(spec.pack(pars)) - va.mid
            folds.append(
                dict(
                    fold=j + 1,
                    train=len(train),
                    validation=len(val),
                    validation_points_sse=np.sum(raw_errors**2, axis=1).tolist(),
                    validation_spread_loss=va.score(pars).tolist(),
                    pilot=metadata,
                )
            )
    return pooled_rmse(folds), folds


def pooled_rmse(folds):
    total = sum(fold["validation"] for fold in folds)
    sse = np.sum([fold["validation_points_sse"] for fold in folds], axis=0)
    return np.sqrt(sse / total)


def regularize_spreads(args, native, source, cal, events, loss, unregularized, progress, label):
    rmses, folds = select_candidates(args, native, source, cal, events, loss.spec, progress, label)
    base = loss.spec.unit(unregularized)
    score = float(loss.score(base)[0])
    if rmses is None:
        return (
            base,
            score,
            dict(
                status="insufficient_inner_data",
                lambda_selected=0.0,
                price_weight_selected=0.0,
                folds=folds,
                note="validation interne insuffisante, solution libre conservée",
            ),
        )
    winner = int(np.argmin(rmses))
    choice = CANDIDATES[winner]
    pars, costs, metadata = fit_candidates(
        loss, base, score, args, native, [choice], args.seed, progress, label + " | final"
    )
    result = pars[0]
    return (
        result,
        float(loss.score(result)[0]),
        dict(
            method="market_price_regularization",
            rule="minimum pooled inner validation RMSE in index points",
            candidates=[dict(structural_weight=a, price_weight=b) for a, b in CANDIDATES],
            pooled_inner_rmse_points=rmses.tolist(),
            folds=folds,
            winner_index=winner,
            lambda_selected=choice[0],
            price_weight_selected=choice[1],
            reference_train_loss=score,
            penalized_objective=costs[0],
            pilot=metadata,
            structural_anchor=dict(zip(NAMES, loss.spec.base.tolist())),
            structural_unit_scale=0.25,
        ),
    )
