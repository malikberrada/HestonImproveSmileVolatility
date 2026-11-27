"""Select structural parameter shrinkage with nested training-only folds."""

import numpy as np

from .calibration import Loss, fit, refine
from .market import make_panel
from .native import NAMES, Pricer
from .progress import Silent


class Ridge:
    def __init__(self, data, lam, reference_loss):
        self.data = data
        self.anchor = data.spec.unit(data.spec.base)
        self.ids = np.array([i for i, n in enumerate(data.spec.ids) if n not in (0, 5)])
        m = len(data.mid)
        d = len(self.ids)
        self.amplitude = np.sqrt(m * lam * max(1e-12, reference_loss) / d) / 0.25
        self.normalization = np.sqrt((m + d) / m)
        self.penalty_jac = np.eye(len(self.anchor))[self.ids] * self.amplitude

    def residuals(self, u):
        a = np.atleast_2d(u)
        penalty = self.amplitude * (a - self.anchor)[:, self.ids]
        return self.normalization * np.hstack([self.data.residuals(u), penalty])

    def jacobian(self, u, mask):
        return self.normalization * np.vstack(
            [self.data.jacobian(u, mask), self.penalty_jac[:, mask]]
        )


def ridge_fit(loss, x, lam, reference_loss, budget, progress, label):
    if lam == 0:
        return x, reference_loss
    ridge = Ridge(loss, lam, reference_loss)
    best = None
    best_score = np.inf
    for i, initial in enumerate((x, ridge.anchor), 1):
        progress.stage(
            f"{label} | λ={lam:g} départ {i}/2", budget, "paramètres structurels régularisés"
        )
        candidate, score, _, _ = refine(
            ridge, initial, np.arange(len(initial)), budget, progress, "objectif pénalisé"
        )
        if score < best_score:
            best = candidate
            best_score = score
    return best, best_score


def regularize(args, native, source, cal, events, outer_loss, unregularized, progress, label):
    # Fixed grid and one-standard-error rule; no outer test quotes are present in these panels.
    lambdas = [0.0, 0.01, 0.1, 1.0, 10.0]
    folds = []
    for j in range(3):
        progress.stage(
            f"{label} | construction pli interne {j + 1}/3",
            detail="forwards recalculés sur le train interne",
        )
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
        if len(train) < len(outer_loss.spec.ids) + 1 or not val:
            unit = outer_loss.spec.unit(unregularized)
            message = f"pli interne {j + 1} trop peu fourni, solution libre conservée"
            progress.tick(j, message, force=True)
            return (
                unit,
                float(outer_loss.score(unit)[0]),
                {
                    "status": "insufficient_inner_data",
                    "note": message,
                    "lambda_selected": 0.0,
                    "folds": folds,
                },
            )
        with (
            Pricer(native, args.backend, args.threads, train, order=args.order) as pr,
            Pricer(native, args.backend, args.threads, val, order=args.order) as pv,
        ):
            tr = Loss(pr, outer_loss.spec, args.objective)
            va = Loss(pv, outer_loss.spec, args.objective)
            base, score, _ = fit(
                tr,
                min(3, args.starts),
                min(100, args.max_nfev),
                args.seed + j + 1,
                progress,
                f"{label} | pli {j + 1}/3 libre",
            )
            validation = []
            for lam in lambdas:
                unit, _ = ridge_fit(
                    tr,
                    base,
                    lam,
                    score,
                    min(100, args.max_nfev),
                    progress,
                    f"{label} | pli {j + 1}/3",
                )
                validation.append(float(va.score(unit)[0]))
            folds.append(
                {
                    "fold": j + 1,
                    "train": len(train),
                    "validation": len(val),
                    "unregularized_train_loss": score,
                    "validation_loss": validation,
                }
            )
    scores = np.array([f["validation_loss"] for f in folds])
    means = scores.mean(axis=0)
    errors = scores.std(axis=0, ddof=1) / np.sqrt(len(folds))
    best = int(np.argmin(means))
    eligible = np.flatnonzero(means <= means[best] + errors[best])
    lam = lambdas[int(eligible[-1])]
    start = outer_loss.spec.unit(unregularized)
    baseline = float(outer_loss.score(start)[0])
    result, penalized = ridge_fit(
        outer_loss, start, lam, baseline, args.max_nfev, progress, label + " | final"
    )
    return (
        result,
        float(outer_loss.score(result)[0]),
        {
            "grid": lambdas,
            "folds": folds,
            "mean_validation": means.tolist(),
            "se_validation": errors.tolist(),
            "lambda_selected": lam,
            "reference_train_loss": baseline,
            "penalized_objective": penalized,
            "anchor": dict(zip(NAMES, outer_loss.spec.base.tolist())),
            "rule": "largest lambda within one standard error of the best three-fold mean",
            "penalty_on": "structural parameters only; mapped [0,1], anchor scale 0.25",
        },
    )
