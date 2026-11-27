"""Fit a short-expiry implied-volatility slope on training strikes inside the marginal cone."""

import numpy as np
import osqp
from scipy import sparse

from .marginals import CORE_SHARE, interpolation, surface_prices
from .report import iv

HALF_WIDTH = 0.025
MAX_DAYS = 7.0


def slope_weights(k):
    centered = k - np.mean(k)
    return centered / (centered @ centered)


def sample_slope(rows):
    k = np.array([r["k"] for r in rows])
    mid = np.array([iv(r, r["mid"]) for r in rows], dtype=float)
    weights = slope_weights(k)
    beta = float(weights @ mid)
    leave_one = []
    for i in range(len(rows)):
        mask = np.arange(len(rows)) != i
        leave_one.append(slope_weights(k[mask]) @ mid[mask])
    se = np.sqrt((len(rows) - 1) * np.var(leave_one))
    # Extremes of the OLS slope over the individual bid/ask IV intervals.
    bid = np.array([iv(r, r["bid"]) for r in rows], dtype=float)
    ask = np.array([iv(r, r["ask"]) for r in rows], dtype=float)
    box = None
    if np.isfinite(bid).all() and np.isfinite(ask).all():
        box = [
            float(weights @ np.where(weights < 0, ask, bid)),
            float(weights @ np.where(weights < 0, bid, ask)),
        ]
    return weights, beta, float(se), box


def fit_skew_surface(fitter, curve, train, core_prices):
    if not train or any(r["test"] for r in train):
        raise ValueError("la pente doit être estimée uniquement sur les contrats d’apprentissage")
    times, strikes = fitter.times, fitter.strikes
    y0 = np.asarray(curve["time_value"]).ravel()
    base = surface_prices(train, core_prices, curve)
    X = interpolation(times, strikes, train)
    df = np.array([r["D"] * r["F"] for r in train])
    design = sparse.diags((1 - CORE_SHARE) * df / 100) @ X
    groups, free, details = [], [], []
    for j, ti in enumerate(times):
        if ti * 365 > MAX_DAYS:
            continue
        ids = [
            i
            for i, r in enumerate(train)
            if r["T"] == ti
            and abs(r["k"]) <= HALF_WIDTH
            and iv(r, r["mid"]) is not None
            and iv(r, base[i]) is not None
        ]
        rows = [train[i] for i in ids]
        k = np.array([r["k"] for r in rows])
        meta = {"days": float(ti * 365), "n": len(rows), "used": False}
        details.append(meta)
        if len(np.unique(k)) < 8 or sum(k < 0) < 2 or sum(k > 0) < 2:
            meta["reason"] = "moins de 8 strikes distincts ou moins de 2 de chaque côté du forward"
            continue
        weights, observed, se, box = sample_slope(rows)
        prior = float(weights @ [iv(r, base[i]) for i, r in zip(ids, rows)])
        gap = observed - prior
        strength = gap**2 / (gap**2 + se**2) if gap or se else 0.0
        target = prior + strength * gap
        meta.update(
            used=True,
            market=observed,
            prior=prior,
            target=target,
            jackknife_se=se,
            bid_ask_slope_outer=box,
            shrinkage_weight=strength,
        )
        groups.append((rows, ids, weights, target, meta))
        near = (strikes > np.exp(-2.5 * HALF_WIDTH)) & (strikes < np.exp(2.5 * HALF_WIDTH))
        free.extend(j * len(strikes) + np.flatnonzero(near))
    if not free:
        return curve, details
    B = design[:, free].toarray()
    A = fitter.A[:, free].tocsc()
    residual0 = fitter.A @ y0
    # Constraint rows on completely frozen nodes are already checked by MarginalFit.
    changed = np.asarray(A.getnnz(axis=1)).ravel() > 0
    A = A[changed].tocsc()
    lower = (fitter.lo - residual0)[changed]
    upper = (fitter.hi - residual0)[changed]
    d2 = sparse.diags(
        [np.ones(len(strikes) - 2), -2 * np.ones(len(strikes) - 2), np.ones(len(strikes) - 2)],
        [0, 1, 2],
        shape=(len(strikes) - 2, len(strikes)),
    )
    curvature = sparse.kron(sparse.eye(len(times)), d2, format="csc")[:, free]
    metric = np.eye(len(free)) + 4.0 * (curvature.T @ curvature).toarray()

    def linearize(delta):
        prices = base + B @ delta
        slopes, grads = [], []
        for rows, ids, weights, target, meta in groups:
            vols = np.array([iv(r, prices[i]) for r, i in zip(rows, ids)], dtype=float)
            if not np.isfinite(vols).all():
                raise ValueError("volatilité implicite hors domaine pendant l’ajustement du skew")
            k = np.array([r["k"] for r in rows])
            t = rows[0]["T"]
            total_vol = vols * np.sqrt(t)
            d1 = -k / total_vol + total_vol / 2
            vegas = df[ids] * np.sqrt(t / (2 * np.pi)) * np.exp(-d1 * d1 / 2)
            if np.any(vegas <= 1e-12):
                raise ValueError("vega insuffisant pour linéariser la pente")
            slopes.append(float(weights @ vols))
            grads.append((weights / vegas) @ B[ids])
        return np.array(slopes), np.array(grads)

    targets = np.array([g[3] for g in groups])
    delta = np.zeros(len(free))
    slope_penalty = 100.0
    slopes, deriv = linearize(delta)
    for _ in range(6):
        h = metric + slope_penalty * deriv.T @ deriv
        rhs = slope_penalty * deriv.T @ (targets - slopes + deriv @ delta)
        qp = osqp.OSQP()
        qp.setup(
            P=sparse.triu(sparse.csc_matrix(h), format="csc"),
            q=-rhs,
            A=A,
            l=lower,
            u=upper,
            verbose=False,
            eps_abs=1e-10,
            eps_rel=1e-10,
            max_iter=100000,
            polishing=True,
        )
        opt = qp.solve(raise_error=False)
        if opt.info.status_val not in (1, 2):
            raise RuntimeError("projection du skew : " + opt.info.status)
        old_loss = delta @ metric @ delta + slope_penalty * np.sum((slopes - targets) ** 2)
        step = opt.x - delta
        if max(abs(step)) < 1e-9:
            break
        for frac in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = delta + frac * step
            candidate_slopes, candidate_deriv = linearize(candidate)
            loss = candidate @ metric @ candidate + slope_penalty * np.sum(
                (candidate_slopes - targets) ** 2
            )
            if loss < old_loss:
                delta, slopes, deriv = candidate, candidate_slopes, candidate_deriv
                break
        else:
            break
    y = y0.copy()
    y[free] += delta
    check = fitter.A @ y
    err = float(max(0, np.max(fitter.lo - check), np.max(check - fitter.hi)))
    if err > 2e-7:
        raise ValueError(f"la projection du skew viole les contraintes de {err:g}")
    for g, s in zip(groups, slopes):
        g[-1]["fitted_training_slope"] = float(s)
    return dict(
        curve, time_value=y.reshape(len(times), -1).tolist(), max_constraint_error=err
    ), details
