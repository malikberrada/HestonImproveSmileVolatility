"""Competing physical speeds, with feasible convex marginal grids selected on train only."""

import math

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares, linprog

from .calibration import specification
from .marginals import MarginalFit, interpolation, surface_prices
from .native import NAMES, Pricer
from .short_limit import clean_grid


def profile_core(engine, physical, speed, names, train):
    keys = list(NAMES)
    target = engine.price(physical)[0]
    half = np.array([(r["ask"]-r["bid"])/2 for r in train])
    scales = np.where(half > 0, half, [r["scale"] for r in train])
    spec = specification("Etendu", any(r["exposure"] > 0 for r in train))
    active = [spec.ids.index(keys.index(n)) for n in names if n != "kappa_f"]
    initial = spec.unit(physical)
    def unpack(x):
        u = initial.copy()
        u[active] = x
        out = spec.pack(u)[0]
        # Override after packing so the tested speed is not clipped at the old ceiling.
        out[keys.index("kappa_f")] = speed
        return out
    if not active or math.isclose(speed, physical[keys.index("kappa_f")], rel_tol=1e-12):
        out = physical.copy()
        out[keys.index("kappa_f")] = speed
        return out
    def residual(x):
        return (engine.price(unpack(x))[0] - target) / scales
    fit = least_squares(residual, initial[active], bounds=(0.,1.), max_nfev=100,
                        ftol=1e-11, xtol=1e-11, gtol=1e-11, diff_step=1e-5)
    return unpack(fit.x)


def marginal_witness(shape, source, train, core_prices, target):
    w = source["core_share"]
    df = np.array([r["D"]*r["F"] for r in train])
    y0 = np.ravel(source["time_value"])
    n = len(y0)
    B = sparse.diags((1-w)*df/100) @ interpolation(shape.times, shape.strikes, train)
    constant = surface_prices(train,core_prices,source) - B @ y0
    half = np.array([(r["ask"]-r["bid"])/2 for r in train])
    scales = np.where(half > 0, half, [r["scale"] for r in train])
    A, lo, hi = shape.A, shape.lo, shape.hi
    fhi, flo = np.isfinite(hi), np.isfinite(lo)
    stat = sparse.vstack((A[fhi], -A[flo]), format="csr")
    cap = np.r_[hi[fhi], -lo[flo]]
    P = sparse.vstack((stat, B, -B), format="csr")
    slack = np.r_[np.zeros(stat.shape[0]), -scales, -scales]
    P = sparse.hstack((P, slack[:,None]), format="csr")
    def solve(rhs):
        result = linprog(np.r_[np.zeros(n),1.], A_ub=P, b_ub=rhs, bounds=(0,None), method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        return result
    band = np.r_[cap, target-constant, constant-target]
    best = solve(band)
    # Tie-break among equally close witnesses by the smallest total move of grid ordinates.
    tol = best.x[-1] + 1.e-6
    A1 = sparse.hstack((P[:,:n], sparse.csr_matrix((P.shape[0],n))))
    eye = sparse.eye(n,format="csr")
    A2 = sparse.bmat([[eye,-eye],[-eye,-eye]],format="csr")
    choice = linprog(np.r_[np.zeros(n),np.ones(n)], A_ub=sparse.vstack((A1,A2)),
                     b_ub=np.r_[band-slack*tol,y0,-y0], bounds=(0,None), method="highs")
    if not choice.success:
        raise RuntimeError(choice.message)
    adjusted = {**source, "time_value": choice.x[:n].reshape(len(shape.times),-1).tolist()}
    adjusted, _ = clean_grid(adjusted)
    # Separate optimization against actual training books, never confused with model-to-model distance.
    ask = np.array([r["ask"] for r in train])
    bid = np.array([r["bid"] for r in train])
    market = solve(np.r_[cap, ask-constant, constant-bid])
    return adjusted, float(market.x[-1])


def compare_speeds(native, settings, panel, model, previous_curve, pair):
    train = [r for r in panel if not r["test"]]
    p0 = np.array([model["parameters"][n] for n in NAMES])
    active = model["structural_identification"]["active"]
    curve, _ = clean_grid(previous_curve)
    shape = MarginalFit(native, settings, train, [], p0)
    pair_prices, witnesses = [], []
    order = max(32, settings.order)
    with (Pricer(native, settings.backend, settings.threads, train, order=order, dense=True) as fit,
          Pricer(native, settings.backend, settings.threads, panel, order=order, dense=True) as score):
        target = surface_prices(train, fit.price(p0)[0], curve)
        for kappa in pair:
            params = profile_core(fit, p0, kappa, active, train)
            alt, widening = marginal_witness(shape, curve, train, fit.price(params)[0], target)
            pred = surface_prices(panel, score.price(params)[0], alt)
            pair_prices.append(pred)
            witnesses.append({"kappa": kappa, "parameters": dict(zip(NAMES,params.tolist())),
                              "curve": alt, "half_life_days": math.log(2)*365/kappa,
                              "least_extra_halfspreads_to_fit_all_train_books_at_this_core": widening})
    a, b = pair_prices
    mid = np.array([r["mid"] for r in panel])
    half = np.array([(r["ask"]-r["bid"])/2 for r in panel])
    differences = {}
    for test in (False, True):
        mask = np.array([r["test"] == test for r in panel])
        if not any(mask):
            continue
        widths = half[mask]
        diff = abs((b-a)[mask])
        positive = widths > 0
        differences["test" if test else "train"] = {
            "n": int(mask.sum()), "max_delta_points": float(max(diff)),
            "max_delta_in_half_spreads": float(max(diff[positive]/widths[positive])) if any(positive) else None,
            "zero_spread_count": int(sum(~positive)),
            "zero_spread_max_delta_points": float(max(diff[~positive])) if any(~positive) else None,
            "within_one_halfspread": int(sum(diff <= widths)),
            "both_in_actual_book": int(sum((abs((a-mid)[mask])<=widths) & (abs((b-mid)[mask])<=widths))),
            "rmse_points": [float(np.sqrt(np.mean(((p-mid)[mask])**2))) for p in pair_prices],
            "in_book_count": [int(sum(abs((p-mid)[mask])<=widths)) for p in pair_prices]}
    return {"pair": list(pair), "fits": witnesses, "differences": differences,
            "widening_unit":"demi-fourchette du contrat, échelle de prix du projet si le spread est nul"}
