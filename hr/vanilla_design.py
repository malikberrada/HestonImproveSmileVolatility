"""Bounded local T-optimal design after profiling the sensitivities of nuisance parameters."""

import numpy as np
from scipy.optimize import minimize_scalar


def unit_weights(groups):
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    # A maturity with few contracts receives proportionately less weight, capped at eight.
    mass = np.minimum(counts, 8).astype(float)
    return (mass/mass.sum())[inverse]/counts[inverse]


def efficient_residual(weights, sensitivity, nuisance):
    root = np.sqrt(weights)
    coeff = np.linalg.lstsq(root[:,None]*nuisance, root*sensitivity, rcond=1e-9)[0]
    residual = sensitivity - nuisance @ coeff
    return float(weights @ residual**2), residual


def best_vertex(groups, baseline, derivative):
    vertex = .5*baseline.copy()
    for label in np.unique(groups):
        ids = np.flatnonzero(groups==label)
        available = .5*baseline[ids].sum()
        for i in ids[np.argsort(-derivative[ids], kind="stable")]:
            increment = min(available, 1.5*baseline[i])
            vertex[i] += increment
            available -= increment
            if available <= 1.e-15:
                break
    return vertex


def design_weights(initial, groups, sensitivity, nuisance):
    # Conditional gradient on the concave profiled information, with a computable upper gap.
    weights = initial.copy()
    origin, _ = efficient_residual(weights,sensitivity,nuisance)
    for it in range(60):
        info, left = efficient_residual(weights,sensitivity,nuisance)
        gradient = left**2
        direction = best_vertex(groups,initial,gradient)-weights
        gap = float(direction @ gradient)
        if gap <= 1e-5*max(info,1e-10):
            break
        def loss(step):
            return -efficient_residual(weights+step*direction,sensitivity,nuisance)[0]
        best = minimize_scalar(loss, bounds=(0.,1.), method="bounded", options={"xatol":1e-6})
        step = 1. if loss(1.) <= best.fun else best.x
        weights += step*direction
    final, res = efficient_residual(weights,sensitivity,nuisance)
    upper = max(0.,float((best_vertex(groups,initial,res**2)-weights) @ (res**2)))
    return weights, {"initial":origin,"optimized":final,"upper_gap":upper,"iterations":it+1,
                     "information_ratio":final/origin if origin>1e-14 else None}
