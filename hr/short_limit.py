"""Mean-one short-tenor marginals with an explicit ATM digital and a convex-order splice."""

import math
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfinv

from .marginals import surface_prices
from .native import Pricer


def clean_grid(curve):
    # Rational arithmetic makes even tiny, spurious negative masses from the QP removable.
    q = lambda x: Fraction(str(x))
    x = list(map(q, curve["strikes"]))
    if x[0] != 0 or x[-1] <= 1 or 1 not in x or any(a >= b for a, b in zip(x, x[1:])):
        raise ValueError("grille de strikes incompatible")
    intrinsic = [max(1 - k, 0) for k in x]
    previous = intrinsic
    values, first = [], None
    for row in curve["time_value"]:
        call = [max(b, min(1 - k / x[-1], b + q(v) / 100)) for b, k, v in zip(intrinsic, x, row)]
        hull = []
        for i in range(len(x)):
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (call[b]-call[a])*(x[i]-x[b]) < (call[i]-call[b])*(x[b]-x[a]):
                    break
                hull.pop()
            hull.append(i)
        repaired = previous.copy()
        for a, b in zip(hull, hull[1:]):
            slope = (call[b] - call[a]) / (x[b] - x[a])
            for i in range(a, b + 1):
                repaired[i] = max(previous[i], call[a] + (x[i]-x[a])*slope)
        slopes = [Fraction(-1), *((v-u)/(b-a) for u,v,a,b in zip(repaired,repaired[1:],x,x[1:])), Fraction(0)]
        masses = [v-u for u,v in zip(slopes, slopes[1:])]
        if min(masses) < 0 or sum(masses) != 1 or sum(v*k for v,k in zip(masses,x)) != 1:
            raise ArithmeticError("loi marginale non admissible")
        if first is None:
            first = [(float(k), float(v)) for k, v in zip(x, masses) if v > 0]
        values.append([float(100*(c-b)) for c,b in zip(repaired,intrinsic)])
        previous = repaired
    return {**curve, "time_value": values}, first


def make_variant(native, backend, threads, model, train, exponent, order):
    if not 0 < exponent <= 0.5:
        raise ValueError("H doit être dans ]0, 0.5]")
    if model["expiry_variant"]["family"] != "marginal":
        raise ValueError("projection marginale du modèle réduit requise")
    if any(r["test"] for r in train):
        raise ValueError("les données réservées ne peuvent servir au raccord")
    from .native import NAMES
    physical = [model["parameters"][n] for n in NAMES]
    curve, atoms = clean_grid(model["expiry_variant"]["curve"])
    t1 = curve["times"][0]
    anchor = next(r for r in train if r["T"] == t1)
    normalized = dict(K=1., F=1., D=1., T=t1, k=0., cp="C", exposure=anchor["exposure"])
    with Pricer(native, backend, threads, [normalized], order=order, dense=True) as engine:
        affine = float(engine.price(physical)[0, 0])
    grid = curve["time_value"][0][curve["strikes"].index(1.)] / 100
    if not 0 < min(grid, affine) or max(grid, affine) >= 1:
        raise ValueError("le raccord exige deux primes ATM positives et inférieures au forward")
    w = curve["core_share"]
    if not 0 < w < 1:
        raise ValueError("le raccord exige un poids intérieur pour chacune des deux lois")
    m0 = min(affine, grid) / 10
    t0 = t1 * (m0 / (w*affine + (1-w)*grid))**2
    slope = next((s["fitted_training_slope"] for s in model["short_skew_calibration"]
                  if s.get("used") and abs(s["days"]-365*t1) < 1.e-8), 0.)
    raw = -slope * t1**(.5-exponent) * t0**exponent / math.sqrt(2*math.pi)
    d = max(-.20, min(.20, raw))
    return {"family": "short_limit", "curve": curve, "first_atoms": atoms,
            "short": {"H": exponent, "T0": t0, "T1": t1, "m0": m0, "d": d,
                      "amplitude_clipped": d != raw, "training_slope": slope,
                      "limit": -math.sqrt(2*math.pi)*d/t0**exponent,
                      "anchor_exposure": anchor["exposure"], "affine_atm": affine, "grid_atm": grid}}


def law(short, t):
    r = t / short["T0"]
    m = short["m0"] * math.sqrt(r)
    p = (1-m)/2 + short["d"] * r**short["H"]
    return m, p, 2*m/(1-p), 2*m/p


def early_price(short, t, k, call):
    m, _, a, b = law(short, t)
    z = math.expm1(k)
    value = m * max(1 - abs(z)/(b if z >= 0 else a), 0.)**2
    return value + max(-z if call else z, 0.)


def exact_skew(short, t):
    m, _, _, _ = law(short, t)
    half_vol = math.sqrt(2) * float(erfinv(m))
    density = math.exp(-half_vol**2/2) / math.sqrt(2*math.pi)
    return -short["d"] * (t / short["T0"])**short["H"] / (math.sqrt(t)*density)


def bridge_grid(atoms, short, weight, x, call):
    # Exact payoff integral over each linear segment of the interpolated quantile.
    _, p, a, b = law(short, short["T0"])
    split = 1-p
    def first_quantile(u):
        return 1-a+a*u/split if u <= split else 1+b*(u-split)/p
    total = left = 0.
    for j, (target, prob) in enumerate(atoms):
        right = min(1., left + prob) if j < len(atoms)-1 else 1.
        cuts = (left, split, right) if left < split < right else (left, right)
        for low, high in zip(cuts, cuts[1:]):
            y = (1-weight)*first_quantile(low) + weight*target - x
            z = (1-weight)*first_quantile(high) + weight*target - x
            if not call:
                y, z = -z, -y
            if y >= 0:
                total += (high-low)*(y+z)/2
            elif z > 0:
                total += (high-low)*z*z/(2*(z-y))
        left = right
    return total


def bridge_weight(t, short, atoms, w):
    # Choose the clock so the normalized ATM premium is proportional to sqrt(T).
    t0, t1 = short["T0"], short["T1"]
    m0, end_affine = short["m0"], short["affine_atm"]
    end = w*end_affine + (1-w)*short["grid_atm"]
    fraction = (t-t0)/(t1-t0) * (math.sqrt(t1)+math.sqrt(t0))/(math.sqrt(t)+math.sqrt(t0))
    target = m0 + fraction*(end-m0)
    def error(lam):
        a = (1-lam)*m0 + lam*end_affine
        return w*a + (1-w)*bridge_grid(atoms,short,lam,1.,True) - target
    if error(0.) >= 0:
        return 0.
    if error(1.) <= 0:
        return 1.
    return brentq(error,0.,1.,xtol=2e-14)


def prices(native, backend, threads, rows, physical, variant, order, dense):
    short, curve = variant["short"], variant["curve"]
    t0, t1, w = short["T0"], short["T1"], curve["core_share"]
    out = np.empty(len(rows))
    long_ids, mid_ids = [], []
    for i, row in enumerate(rows):
        t = row["T"]
        if t <= 0:
            raise ValueError("échéance strictement future requise")
        if t >= t1:
            long_ids.append(i)
        elif t > t0:
            mid_ids.append(i)
        else:
            out[i] = row["F"]*row["D"]*early_price(short, t, row["k"], row["cp"] == "C")
    if long_ids:
        long_rows = [rows[i] for i in long_ids]
        with Pricer(native, backend, threads, long_rows, order=order, dense=dense) as engine:
            out[long_ids] = surface_prices(long_rows, engine.price(physical)[0], curve)
    if mid_ids:
        anchor = [dict(rows[i], T=t1, exposure=short["anchor_exposure"]) for i in mid_ids]
        with Pricer(native, backend, threads, anchor, order=order, dense=dense) as engine:
            terminal = engine.price(physical)[0]
        times = {rows[i]["T"] for i in mid_ids}
        weights = {t:bridge_weight(t,short,variant["first_atoms"],w) for t in times}
        for i, end in zip(mid_ids, terminal):
            row = rows[i]
            lam = weights[row["T"]]
            call = row["cp"] == "C"
            df = row["F"]*row["D"]
            start = early_price(short, t0, row["k"], call)
            grid = bridge_grid(variant["first_atoms"], short, lam, row["K"]/row["F"], call)
            out[i] = w*((1-lam)*df*start + lam*end) + (1-w)*df*grid
    return out
