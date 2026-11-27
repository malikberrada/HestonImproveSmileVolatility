"""Identify a fast decay in independent forward-variance books with all amplitudes profiled."""

import math
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction

from .market import event_exposure


def slow_multiplier(kappa, days):
    with localcontext() as ctx:
        ctx.prec = 55
        return str((-Decimal(str(kappa))*Decimal(str(days))/365).exp())


def identified(bids, asks, slow, days):
    """Sharp interval in q for unrestricted amplitudes, with exact rational book arithmetic."""
    r = Fraction(str(slow))
    lo, hi = Fraction(0), r
    b, a = [list(map(lambda v: Fraction(str(v)), side)) for side in (bids, asks)]
    if len(b) != 4 or len(a) != 4 or not 0 < r < 1 or not math.isfinite(days) or days <= 0:
        raise ValueError("quatre fenêtres et un multiplicateur lent dans ]0,1[ requis")
    if any(x < 0 or x > y for x, y in zip(b, a)):
        raise ValueError("fourchettes de variance invalides")

    def coeff(z):
        return z[3] - (1+r)*z[2] + r*z[1], -r*z[0] + (1+r)*z[1] - z[2]

    c0, c1 = coeff([a[0], b[1], a[2], b[3]])
    d0, d1 = coeff([b[0], a[1], b[2], a[3]])
    for intercept, slope in ((c0, c1), (-d0, -d1)):
        if slope == 0:
            if intercept > 0:
                return {"status": "empty"}
        elif slope > 0:
            hi = min(hi, -intercept/slope)
        else:
            lo = max(lo, -intercept/slope)
    if lo > hi or hi <= 0 or lo >= r:
        return {"status": "empty"}
    return {"status": "unrestricted" if lo == 0 and hi == r else "point" if lo == hi else "interval",
            "q_exact": [str(lo), str(hi)], "q_open": [lo == 0, hi == r],
            "kappa_per_year": [-math.log(float(hi))*365/days,
                               -math.log(float(lo))*365/days if lo else None],
            "kappa_open": [hi == r, lo == 0],
            "half_life_days": [-days*math.log(2)/math.log(float(lo)) if lo else 0.,
                               -days*math.log(2)/math.log(float(hi))]}


def admits(result, kappa, days):
    if result["status"] == "empty":
        return False
    q = Fraction(slow_multiplier(kappa, days))
    lo, hi = map(Fraction, result["q_exact"])
    left, right = result["q_open"]
    return (lo < q or (q == lo and not left)) and (q < hi or (q == hi and not right))


def forward_rates(params, kappa, days):
    h = days / 365
    fast_loading = 1 + 2*params["ell"]/params["eta"]**2
    fixed = (params["theta_s"] + fast_loading*params["theta_f"] +
             params["C"]*math.gamma(2-params["Y"])*params["G"]**(params["Y"]-2))
    def window(v, theta, speed, j):
        return (v-theta)*math.exp(-speed*h*j)*(-math.expm1(-speed*h))/(speed*h)
    return [fixed + window(params["v_s"], params["theta_s"], params["kappa_s"], j)
            + fast_loading*window(params["v_f"], params["theta_f"], kappa, j)
            for j in range(4)]


def pilot_design(params, asof, events, config, pair):
    choices = []
    for quarter in range(1, 29):
        days = quarter/4
        end = asof + timedelta(days=4*days)
        if event_exposure(asof, end, events, config["window_days"], config["jump_share"]) != 0:
            continue
        r = math.exp(-params["kappa_s"]*days/365)
        margins = []
        for truth, other in (pair, pair[::-1]):
            q = math.exp(-other*days/365)
            c = [-r*q, r+(1+r)*q, -(1+r+q), 1.]
            z = forward_rates(params, truth, days)
            distance = abs(math.fsum(t*v for t,v in zip(c,z)))/sum(map(abs,c))
            margins.append(distance/2)
        choices.append({"window_days": days, "guaranteed_half_width_below": min(margins),
                        "directional_thresholds": margins})
    if not choices:
        return {"selected": None, "grid": choices}
    return {"selected": max(choices, key=lambda x:x["guaranteed_half_width_below"]), "grid": choices}


def input_interval(book, asof, params, events, config, pair):
    if book["kind"] not in ("market", "synthetic") or not book["source"].strip():
        raise ValueError("origine et nature des observations requises")
    if (book["underlying"] != "TAIEX" or book["unit"] != "annualized_variance_decimal"
            or book["payoff"] != "continuous_log_quadratic_variation" or not book.get("independent") is True):
        raise ValueError("quatre cotations indépendantes de variance forward TAIEX de même convention sont requises")
    start = datetime.fromisoformat(book["asof"])
    if start.tzinfo is None or start != asof:
        raise ValueError("horodatage de cotation différent du calibrage")
    rows = book["windows"]
    if len(rows) != 4:
        raise ValueError("quatre fenêtres requises")
    delta = None
    last = asof
    for row in rows:
        begin, end = (datetime.fromisoformat(row[key]) for key in ("start","end"))
        if begin != last or end.tzinfo is None or end <= begin or (delta and end-begin != delta):
            raise ValueError("quatre fenêtres consécutives de même durée à partir du calibrage requises")
        delta, last = end-begin, end
    if event_exposure(asof, last, events, config["window_days"], config["jump_share"]) > 0:
        raise ValueError("une fenêtre recoupe une exposition aux annonces du calibrage")
    days = delta.total_seconds()/86400
    r = slow_multiplier(params["kappa_s"], days)
    result = identified([v["bid"] for v in rows], [v["ask"] for v in rows], r, days)
    return {**result, "kind": book["kind"], "source": book["source"], "asof": book["asof"],
            "window_days": days, "slow_multiplier": r, "fixed_slow_rate": params["kappa_s"],
            "candidates": {str(k): admits(result,k,days) for k in pair}}


def synthetic_book(params, truth, width, days, asof):
    z = forward_rates(params, truth, days)
    return {"kind": "synthetic", "source": "Simulation conditionnelle du noyau affine, courbe sans bruit au milieu",
            "asof": asof.isoformat(), "underlying": "TAIEX", "unit": "annualized_variance_decimal",
            "payoff": "continuous_log_quadratic_variation", "independent": True,
            "simulation_truth_per_year": truth, "half_width": width,
            "windows": [{"start": (asof+timedelta(days=j*days)).isoformat(),
                         "end": (asof+timedelta(days=(j+1)*days)).isoformat(),
                         "bid": format(max(0,v-width),".14f"), "ask": format(v+width,".14f")}
                        for j,v in enumerate(z)]}


def compatible_core(book, interval, params, pair):
    """Find a positive affine core and verify all four books at a representative admissible speed."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

    if interval["status"] in ("empty", "unrestricted"):
        return None
    days = interval["window_days"]
    low, high = interval["kappa_per_year"]
    nominal = params["kappa_f"]
    inside = lambda k: admits(interval, k, days)
    candidates = [nominal] if inside(nominal) else []
    if high is not None:
        candidates.append((low+high)/2)
    candidates.extend(k for k in pair if inside(k))
    lo_q, hi_q = map(lambda v: float(Fraction(v)), interval["q_exact"])
    for frac in (.50,.25,.75,.125,.875,.01,.99):
        q = lo_q + frac*(hi_q-lo_q)
        if q > 0:
            candidates.append(-math.log(q)*365/days)
    bid = np.array([float(v["bid"]) for v in book["windows"]])
    ask = np.array([float(v["ask"]) for v in book["windows"]])
    columns = ("v_s","theta_s","v_f","theta_f")
    prior = np.array([params[k] for k in columns])
    offsets = {**params, **dict.fromkeys(columns,0.)}
    for kappa in dict.fromkeys(candidates):
        if not 0 < kappa or not math.isfinite(kappa) or kappa <= params["kappa_s"]:
            continue
        offset = np.array(forward_rates(offsets,kappa,days))
        matrix = np.stack([np.array(forward_rates({**offsets,n:1.},kappa,days))-offset for n in columns],axis=1)
        lower, upper = bid-offset, ask-offset
        admissible = linprog(np.zeros(4),A_ub=np.vstack((matrix,-matrix)),b_ub=np.r_[upper,-lower],
                             bounds=[(.0002,.60)]*4,method="highs")
        if not admissible.success:
            continue
        # Choose the nearest initial/long levels among those lying in all four observed books.
        adjusted = minimize(lambda x: .5*np.sum((x-prior)**2), admissible.x,
                            jac=lambda x: x-prior, method="SLSQP",
                            bounds=Bounds(.0002,.60),constraints=LinearConstraint(matrix,lower,upper),
                            options={"ftol":1e-14,"maxiter":150})
        for x in (adjusted.x, admissible.x):
            p = {**params,**dict(zip(columns,x.tolist())),"kappa_f":float(kappa)}
            pred = np.array(forward_rates(p,kappa,days))
            violation = float(max(0., max(bid-pred), max(pred-ask)))
            if violation <= 2e-11:
                return {"parameters":p, "predicted_window_rates":pred.tolist(),
                        "max_book_violation":violation, "representative_kappa":float(kappa)}
    return None
