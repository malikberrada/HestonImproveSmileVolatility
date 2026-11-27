import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma, roots_legendre

from .native import BASE, Pricer, black
from .report import iv


def instrument(t, k=0.0, event=0.0, call=None, forward=100):
    if call is None:
        call = k >= 0
    return {
        "T": t,
        "k": k,
        "exposure": event,
        "F": forward,
        "D": 0.99,
        "K": forward * math.exp(k),
        "cp": "C" if call else "P",
    }


def independent_price(p, t, k, exposure, call):
    # Independent probability inversion at Re(z)=0,1 and numerical Riccati ODE.
    x, w = roots_legendre(24)
    edges = np.array([0.0, 0.5, 2.0, 6.0, 14.0, 32.0, 64.0, 128.0]) / np.sqrt(t)
    half = np.diff(edges) / 2
    u = ((edges[:-1] + half)[:, None] + half[:, None] * x).ravel()
    w = (half[:, None] * w).ravel()
    z = np.r_[1j * u, 1 + 1j * u]
    a = 0.5 * z * (z - 1)
    hp = z * (z - 1) / ((p[14] + 1) * (p[14] + z))

    # DOP853 on the two factor Riccati equations is independent of the native closed form.
    def rhs(s, y):
        ds, df, _acc = y.reshape(3, -1)
        return np.concatenate(
            (
                a + (p[4] * p[3] * z - p[2]) * ds + 0.5 * p[3] ** 2 * ds**2,
                a + p[13] * hp + (p[9] * p[8] * z - p[7]) * df + 0.5 * p[8] ** 2 * df**2,
                p[2] * p[1] * ds + p[7] * p[6] * df,
            )
        )

    sol = solve_ivp(
        rhs,
        (0, t),
        np.zeros(3 * len(z), dtype=complex),
        method="DOP853",
        rtol=2e-10,
        atol=5e-12,
        t_eval=[t],
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    ds, df, acc = sol.y[:, -1].reshape(3, -1)
    lev = (
        p[10]
        * gamma(-p[11])
        * ((p[12] + z) ** p[11] - p[12] ** p[11] - z * ((p[12] + 1) ** p[11] - p[12] ** p[11]))
    )
    moment = np.exp(p[0] * ds + p[5] * df + acc + t * lev + p[15] ** 2 * exposure * a).reshape(
        2, -1
    )
    prob = 0.5 + np.sum(w * (np.exp(-1j * k * u) * moment / (1j * u)).real, axis=1) / math.pi
    c = prob[1] - np.exp(k) * prob[0]
    return float(c if call else c + np.exp(k) - 1)


def check_engine(native, backend, threads, progress):
    progress.stage("Tests numériques", 6, "analytique, quadrature, mécanismes, CPU/GPU")
    instruments = [instrument(t, k, 0.75) for t in (1 / 365, 0.12, 0.65) for k in (-0.09, 0, 0.08)]
    p = BASE.copy()
    p[[3, 8, 10, 13]] = 0
    with Pricer(native, backend, threads, instruments, dense=True, capacity=2) as pr:
        actual = pr.price(p)[0]
        expected = []
        for r in instruments:
            t = r["T"]
            integrated = sum(
                p[i + 1] * t + (p[i] - p[i + 1]) * (-np.expm1(-p[i + 2] * t)) / p[i + 2]
                for i in (0, 5)
            )
            vol = np.sqrt((integrated + p[15] ** 2 * r["exposure"]) / t)
            expected.append(r["D"] * r["F"] * black(r["k"], t, vol, r["cp"] == "C"))
        err_black = float(max(abs(actual - expected)))
        if err_black > 1e-8:
            raise AssertionError(f"Black à variance intégrée : {err_black}")
        progress.tick(1, f"Black max {err_black:.2e} point")
        p = BASE.copy()
        actual = pr.price(p)[0]
        ref = independent_price(p, 0.12, -0.09, 0.75, False) * 99.0
        err_ode = abs(ref - actual[3])
        if err_ode > 2e-7:
            raise AssertionError(f"Riccati ODE / P1-P2 : {err_ode}")
        progress.tick(2, f"ODE indépendante max {err_ode:.2e} point")
        vanilla = p.copy()
        vanilla[[5, 6, 10, 13, 15]] = 0
        cases = np.vstack([p, vanilla, p, vanilla, p])
        single = np.stack([pr.price(v)[0] for v in cases])
        batch_err = float(np.max(np.abs(pr.price(cases) - single)))
        if batch_err > 1e-9:
            raise AssertionError(f"lot : {batch_err}")
        with Pricer(native, backend, threads, instruments) as coarse:
            grid_err = float(np.max(abs(coarse.price(cases) - pr.price(cases))))
        if grid_err > 1e-5:
            raise AssertionError(f"raffinement : {grid_err}")
        progress.tick(3, f"lot {batch_err:.1e} | raffinement {grid_err:.1e}")
        gpu_err = None
        if backend == "cuda":
            with Pricer(native, "cpu", threads, instruments, dense=True) as cpu:
                gpu_err = float(np.max(abs(cpu.price(cases) - pr.price(cases))))
            if gpu_err > 1e-7:
                raise AssertionError(f"écart CPU/CUDA : {gpu_err}")
        progress.tick(
            4, f"écart CPU/CUDA {gpu_err}" if gpu_err is not None else "backend CPU vérifié"
        )
    # Hold total diffusion variance fixed and vary its composition.
    cmp = np.array([p, p])
    cmp[1, 0] = p[5]
    cmp[1, 5] = p[0]
    lev = [float((v[4] * v[3] * v[0] + v[9] * v[8] * v[5]) / (v[0] + v[5])) for v in cmp]
    jump_rates = (p[13] * cmp[:, 5]).tolist()
    if abs(lev[0] - lev[1]) < 1e-3 or abs(jump_rates[0] - jump_rates[1]) < 1e-3:
        raise AssertionError("états des facteurs")
    horizon = 7 / 365
    h = 0.0005
    rs = [instrument(horizon, k) for k in (-h, h)]
    with Pricer(native, backend, threads, rs, dense=True) as equal:
        seven_day_skews = [(iv(rs[1], v[1]) - iv(rs[0], v[0])) / (2 * h) for v in equal.price(cmp)]
    if abs(seven_day_skews[0] - seven_day_skews[1]) < 1e-3:
        raise AssertionError("skews à variance égale")
    progress.tick(5, "variance identique, skews à sept jours et intensités distincts")
    sk = []
    for days in (1.0, 0.1, 0.01, 0.001):
        t = days / 365
        h = 0.01 * np.sqrt(t)
        rs = [instrument(t, k) for k in (-h, h)]
        with Pricer(native, backend, threads, rs, dense=True) as vol_engine:
            prices = vol_engine.price(np.array([p, vanilla]))
            slopes = [(iv(rs[1], vals[1]) - iv(rs[0], vals[0])) / (2 * h) for vals in prices]
        sk.append({"days": days, "extended": float(slopes[0]), "heston": float(slopes[1])})
    if abs(sk[-1]["extended"]) <= abs(sk[0]["extended"]):
        raise AssertionError("skew court terme de contrôle")
    slow_gap, fast_gap, ks, kf = 0.06, -0.035, 1.0, 20.0
    peak = math.log((-kf * fast_gap) / (ks * slow_gap)) / (kf - ks)

    def forward_variance(horizon):
        return 0.06 + slow_gap * math.exp(-ks * horizon) + fast_gap * math.exp(-kf * horizon)

    hump = {
        "at_zero": forward_variance(0),
        "maximum": forward_variance(peak),
        "days_to_peak": 365 * peak,
        "long_run": 0.06,
    }
    if not (hump["maximum"] > hump["at_zero"] > hump["long_run"]):
        raise AssertionError("deux horizons")
    progress.tick(6, "skew court et courbe de variance à bosse éprouvés")
    return {
        "black_max_error_points": err_black,
        "ode_probability_inversion_error_points": err_ode,
        "reference_forward": 100,
        "grid_max_error_points": grid_err,
        "batch_max_error": batch_err,
        "cpu_cuda_max_error_points": gpu_err,
        "short_skew_example": sk,
        "two_speed_example": hump,
        "equal_variance_example": {
            "total": float(cmp[0, 0] + cmp[0, 5]),
            "leverage_per_variance": lev,
            "cox_rates": jump_rates,
            "seven_day_skews": seven_day_skews,
        },
    }


def independent_variant(physical, t, k, exposure, call, variant):
    family = variant.get("family", "identity")
    if family == "clock":
        from .expiry_clock import clock_scales, scale_factors

        scales = clock_scales([t], variant["curve"])
        physical = scale_factors(physical, scales)[0]
    core = independent_price(physical, t, k, exposure, call)
    if family != "marginal":
        return core
    # Independent payoff expectation from the discrete probability masses, including both tails.
    curve = variant["curve"]
    strikes = np.asarray(curve["strikes"])
    tv = np.asarray(curve["time_value"]) / 100
    native_call = np.maximum(1 - strikes, 0)[None, :] + tv
    slopes = np.diff(native_call, axis=1) / np.diff(strikes)[None, :]
    masses = np.diff(np.column_stack((-np.ones(len(tv)), slopes, np.zeros(len(tv)))), axis=1)
    if (
        masses.min() < -3e-7
        or np.max(abs(masses.sum(axis=1) - 1)) > 1e-10
        or np.max(abs(masses @ strikes - 1)) > 1e-7
    ):
        raise ValueError("probabilités ou premier moment de la surface invalides")
    if len(tv) > 1 and np.min(np.diff(native_call, axis=0)) < -1.0e-8:
        raise ValueError("ordre des prix entre échéances invalide")
    sign = 1 if call else -1
    payoff = np.maximum(0, sign * (strikes - math.exp(k)))
    intrinsic = max(0, sign * (1 - math.exp(k)))
    auxiliary = np.interp(t, np.r_[0, curve["times"]], np.r_[intrinsic, masses @ payoff])
    return curve["core_share"] * core + (1 - curve["core_share"]) * auxiliary


def verify_reference(root, progress):
    import csv
    import json

    from .native import NAMES

    jobs = []
    for objective in ("market", "points", "night"):
        folder = root / objective
        if objective == "night" and not (folder / "results.json").exists():
            continue
        run = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        for day, bundle in run["dates"].items():
            for model, fit in bundle["models"].items():
                jobs.append((objective, folder / day, day, model, fit))
    progress.stage(
        "Inversion P1/P2 indépendante", len(jobs), "un contrat réservé par modèle et date"
    )
    result = []
    for i, (objective, folder, day, model, fit) in enumerate(jobs, 1):
        with (folder / (model + "_prices.csv")).open(encoding="utf-8-sig", newline="") as f:
            holdout = [r for r in csv.DictReader(f) if r["test"] == "True"]
        r = min(holdout, key=lambda q: abs(float(q["T"]) * 365 - 7) + 4 * abs(float(q["k"])))
        value = (
            independent_variant(
                [fit["parameters"][n] for n in NAMES],
                float(r["T"]),
                float(r["k"]),
                float(r["exposure"]),
                r["cp"] == "C",
                fit.get("expiry_variant", {}),
            )
            * float(r["D"])
            * float(r["F"])
        )
        delta = abs(value - float(r["price"]))
        result.append(
            {
                "objective": objective,
                "day": day,
                "model": model,
                "series": r["series"],
                "strike": r["K"],
                "side": r["cp"],
                "ode_p1p2_points": value,
                "abs_difference_points": delta,
            }
        )
        progress.tick(i, f"{day} {model} | écart {delta:.3g} point")
        if delta > 0.02:
            raise ValueError(f"écart ODE au-delà de la tolérance : {delta} point")
    return result
