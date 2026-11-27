from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from .native import BASE, NAMES


@dataclass(frozen=True)
class Spec:
    key: str
    ids: tuple
    lower: np.ndarray
    upper: np.ndarray
    logged: np.ndarray
    base: np.ndarray

    def pack(self, unit):
        a = np.atleast_2d(unit)
        values = self.lower + (self.upper - self.lower) * a
        values[:, self.logged] = np.exp(
            np.log(self.lower[self.logged])
            + a[:, self.logged] * np.log(self.upper[self.logged] / self.lower[self.logged])
        )
        out = np.tile(self.base, (len(a), 1))
        out[:, self.ids] = values
        return out

    def unit(self, physical):
        v = np.array(physical)[list(self.ids)]
        a = (v - self.lower) / (self.upper - self.lower)
        a[self.logged] = np.log(v[self.logged] / self.lower[self.logged]) / np.log(
            self.upper[self.logged] / self.lower[self.logged]
        )
        return np.clip(a, 0, 1)


def specification(key, with_event):
    lo = np.array(
        [
            0.0002,
            0.0002,
            0.12,
            0.035,
            -0.985,
            0.0002,
            0.0002,
            8.0,
            0.035,
            -0.985,
            0.0,
            1.1,
            18.0,
            0.0,
            20.0,
            0.0,
        ]
    )
    hi = np.array(
        [
            0.60,
            0.60,
            7.9,
            6.0,
            0.985,
            0.60,
            0.60,
            120.0,
            6.0,
            0.985,
            0.095,
            1.85,
            18.0,
            300.0,
            20.0,
            0.065,
        ]
    )
    base = BASE.copy()
    if key == "Heston":
        ids = (0, 1, 2, 3, 4)
        # Give the benchmark more room than the union of both factor ranges.
        lo[:5] = [0.0001, 0.0001, 0.03, 0.02, -0.995]
        hi[:5] = [2.4, 2.4, 300.0, 10.0, 0.995]
        base[[5, 6, 10, 13, 15]] = 0.0
    elif key == "DeuxFacteurs":
        ids = tuple(range(10))
        base[[10, 13, 15]] = 0.0
    elif key == "Etendu":
        ids = (*range(12), 13) + ((15,) if with_event else ())
        if not with_event:
            base[15] = 0
    else:
        raise ValueError(key)
    logged = np.array([j in (0, 1, 2, 3, 5, 6, 7, 8) for j in ids])
    return Spec(key, ids, lo[list(ids)], hi[list(ids)], logged, base)


def data_columns(panel):
    mid = np.array([r["mid"] for r in panel])
    scale = np.array([r["scale"] for r in panel])
    return mid, scale


class Loss:
    def __init__(self, pricer, spec, objective="market"):
        self.pricer = pricer
        self.spec = spec
        self.objective = objective
        self.mid, self.scale = data_columns(pricer.panel)
        self.groups = pricer.group
        counts = np.bincount(self.groups)[self.groups]
        self.weights = len(self.mid) / (len(np.unique(self.groups)) * counts)

    def residuals(self, unit):
        p = self.pricer.price(self.spec.pack(unit))
        if self.objective == "points":
            return p - self.mid
        e = (p - self.mid) / self.scale
        # Squared residuals reproduce maturity-weighted pseudo-Huber loss exactly.
        return np.sqrt(2 * self.weights / (np.hypot(1, e) + 1)) * e

    def score(self, unit):
        return np.mean(self.residuals(unit) ** 2, axis=1)

    def jacobian(self, unit, mask=None, raw=False):
        if mask is None:
            mask = np.arange(len(unit))
        x = np.tile(unit, (2 * len(mask), 1))
        ii = np.arange(len(mask))
        h = 2e-5
        x[ii, mask] = np.minimum(1, unit[mask] + h)
        x[ii + len(mask), mask] = np.maximum(0, unit[mask] - h)
        if raw:
            vals = self.pricer.price(self.spec.pack(x)) / self.scale
        else:
            vals = self.residuals(x)
        return (
            (vals[: len(mask)] - vals[len(mask) :])
            / (x[ii, mask] - x[ii + len(mask), mask])[:, None]
        ).T


def refine(loss, initial, active, max_nfev, progress, label):
    active = np.array(active, dtype=int)
    initial = np.array(initial, copy=True)
    if not len(active):
        return initial, float(np.mean(loss.residuals(initial)[0] ** 2)), 0, "fixe"
    calls = 0
    best = np.inf

    def unpack(x):
        u = initial.copy()
        u[active] = x
        return u

    def fun(x):
        nonlocal calls, best
        res = loss.residuals(unpack(x))[0]
        calls += 1
        best = min(best, float(np.mean(res**2)))
        progress.tick(calls, f"{label} | meilleur objectif {best:.5g}")
        return res

    def jac(x):
        return loss.jacobian(unpack(x), active)

    opt = least_squares(
        fun,
        initial[active],
        jac=jac,
        bounds=(0, 1),
        method="trf",
        max_nfev=max_nfev,
        ftol=3e-7,
        xtol=3e-7,
        gtol=1e-6,
        x_scale="jac",
    )
    out = unpack(opt.x)
    progress.tick(
        calls,
        f"{label} | fin {opt.status}, {calls} évaluations | objectif {np.mean(opt.fun**2):.6g}",
        force=True,
    )
    return out, float(np.mean(opt.fun**2)), calls, opt.message


def fit(loss, starts, max_nfev, seed, progress, label, warm=None):
    spec = loss.spec
    dim = len(spec.ids)
    pool = qmc.LatinHypercube(dim, seed=seed).random(max(48, starts * 18))
    anchors = [spec.unit(spec.base)]
    if warm is not None:
        anchors.append(np.clip(warm, 0, 1))
    candidates = np.vstack([anchors, pool])
    progress.stage(f"{label} | présélection", len(candidates), "candidats")
    ranked = []
    for first in range(0, len(candidates), 32):
        xs = candidates[first : first + 32]
        ranked.extend(loss.score(xs).tolist())
        progress.tick(first + len(xs), f"objectif minimal {min(ranked):.5g}")
    chosen = list(np.argsort(ranked)[:starts])
    # A lower-dimensional fit embedded in the richer model is always a candidate.
    if warm is not None and starts > 1 and 1 not in chosen:
        chosen[-1] = 1
    records = []
    best_score = np.inf
    best = None
    for i, idx in enumerate(chosen, 1):
        progress.stage(f"{label} | départ {i}/{len(chosen)}", max_nfev, "budget évaluations")
        x, score, n, msg = refine(
            loss, candidates[idx], np.arange(dim), max_nfev, progress, f"départ {i}"
        )
        records.append(
            {
                "start": int(idx),
                "initial_score": float(ranked[idx]),
                "objective": score,
                "evaluations": n,
                "stop": str(msg),
                "parameters": dict(zip(NAMES, spec.pack(x)[0].tolist())),
            }
        )
        if score < best_score:
            best_score = score
            best = x
    return best, best_score, records


def diagnose(loss, x, budget, points, progress, label):
    spec = loss.spec
    progress.stage(f"{label} | sensibilités", 1, "prix / échelle de spread")
    J = loss.jacobian(x, raw=True) / np.sqrt(len(loss.mid))
    _, sv, Vt = np.linalg.svd(J, full_matrices=False)
    # For m < n, additional exact null directions exist.
    threshold = sv[0] * 1e-4 if len(sv) else 0
    rank = int(np.sum(sv > threshold))
    names = [NAMES[i] for i in spec.ids]
    output = {
        "scaled_singular_values": sv.tolist(),
        "rank_relative_1e_4": rank,
        "free": len(x),
        "condition": (float(sv[0] / sv[-1]) if sv[-1] > 0 and len(sv) == len(x) else None),
        "active_bounds": [n for n, v in zip(names, x) if min(v, 1 - v) < 1e-3],
        "weakest_singular_vector": dict(zip(names, Vt[-1].tolist())),
        "profile_rule": "objective <= 1.05 * min grid/refined objective; local nuisance re-fit, not a confidence interval",
        "profiles": {},
    }
    progress.tick(1, f"rang {rank}/{len(x)}")
    # One-dimensional profiles; nuisance coordinates are optimized at every grid point.
    for name in (
        ("kappa_s", "rho_s")
        if spec.key == "Heston"
        else ("kappa_s", "kappa_f", "rho_f")
        if spec.key == "DeuxFacteurs"
        else ("kappa_s", "kappa_f", "rho_f", "C", "Y", "ell", "event_sd")
    ):
        if name not in names or points == 0:
            continue
        j = names.index(name)
        mask = np.delete(np.arange(len(x)), j)
        grid = np.unique(np.r_[np.linspace(0, 1, points), x[j]])
        base = float(loss.score(x)[0])
        records = []
        for i, g in enumerate(grid, 1):
            p = x.copy()
            p[j] = g
            if abs(g - x[j]) < 1e-12:
                score = base
                n = 0
                msg = "optimum de référence"
            else:
                progress.stage(
                    f"{label} | profil {name} {i}/{len(grid)}",
                    budget,
                    "réoptimisation des autres paramètres",
                )
                p, score, n, msg = refine(loss, p, mask, budget, progress, name)
            records.append(
                {
                    "value": float(spec.pack(p)[0, spec.ids[j]]),
                    "objective": score,
                    "nuisance_evaluations": n,
                    "stop": str(msg),
                    "parameters": dict(zip(NAMES, spec.pack(p)[0].tolist())),
                }
            )
        limit = 1.05 * min(v["objective"] for v in records) + 1e-12
        accepted = [v["value"] for v in records if v["objective"] <= limit]
        output["profiles"][name] = {"grid": records, "accepted_grid": accepted, "threshold": limit}
    return output


def transfer(loss, physical, max_nfev, progress, label):
    spec = loss.spec
    u = spec.unit(physical)
    active = [i for i, j in enumerate(spec.ids) if j in (0, 5)]
    progress.stage(f"{label} | structures figées", max_nfev, "ajustement des variances initiales")
    x, score, n, msg = refine(loss, u, active, max_nfev, progress, "états du jour")
    return spec.pack(x)[0], {
        "objective": score,
        "evaluations": n,
        "stop": str(msg),
        "updated": [NAMES[spec.ids[i]] for i in active],
    }
