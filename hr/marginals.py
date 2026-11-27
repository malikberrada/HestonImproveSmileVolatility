"""Static no-arbitrage calibration of auxiliary unit-mean marginal laws on a strike grid."""

import numpy as np
import osqp
from scipy import sparse

from .native import Pricer

CORE_SHARE = 0.35
KNOTS = np.r_[0.0, np.exp(np.arange(-26, 27) * 0.012), 2.0]
S_OPTIONS = tuple((a, b) for a in (0.03, 0.3, 3.0) for b in (0.0, 0.25, 1.0, 4.0, 16.0))


def interpolation(times, strikes, rows):
    n = len(rows)
    m = len(strikes)
    if m < 2:
        raise ValueError("grille de strikes invalide")
    rr = []
    cc = []
    vv = []
    for i, r in enumerate(rows):
        t = r["T"]
        x = r["K"] / r["F"]
        if x >= strikes[-1]:
            continue
        h = np.searchsorted(strikes, x, side="right") - 1
        z = (x - strikes[h]) / (strikes[h + 1] - strikes[h])
        j = np.searchsorted(times, t)
        if j == len(times):
            ts = [(j - 1, 1.0)]
        elif j == 0:
            ts = [(0, t / times[0])]
        else:
            w = (t - times[j - 1]) / (times[j] - times[j - 1])
            ts = [(j - 1, 1 - w), (j, w)]
        for q, wt in ts:
            for v, ws in ((h, 1 - z), (h + 1, z)):
                if wt * ws:
                    rr.append(i)
                    cc.append(q * m + v)
                    vv.append(wt * ws)
    return sparse.csr_matrix((vv, (rr, cc)), shape=(n, len(times) * m))


def surface_prices(rows, core, curve):
    k = np.asarray(curve["strikes"])
    t = np.asarray(curve["times"])
    y = np.asarray(curve["time_value"]).ravel()
    df = np.array([r["D"] * r["F"] for r in rows])
    intrinsic = np.array(
        [max(0, (1 - r["K"] / r["F"]) * (1 if r["cp"] == "C" else -1)) for r in rows]
    )
    w = curve["core_share"]
    return w * np.asarray(core) + (1 - w) * df * (intrinsic + (interpolation(t, k, rows) @ y) / 100)


class MarginalFit:
    def __init__(self, native, args, train, marks, core):
        self.times = t = np.array(sorted({r["T"] for r in train}))
        self.strikes = k = KNOTS
        n = len(t)
        m = len(k)
        ix = np.arange(m - 2)
        self.prior = np.zeros((n, m))
        for j, ti in enumerate(t):
            r = next(r for r in train if r["T"] == ti)
            panel = [
                dict(
                    F=1.0,
                    D=1.0,
                    T=ti,
                    exposure=r["exposure"],
                    K=x,
                    k=np.log(x),
                    cp="C" if x >= 1 else "P",
                )
                for x in k[1:-1]
            ]
            with Pricer(
                native, args.backend, args.threads, panel, order=max(32, args.order), dense=True
            ) as pr:
                self.prior[j, 1:-1] = 100 * np.maximum(0, pr.price(core)[0])
        # Positive time value, zero at extreme strikes, and call convexity.
        ones = sparse.eye(n * m, format="csr")
        w = (k[1:-1] - k[:-2]) / (k[2:] - k[:-2])
        curv = sparse.coo_matrix(
            (np.r_[1 - w, -np.ones(m - 2), w], (np.tile(ix, 3), np.r_[ix, ix + 1, ix + 2])),
            shape=(m - 2, m),
        ).tocsr()
        bound = -curv @ (100 * np.maximum(1 - k, 0))
        d2 = sparse.kron(sparse.eye(n), curv, format="csr")
        blocks = [ones, d2]
        lower = [np.zeros(n * m), np.tile(bound, n)]
        upper_y = np.full((n, m), 100.0)
        upper_y[:, [0, -1]] = 0
        upper = [upper_y.ravel(), np.full(n * (m - 2), np.inf)]
        if n > 1:
            cal = sparse.kron(
                sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)),
                sparse.eye(m),
            )
            blocks.append(cal)
            lower.append(np.zeros((n - 1) * m))
            upper.append(np.full((n - 1) * m, np.inf))
        self.A = sparse.vstack(blocks, format="csc")
        self.lo = np.concatenate(lower)
        self.hi = np.concatenate(upper)
        self.loss = []
        by_t = {ti: [r for r in train if r["T"] == ti] for ti in t}
        for rows, mark in ((train, False), (marks, True)):
            X = interpolation(t, k, rows)
            if not rows:
                self.loss.append((sparse.csc_matrix((n * m, n * m)), np.zeros(n * m)))
                continue
            with Pricer(native, args.backend, args.threads, rows, order=args.order) as pr:
                px = pr.price(core)[0]
            scale = np.zeros(len(rows))
            F = np.array([r["D"] * r["F"] for r in rows])
            for ti in t:
                ids = np.array([i for i, r in enumerate(rows) if r["T"] == ti], dtype=int)
                if not len(ids):
                    continue
                spread = np.array([r["scale"] for r in by_t[ti]])
                med = np.median(spread)
                weights = np.ones(len(ids)) if mark else 1 / (med + spread)
                trust = 1 if mark else min(1, len(ids) / 6)
                scale[ids] = np.sqrt(trust * weights / weights.sum()) / max(
                    med, 0.00025 * by_t[ti][0]["F"]
                )
            # panel contains OTM quotes and marks. Handle any side of the forward by parity.
            intrinsic = np.array(
                [r["D"] * max(0, (r["F"] - r["K"]) * (1 if r["cp"] == "C" else -1)) for r in rows]
            )
            target = (
                np.array([r["mid"] for r in rows]) - CORE_SHARE * px - (1 - CORE_SHARE) * intrinsic
            ) * scale
            design = sparse.diags(scale * (1 - CORE_SHARE) * F / 100) @ X
            self.loss.append(((design.T @ design).tocsc(), np.asarray(design.T @ target).ravel()))
        # Regularize both the level and the curvature of the correction to the affine price.
        diag = []
        for ti in t:
            g = by_t[ti]
            df = g[0]["D"] * g[0]["F"]
            med = max(np.median([r["scale"] for r in g]), 0.00025 * g[0]["F"])
            diag.append((1 - CORE_SHARE) * df / (100 * med * np.sqrt(m)))
        reg = sparse.diags(np.repeat(diag, m))
        self.penalty = (reg.T @ reg + 25 * (d2 @ reg).T @ (d2 @ reg)).tocsc()
        self.rhs = self.penalty @ self.prior.ravel()

    def fit(self, strength, mark):
        aa, bb = self.loss
        H = aa[0] + mark * bb[0] + strength * self.penalty
        g = aa[1] + mark * bb[1] + strength * self.rhs
        # Scaling the entire objective leaves the minimizer invariant.
        factor = 1 / max(1.0, np.max(H.diagonal()))
        problem = osqp.OSQP()
        problem.setup(
            P=sparse.triu(H * factor, format="csc"),
            q=-g * factor,
            A=self.A,
            l=self.lo,
            u=self.hi,
            verbose=False,
            eps_abs=1e-9,
            eps_rel=1e-9,
            max_iter=100000,
            polishing=True,
        )
        v = problem.solve(raise_error=False)
        if v.info.status_val not in (1, 2):
            raise RuntimeError(v.info.status)
        y = v.x.reshape(len(self.times), -1)
        residual = self.A @ v.x
        err = max(np.max(self.lo - residual), np.max(residual - self.hi), 0)
        if err > 2.0e-7:
            raise ValueError(f"contraintes violées {err}")
        return dict(
            times=self.times.tolist(),
            strikes=self.strikes.tolist(),
            time_value=y.tolist(),
            core_share=CORE_SHARE,
            solver_status=v.info.status,
            max_constraint_error=float(err),
        )
