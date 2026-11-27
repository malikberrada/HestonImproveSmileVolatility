import unittest

import numpy as np

from hr.calibration import Loss, specification
from hr.native import BASE
from hr.spread_prior import PilotLoss, PriceRidge, pilot_grid, pooled_rmse


class LinearPricer:
    def __init__(self, mids, scales):
        self.group = np.zeros(len(mids), dtype=int)
        self.panel = [dict(mid=m, scale=s) for m, s in zip(mids, scales)]
        self.coefficients = np.arange(1, 1 + 16 * len(mids)).reshape(len(mids), 16) / 200

    def price(self, physical):
        return np.atleast_2d(physical) @ self.coefficients.T


class PricePriorTests(unittest.TestCase):
    def test_penalized_objective_and_jacobian(self):
        spec = specification("Etendu", True)
        obs = Loss(LinearPricer([4.0, 7.0, 15.0], [2.0, 3.0, 8.0]), spec, "market")
        grid = Loss(LinearPricer([7.0, 17.0], [1.0, 1.0]), spec, "points")
        loss = PriceRidge(obs, grid, 0.1, 10, 0.8, 5.3)
        u = np.linspace(0.25, 0.75, len(spec.ids))
        ids = [j for j, i in enumerate(spec.ids) if i not in (0, 5)]
        deviations = (u - spec.unit(spec.base))[ids] / 0.25
        expected = obs.score(u)[0] + 0.8 * (
            0.1 * np.mean(deviations**2) + 10 * grid.score(u)[0] / 5.3**2
        )
        self.assertAlmostEqual(float(np.mean(loss.residuals(u) ** 2)), expected, places=11)
        steps = np.eye(len(u)) * 1.0e-6
        numerical = ((loss.residuals(u + steps) - loss.residuals(u - steps)) / 2.0e-6).T
        np.testing.assert_allclose(
            loss.jacobian(u, np.arange(len(u))), numerical, rtol=2.0e-5, atol=2.0e-7
        )

    def test_pilot_weights_and_grid(self):
        pricer = LinearPricer([10, 11, 12], [1, 2, 6])
        loss = PilotLoss(pricer)
        u = loss.spec.unit(loss.spec.base)
        raw = pricer.price(loss.spec.pack(u))[0] - loss.mid
        self.assertAlmostEqual(loss.score(u)[0], np.average(raw**2, weights=1 / (2 + loss.scale)))
        rows = [
            dict(series="A", T=0.1, exposure=0, F=100, D=1),
            dict(series="B", T=0.4, exposure=1, F=120, D=0.98),
        ]
        contracts = pilot_grid(rows, BASE)
        self.assertEqual(len(contracts), 10)
        self.assertEqual(pilot_grid([*rows, dict(rows[0], mid=1e8, K=1)], BASE), contracts)
        for start, source in zip((0, 5), rows):
            grid = contracts[start : start + 5]
            self.assertEqual(grid[2]["K"], source["F"])
            np.testing.assert_allclose([r["k"] for r in grid], [-r["k"] for r in reversed(grid)])
            self.assertTrue(
                all(r["mid"] == 0 and r["exposure"] == source["exposure"] for r in grid)
            )

    def test_selection_weights_each_contract_equally(self):
        folds = [
            {"validation": 1, "validation_points_sse": [16, 0]},
            {"validation": 9, "validation_points_sse": [0, 25]},
        ]
        np.testing.assert_allclose(pooled_rmse(folds), np.sqrt([1.6, 2.5]))
        self.assertEqual(np.argmin(pooled_rmse(folds)), 0)
