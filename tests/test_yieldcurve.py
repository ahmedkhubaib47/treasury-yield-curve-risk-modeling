"""Tests for factor construction, OLS, portfolio sensitivity and VaR."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from yieldcurve import (  # noqa: E402
    ZeroCouponPortfolio,
    changes_bp,
    compute_factors,
    historical_pnl,
    leveraged_portfolio_case,
    ols,
    synthetic_yields,
    var_es,
)


def sample_yields() -> pd.DataFrame:
    """Two hand-checkable curves."""
    index = pd.to_datetime(["2024-01-31", "2024-02-29"])
    return pd.DataFrame(
        {
            0.25: [5.0, 5.1],
            2.0: [4.5, 4.6],
            5.0: [4.2, 4.3],
            10.0: [4.3, 4.5],
            30.0: [4.5, 4.7],
        },
        index=index,
    )


class TestFactors(unittest.TestCase):
    def test_factor_definitions(self):
        factors = compute_factors(sample_yields())
        first = factors.iloc[0]
        self.assertAlmostEqual(first["level"], np.mean([5.0, 4.5, 4.2, 4.3, 4.5]))
        self.assertAlmostEqual(first["slope"], 4.3 - 5.0)
        self.assertAlmostEqual(first["curvature"], 2 * 4.2 - 5.0 - 4.3)

    def test_parallel_shift_moves_only_level(self):
        yields = sample_yields()
        shifted = yields.copy()
        shifted.iloc[1] = shifted.iloc[0] + 0.50  # +50bp everywhere
        changes = changes_bp(compute_factors(shifted))
        self.assertAlmostEqual(changes.iloc[0]["level"], 50.0, places=8)
        self.assertAlmostEqual(changes.iloc[0]["slope"], 0.0, places=8)
        self.assertAlmostEqual(changes.iloc[0]["curvature"], 0.0, places=8)

    def test_missing_tenor_rejected(self):
        with self.assertRaises(ValueError):
            compute_factors(sample_yields().drop(columns=[30.0]))


class TestOLS(unittest.TestCase):
    def test_recovers_known_coefficients(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(500, 3))
        design = np.column_stack([np.ones(500), x])
        true_beta = np.array([1.5, 2.0, -1.0, 0.5])
        y = design @ true_beta + rng.normal(0, 0.1, 500)
        fit = ols(y, design)
        np.testing.assert_allclose(fit["beta"], true_beta, atol=0.05)
        self.assertGreater(fit["r_squared"], 0.99)


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.portfolio = ZeroCouponPortfolio(
            tenors=[0.25, 2.0, 5.0, 10.0, 30.0],
            face_amounts=[1e6] * 5,
            yields_pct=[4.0] * 5,
        )

    def test_zero_coupon_pricing(self):
        prices = self.portfolio.prices()
        self.assertAlmostEqual(prices[3], 1e6 / 1.04**10, places=4)

    def test_dv01_positive_and_rising_with_tenor(self):
        dv01 = self.portfolio.dv01_by_tenor()
        self.assertTrue(np.all(dv01 > 0))
        self.assertTrue(np.all(np.diff(dv01) > 0))

    def test_factor_dv01_with_identity_like_loadings(self):
        # If every tenor loads 1.0 on level and 0 elsewhere, factor DV01
        # for level equals total DV01.
        loadings = np.zeros((5, 3))
        loadings[:, 0] = 1.0
        factor_dv01 = self.portfolio.factor_dv01(loadings)
        self.assertAlmostEqual(
            factor_dv01["level"], float(np.sum(self.portfolio.dv01_by_tenor()))
        )
        self.assertAlmostEqual(factor_dv01["slope"], 0.0)

    def test_exact_pnl_sign(self):
        pnl = self.portfolio.pnl_exact_tenor_shifts([100.0] * 5)
        self.assertLess(pnl, 0.0)


class TestRisk(unittest.TestCase):
    def test_var_es_on_known_series(self):
        pnl = pd.Series(np.arange(-100.0, 100.0))  # uniform-ish P&L
        result = var_es(pnl, confidence=0.95)
        # 5th percentile of -100..99 is about -90.
        self.assertAlmostEqual(result["var"], 90.05, delta=1.0)
        self.assertGreater(result["expected_shortfall"], result["var"])

    def test_historical_pnl_sign(self):
        factor_changes = pd.DataFrame(
            {"level": [10.0], "slope": [0.0], "curvature": [0.0]},
            index=pd.to_datetime(["2024-01-31"]),
        )
        pnl = historical_pnl(
            factor_changes, {"level": 1000.0, "slope": 0.0, "curvature": 0.0}
        )
        self.assertAlmostEqual(pnl.iloc[0], -10_000.0)


class TestLeveragedCaseAndSynthetic(unittest.TestCase):
    def test_wipeout_arithmetic(self):
        case = leveraged_portfolio_case(
            equity=100.0, leverage=3.0, asset_modified_duration=12.0
        )
        # Loss per bp = 300 * 12 * 1e-4 = 0.36; wipeout at 100/0.36 bp.
        self.assertAlmostEqual(case["wipeout_parallel_rise_bp"], 100 / 0.36, places=6)

    def test_synthetic_yields_deterministic_and_positive(self):
        first = synthetic_yields(seed=123)
        second = synthetic_yields(seed=123)
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue((first > 0).all().all())
        self.assertEqual(list(first.columns), [0.25, 2.0, 5.0, 10.0, 30.0])


if __name__ == "__main__":
    unittest.main()
