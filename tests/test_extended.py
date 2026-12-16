"""Tests for curve fitting, PCA, scenarios, hedging and VaR backtesting."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from yieldcurve import (  # noqa: E402
    EXTENDED_TENORS,
    daily_portfolio_pnl,
    fit_curve_history,
    fit_nelson_siegel,
    fit_svensson,
    hedge_face_amounts,
    kupiec_test,
    nelson_siegel_yield,
    pca_yield_changes,
    replay_scenario,
    rolling_hedge_backtest,
    rolling_var_backtest,
    svensson_yield,
    synthetic_yields,
    traffic_light_zone,
)

MATURITIES = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
FACE = {0.25: 2_000_000, 2.0: 3_000_000, 5.0: 4_000_000,
        10.0: 4_000_000, 30.0: 2_000_000}


class TestCurveFitting(unittest.TestCase):
    def test_nelson_siegel_recovers_known_parameters(self):
        yields = nelson_siegel_yield(MATURITIES, 4.0, -2.0, 1.5, 2.0)
        fit = fit_nelson_siegel(MATURITIES, yields)
        self.assertAlmostEqual(fit["params"]["beta0"], 4.0, places=4)
        self.assertAlmostEqual(fit["params"]["beta1"], -2.0, places=4)
        self.assertAlmostEqual(fit["params"]["beta2"], 1.5, places=4)
        self.assertAlmostEqual(fit["params"]["tau"], 2.0, places=4)
        self.assertLess(fit["rmse_bp"], 1e-4)

    def test_nelson_siegel_inverted_curve_recovery(self):
        # Inverted shape like late 2022: short rate above long-run level.
        yields = nelson_siegel_yield(MATURITIES, 3.2, 1.6, -0.8, 1.2)
        fit = fit_nelson_siegel(MATURITIES, yields)
        self.assertAlmostEqual(fit["params"]["beta0"], 3.2, places=3)
        self.assertAlmostEqual(fit["params"]["beta1"], 1.6, places=3)
        self.assertLess(fit["rmse_bp"], 1e-3)

    def test_svensson_recovers_known_parameters(self):
        yields = svensson_yield(MATURITIES, 4.0, -2.0, 1.5, -1.0, 1.0, 6.0)
        fit = fit_svensson(MATURITIES, yields)
        self.assertAlmostEqual(fit["params"]["beta0"], 4.0, places=3)
        self.assertAlmostEqual(fit["params"]["beta1"], -2.0, places=3)
        self.assertAlmostEqual(fit["params"]["beta2"], 1.5, places=3)
        self.assertAlmostEqual(fit["params"]["beta3"], -1.0, places=3)
        self.assertAlmostEqual(fit["params"]["tau1"], 1.0, places=3)
        self.assertAlmostEqual(fit["params"]["tau2"], 6.0, places=3)
        self.assertLess(fit["rmse_bp"], 1e-3)

    def test_svensson_fits_no_worse_than_nelson_siegel_on_noisy_curve(self):
        rng = np.random.default_rng(11)
        yields = (
            svensson_yield(MATURITIES, 3.5, -1.5, 2.0, -1.2, 0.8, 5.0)
            + rng.normal(0, 0.02, len(MATURITIES))
        )
        ns_fit = fit_nelson_siegel(MATURITIES, yields)
        sv_fit = fit_svensson(MATURITIES, yields)
        self.assertLessEqual(sv_fit["rmse_bp"], ns_fit["rmse_bp"] + 0.5)

    def test_fitted_parameters_respect_bounds(self):
        # A kinked curve that tempts unbounded Svensson fits to explode.
        yields = np.array([5.0, 4.8, 4.6, 4.4, 4.3, 4.2, 4.3, 4.5, 5.2, 4.9])
        fit = fit_svensson(MATURITIES, yields)
        self.assertLessEqual(abs(fit["params"]["beta3"]), 15.0)
        self.assertGreaterEqual(fit["params"]["tau2"],
                                1.5 * fit["params"]["tau1"] - 1e-6)

    def test_fit_history_shapes_and_summary(self):
        index = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"])
        panel = pd.DataFrame(
            [nelson_siegel_yield(MATURITIES, 4.0, -1.0 - 0.1 * i, 1.0, 2.0)
             for i in range(3)],
            index=index, columns=MATURITIES,
        )
        history = fit_curve_history("nelson_siegel", panel)
        self.assertEqual(history["params"].shape, (3, 4))
        self.assertEqual(history["residuals_bp"].shape, (3, 10))
        self.assertEqual(history["summary"]["curves_fitted"], 3)
        self.assertLess(history["summary"]["rmse_bp"]["max"], 0.01)

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            fit_curve_history("cubic_spline", pd.DataFrame())


class TestPCA(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        # Two true factors with known loading shapes plus small noise.
        level_loading = np.ones(len(MATURITIES))
        slope_loading = np.linspace(-1.0, 1.0, len(MATURITIES))
        scores = rng.normal(0, [30.0, 15.0], size=(400, 2))
        changes = (
            np.outer(scores[:, 0], level_loading)
            + np.outer(scores[:, 1], slope_loading)
            + rng.normal(0, 1.0, size=(400, len(MATURITIES)))
        )
        index = pd.bdate_range("2020-01-01", periods=400)
        self.changes = pd.DataFrame(changes, index=index, columns=MATURITIES)
        self.result = pca_yield_changes(self.changes)

    def test_loadings_orthonormal(self):
        loadings = self.result["loadings"].to_numpy()
        np.testing.assert_allclose(
            loadings.T @ loadings, np.eye(len(MATURITIES)), atol=1e-10
        )

    def test_variance_explained_sums_to_one_and_is_sorted(self):
        variance = self.result["variance_explained"]
        self.assertAlmostEqual(float(np.sum(variance)), 1.0, places=10)
        self.assertTrue(np.all(np.diff(variance) <= 1e-12))
        # Two dominant true factors: PC1+PC2 should capture almost all.
        self.assertGreater(float(np.sum(variance[:2])), 0.98)

    def test_scores_uncorrelated(self):
        corr = self.result["scores"].corr().to_numpy()
        off_diagonal = corr - np.diag(np.diag(corr))
        self.assertLess(float(np.max(np.abs(off_diagonal))), 1e-8)

    def test_sign_conventions(self):
        loadings = self.result["loadings"]
        self.assertGreater(loadings["PC1"].mean(), 0.0)
        self.assertGreater(loadings["PC2"].iloc[-1], 0.0)

    def test_reconstruction_rmse_falls_with_more_pcs(self):
        rmse = self.result["summary"]["reconstruction_rmse_bp"]
        self.assertGreater(rmse["1_pc"], rmse["2_pc"])
        self.assertGreater(rmse["2_pc"], rmse["3_pc"])


def toy_daily_panels():
    """Two-day core/extended panels with a hand-checkable parallel move."""
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    core = pd.DataFrame(
        {0.25: [4.0, 5.0], 2.0: [4.0, 5.0], 5.0: [4.0, 5.0],
         10.0: [4.0, 5.0], 30.0: [4.0, 5.0]},
        index=index,
    )
    extended = pd.DataFrame(
        {float(t): [4.0, 5.0] for t in EXTENDED_TENORS}, index=index
    )
    return core, extended


class TestScenarioReplay(unittest.TestCase):
    def test_parallel_shift_pnl_arithmetic(self):
        core, extended = toy_daily_panels()
        loadings = np.zeros((5, 3))
        loadings[:, 0] = 1.0  # level loading 1 everywhere
        result = replay_scenario(
            core, extended, FACE, loadings,
            "toy +100bp", "2024-01-02", "2024-01-03", "test window",
        )
        # Exact P&L: sum over positions of face*(1.05^-t - 1.04^-t).
        expected = sum(
            face * (1.05 ** (-tenor) - 1.04 ** (-tenor))
            for tenor, face in FACE.items()
        )
        self.assertAlmostEqual(result["total_pnl"], expected, places=4)
        # Buckets sum to the total.
        self.assertAlmostEqual(
            sum(result["pnl_by_maturity_bucket"].values()),
            result["total_pnl"], places=6,
        )
        # A parallel +100bp move is level +100, slope/curvature 0.
        self.assertAlmostEqual(result["factor_changes_bp"]["level"], 100.0)
        self.assertAlmostEqual(result["factor_changes_bp"]["slope"], 0.0)
        self.assertAlmostEqual(result["factor_changes_bp"]["curvature"], 0.0)
        # Linear attribution understates the loss (convexity residual > 0
        # when yields rise: exact loss is smaller than linear estimate).
        self.assertLess(result["linear_factor_pnl_total"], result["total_pnl"])
        self.assertGreater(result["residual_exact_minus_linear"], 0.0)

    def test_scenario_dates_resolve_to_prior_observation(self):
        core, extended = toy_daily_panels()
        loadings = np.zeros((5, 3))
        loadings[:, 0] = 1.0
        result = replay_scenario(
            core, extended, FACE, loadings,
            "toy", "2024-01-02", "2024-01-07", "weekend end date",
        )
        self.assertEqual(result["end_date"], "2024-01-03")


class TestHedging(unittest.TestCase):
    def test_hedge_faces_neutralise_exposures(self):
        # Portfolio DV01s and loadings chosen so the algebra is exact.
        dv01 = np.array([100.0, 500.0, 1500.0, 2400.0, 1200.0])
        loadings = np.array([
            [1.0, -0.5, -0.1],
            [1.0, -0.4, 0.4],
            [1.0, -0.1, 0.35],
            [1.0, 0.4, -0.1],
            [1.0, 0.7, -0.5],
        ])
        hedge_tenors = [2.0, 10.0, 30.0]
        hedge_yields = [4.0, 4.0, 4.0]
        faces = hedge_face_amounts(
            dv01, loadings, hedge_tenors, hedge_yields,
            loadings[[1, 3, 4]],
        )
        # Recompute net exposure including hedge positions.
        net = dv01 @ loadings
        for face, tenor, row in zip(faces, hedge_tenors, loadings[[1, 3, 4]]):
            price = face * 1.04 ** (-tenor)
            instrument_dv01 = price * (tenor / 1.04) * 1e-4
            net = net + instrument_dv01 * row
        np.testing.assert_allclose(net, np.zeros(3), atol=1e-6)

    def test_rolling_backtest_reduces_volatility_on_synthetic_data(self):
        # Synthetic fallback data (labelled as such in the pipeline);
        # here it only checks the machinery, not any market claim.
        daily_core = synthetic_yields(seed=5)
        daily_ext = synthetic_yields(seed=5, tenors=EXTENDED_TENORS)
        monthly_core = daily_core.resample("ME").last().dropna()
        monthly_ext = daily_ext.resample("ME").last().dropna()
        result = rolling_hedge_backtest(
            monthly_core, monthly_ext, FACE, estimation_window=60
        )
        strategies = result["summary"]["strategies"]
        self.assertGreater(result["summary"]["evaluation_months"], 50)
        for name in ("level_only", "level_slope_curvature", "pc1_pc2_pc3"):
            self.assertLess(
                strategies[name]["monthly_pnl_std"],
                strategies["unhedged"]["monthly_pnl_std"],
            )
            self.assertGreater(
                strategies[name]["variance_reduction_vs_unhedged_pct"], 50.0
            )


class TestVaRBacktest(unittest.TestCase):
    def test_kupiec_at_expected_rate_is_not_significant(self):
        result = kupiec_test(1000, 10, confidence=0.99)
        self.assertAlmostEqual(result["expected_exceedances"], 10.0)
        self.assertAlmostEqual(result["kupiec_lr"], 0.0, places=8)
        self.assertAlmostEqual(result["kupiec_p_value"], 1.0, places=8)

    def test_kupiec_detects_too_many_exceedances(self):
        result = kupiec_test(250, 12, confidence=0.99)
        self.assertLess(result["kupiec_p_value"], 0.01)

    def test_kupiec_zero_exceedances(self):
        result = kupiec_test(250, 0, confidence=0.99)
        self.assertGreater(result["kupiec_lr"], 0.0)
        self.assertLess(result["kupiec_p_value"], 0.10)

    def test_traffic_light_zones(self):
        self.assertEqual(traffic_light_zone(4), "green")
        self.assertEqual(traffic_light_zone(5), "yellow")
        self.assertEqual(traffic_light_zone(9), "yellow")
        self.assertEqual(traffic_light_zone(10), "red")

    def test_rolling_backtest_exceedance_logic(self):
        # Constant P&L of -100 with one -1000 shock day: historical VaR
        # from a clean window is 100, so only the shock day exceeds.
        index = pd.bdate_range("2020-01-01", periods=400)
        pnl = pd.Series(-100.0, index=index)
        pnl.iloc[300] = -1000.0
        result = rolling_var_backtest(pnl, window=250)
        entry = result["summary"]["results"]["historical_99pct"]
        self.assertEqual(entry["forecasts"], 150)
        self.assertEqual(entry["exceedances"], 1)
        forecasts = result["forecasts"]
        self.assertTrue(bool(forecasts["exceed_99_historical"].iloc[50]))
        self.assertEqual(
            int(forecasts["exceed_99_historical"].sum()), 1
        )

    def test_daily_portfolio_pnl_sign(self):
        core, _ = toy_daily_panels()
        pnl = daily_portfolio_pnl(core, FACE)
        self.assertEqual(len(pnl), 1)
        self.assertLess(float(pnl.iloc[0]), 0.0)  # yields rose 100bp


class TestExtendedSyntheticFallback(unittest.TestCase):
    def test_synthetic_extended_panel_shape(self):
        frame = synthetic_yields(seed=1, tenors=EXTENDED_TENORS)
        self.assertEqual(
            list(frame.columns), [float(t) for t in EXTENDED_TENORS]
        )
        self.assertTrue((frame > 0).all().all())


if __name__ == "__main__":
    unittest.main()
