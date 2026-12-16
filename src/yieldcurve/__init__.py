"""Treasury yield curve factor modelling and interest-rate risk."""

from .backtest import (
    daily_portfolio_pnl,
    kupiec_test,
    rolling_var_backtest,
    traffic_light_zone,
)
from .curvefit import (
    fit_curve,
    fit_curve_history,
    fit_nelson_siegel,
    fit_svensson,
    nelson_siegel_yield,
    svensson_yield,
)
from .data import (
    EXTENDED_TENORS,
    TENORS,
    load_extended_yields,
    load_yields,
    month_end,
    synthetic_yields,
)
from .factors import FACTOR_NAMES, changes_bp, compute_factors, factor_summary
from .hedging import hedge_face_amounts, rolling_hedge_backtest
from .pca import compare_with_lsc, pca_yield_changes
from .portfolio import ZeroCouponPortfolio, leveraged_portfolio_case, scenario_table
from .regression import ols, regress_yields_on_factors, subsample_stability
from .risk import historical_pnl, parametric_var, var_es, var_report
from .scenarios import HISTORICAL_SCENARIOS, historical_scenario_table, replay_scenario

__all__ = [
    "TENORS",
    "EXTENDED_TENORS",
    "load_yields",
    "load_extended_yields",
    "month_end",
    "synthetic_yields",
    "FACTOR_NAMES",
    "changes_bp",
    "compute_factors",
    "factor_summary",
    "ZeroCouponPortfolio",
    "leveraged_portfolio_case",
    "scenario_table",
    "ols",
    "regress_yields_on_factors",
    "subsample_stability",
    "historical_pnl",
    "parametric_var",
    "var_es",
    "var_report",
    "fit_curve",
    "fit_curve_history",
    "fit_nelson_siegel",
    "fit_svensson",
    "nelson_siegel_yield",
    "svensson_yield",
    "pca_yield_changes",
    "compare_with_lsc",
    "HISTORICAL_SCENARIOS",
    "historical_scenario_table",
    "replay_scenario",
    "hedge_face_amounts",
    "rolling_hedge_backtest",
    "daily_portfolio_pnl",
    "kupiec_test",
    "rolling_var_backtest",
    "traffic_light_zone",
]
