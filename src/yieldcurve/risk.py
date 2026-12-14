"""Monthly Value at Risk from factor exposures.

Two complementary estimates are produced:

* **Historical simulation** -- apply each historical month's factor
  changes to today's factor DV01s, giving an empirical monthly P&L
  distribution; VaR and Expected Shortfall are read from its tail.
* **Parametric (normal)** -- combine factor DV01s with the covariance
  matrix of factor changes for a closed-form Gaussian VaR.

Both are linear (delta) approximations: they ignore convexity and assume
today's exposures applied to past factor moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .factors import FACTOR_NAMES


def historical_pnl(factor_changes_bp: pd.DataFrame, factor_dv01: dict) -> pd.Series:
    """Monthly portfolio P&L implied by historical factor changes."""
    exposures = np.array([factor_dv01[name] for name in FACTOR_NAMES])
    pnl = -(factor_changes_bp[FACTOR_NAMES].to_numpy() @ exposures)
    return pd.Series(pnl, index=factor_changes_bp.index, name="pnl")


def var_es(pnl: pd.Series, confidence: float = 0.99) -> dict:
    """Value at Risk and Expected Shortfall from a P&L series.

    VaR is reported as a positive loss number.
    """
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must lie between 0.5 and 1")
    quantile = float(np.quantile(pnl, 1.0 - confidence))
    tail = pnl[pnl <= quantile]
    return {
        "confidence": confidence,
        "var": float(-quantile),
        "expected_shortfall": float(-tail.mean()) if len(tail) else float(-quantile),
        "observations": int(len(pnl)),
    }


def parametric_var(
    factor_changes_bp: pd.DataFrame,
    factor_dv01: dict,
    confidence: float = 0.99,
) -> dict:
    """Gaussian VaR from the factor-change covariance matrix."""
    exposures = np.array([factor_dv01[name] for name in FACTOR_NAMES])
    covariance = factor_changes_bp[FACTOR_NAMES].cov().to_numpy()
    pnl_std = float(np.sqrt(exposures @ covariance @ exposures))
    z = float(stats.norm.ppf(confidence))
    return {
        "confidence": confidence,
        "monthly_pnl_std": pnl_std,
        "var": float(z * pnl_std),
    }


def var_report(
    factor_changes_bp: pd.DataFrame,
    factor_dv01: dict,
    portfolio_value: float,
) -> dict:
    """Historical and parametric monthly VaR/ES at 95% and 99%."""
    pnl = historical_pnl(factor_changes_bp, factor_dv01)
    report = {
        "portfolio_value": float(portfolio_value),
        "historical_pnl_std": float(pnl.std(ddof=1)),
        "worst_month_pnl": float(pnl.min()),
        "worst_month": str(pnl.idxmin().date()),
        "best_month_pnl": float(pnl.max()),
    }
    for confidence in (0.95, 0.99):
        key = f"{int(confidence * 100)}pct"
        hist = var_es(pnl, confidence)
        hist["var_pct_of_value"] = 100.0 * hist["var"] / portfolio_value
        hist["es_pct_of_value"] = (
            100.0 * hist["expected_shortfall"] / portfolio_value
        )
        report[f"historical_{key}"] = hist
        report[f"parametric_{key}"] = parametric_var(
            factor_changes_bp, factor_dv01, confidence
        )
    return report
