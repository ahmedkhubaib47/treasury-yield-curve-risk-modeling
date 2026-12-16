"""Historical scenario replays with portfolio P&L decomposition.

Each scenario applies the *actual* curve move between two observed
dates to a clearly specified illustrative portfolio: the same
zero-coupon face amounts used throughout this repository
(2M/3M/4M/4M/2M at 3M/2Y/5Y/10Y/30Y), valued at the scenario-start
curve and repriced exactly at the scenario-end curve. The portfolio is
stylised -- constant tenors, no coupons, no ageing or roll-down over
the window, no funding or transaction costs -- so the P&L isolates the
curve move and nothing else. It is not any real investor's book.

P&L is decomposed two ways:

* **By maturity bucket** -- exact repricing P&L of each position; the
  buckets sum to total P&L exactly.
* **By factor** -- linear attribution ``-sum(factor DV01 x factor
  change)`` for level/slope/curvature, using factor DV01s at the
  scenario-start curve and full-sample OLS loadings. The residual
  (exact minus linear attribution) collects convexity and the part of
  the curve move the three factors do not span. Full-sample loadings
  are used for attribution only; this is an ex-post decomposition, not
  a forecast, so the look-ahead in the loadings does not flatter any
  predictive claim.

Windows are defined from the data (see ``HISTORICAL_SCENARIOS``):
endpoints are observable turning points in the 10Y yield rather than
round calendar dates, except the March 2020 calendar window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import FACTOR_NAMES, compute_factors
from .portfolio import ZeroCouponPortfolio

# (label, start, end, window rationale). Dates are resolved to the last
# available observation on or before the stated date.
HISTORICAL_SCENARIOS = [
    (
        "2013 taper tantrum",
        "2013-05-01",
        "2013-09-05",
        "Start is the 2013 low in the 10Y yield (1.66%); end is the "
        "early-September local peak (2.98%) before the September FOMC "
        "meeting decided against tapering.",
    ),
    (
        "March 2020 COVID rally (calendar month)",
        "2020-02-28",
        "2020-03-31",
        "Calendar March 2020: flight-to-quality rally plus emergency "
        "policy easing; front-end yields collapsed most.",
    ),
    (
        "March 2020 dash-for-cash (9-18 Mar)",
        "2020-03-09",
        "2020-03-18",
        "Within March 2020, the liquidity-driven sell-off leg: long "
        "yields rose sharply (10Y 0.54% to 1.18%) while bills rallied, "
        "a steepening twist rather than a parallel shift.",
    ),
    (
        "2022 tightening sell-off",
        "2021-12-31",
        "2022-10-24",
        "From the last observation of 2021 to the 2022 peak in the 10Y "
        "yield (4.25% on 2022-10-24); front-end yields rose most as "
        "policy-rate expectations repriced.",
    ),
]


def _resolve_date(daily: pd.DataFrame, target: str) -> pd.Timestamp:
    """Last observation date on or before ``target``."""
    eligible = daily.index[daily.index <= pd.Timestamp(target)]
    if len(eligible) == 0:
        raise ValueError(f"no observation on or before {target}")
    return eligible[-1]


def replay_scenario(
    daily_core: pd.DataFrame,
    daily_extended: pd.DataFrame,
    face_by_tenor: dict,
    loadings: np.ndarray,
    label: str,
    start: str,
    end: str,
    rationale: str,
) -> dict:
    """Replay one historical curve move on the illustrative portfolio.

    ``daily_core`` supplies the portfolio-tenor curves; ``daily_extended``
    supplies the full 10-tenor move for reporting. ``loadings`` is the
    core-tenor x factor OLS loadings matrix used for factor attribution.
    """
    start_date = _resolve_date(daily_core, start)
    end_date = _resolve_date(daily_core, end)
    if end_date <= start_date:
        raise ValueError("scenario end must be after start")
    tenors = [float(t) for t in daily_core.columns]
    start_curve = daily_core.loc[start_date]
    end_curve = daily_core.loc[end_date]
    portfolio = ZeroCouponPortfolio(
        tenors=tenors,
        face_amounts=[face_by_tenor[t] for t in tenors],
        yields_pct=[start_curve[t] for t in tenors],
    )
    start_values = portfolio.prices()
    end_values = portfolio.prices([end_curve[t] for t in tenors])
    bucket_pnl = end_values - start_values
    total_pnl = float(np.sum(bucket_pnl))
    start_value = float(np.sum(start_values))

    # Factor attribution at the scenario-start curve.
    factors = compute_factors(
        daily_core.loc[[start_date, end_date]]
    )
    factor_changes_bp = (factors.iloc[1] - factors.iloc[0]) * 100.0
    factor_dv01 = portfolio.factor_dv01(loadings)
    factor_pnl = {
        name: float(-factor_dv01[name] * factor_changes_bp[name])
        for name in FACTOR_NAMES
    }
    linear_pnl = float(sum(factor_pnl.values()))

    extended_start = daily_extended.loc[_resolve_date(daily_extended, start)]
    extended_end = daily_extended.loc[_resolve_date(daily_extended, end)]
    return {
        "scenario": label,
        "window_rationale": rationale,
        "start_date": str(start_date.date()),
        "end_date": str(end_date.date()),
        "portfolio_note": (
            "Stylised illustrative zero-coupon portfolio (faces "
            "2M/3M/4M/4M/2M at 3M/2Y/5Y/10Y/30Y), constant tenors, "
            "exact repricing; no ageing, roll-down, funding or costs."
        ),
        "start_curve_pct": {str(t): float(start_curve[t]) for t in tenors},
        "end_curve_pct": {str(t): float(end_curve[t]) for t in tenors},
        "yield_change_bp_extended_panel": {
            str(float(t)): float((extended_end[t] - extended_start[t]) * 100.0)
            for t in daily_extended.columns
        },
        "portfolio_value_start": start_value,
        "portfolio_value_end": float(np.sum(end_values)),
        "total_pnl": total_pnl,
        "total_pnl_pct_of_start_value": 100.0 * total_pnl / start_value,
        "dv01_by_tenor_at_start": {
            str(t): float(d)
            for t, d in zip(tenors, portfolio.dv01_by_tenor())
        },
        "modified_duration_at_start": float(
            np.sum(portfolio.dv01_by_tenor()) * 1e4 / start_value
        ),
        "pnl_by_maturity_bucket": {
            str(t): float(p) for t, p in zip(tenors, bucket_pnl)
        },
        "factor_changes_bp": {
            name: float(factor_changes_bp[name]) for name in FACTOR_NAMES
        },
        "factor_dv01_at_start": factor_dv01,
        "pnl_by_factor_linear": factor_pnl,
        "linear_factor_pnl_total": linear_pnl,
        "residual_exact_minus_linear": total_pnl - linear_pnl,
    }


def historical_scenario_table(
    daily_core: pd.DataFrame,
    daily_extended: pd.DataFrame,
    face_by_tenor: dict,
    loadings: np.ndarray,
) -> list[dict]:
    """Replay all scenarios in ``HISTORICAL_SCENARIOS``."""
    return [
        replay_scenario(
            daily_core, daily_extended, face_by_tenor, loadings,
            label, start, end, rationale,
        )
        for label, start, end, rationale in HISTORICAL_SCENARIOS
    ]
