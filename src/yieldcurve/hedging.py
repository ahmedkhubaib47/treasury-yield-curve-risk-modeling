"""Factor-hedging effectiveness, evaluated out of sample.

Question: how much monthly P&L volatility does hedging actually remove,
and does hedging three factors beat hedging duration (level) alone?

Design (rolling, strictly out of sample):

* At each month-end ``t``, factor loadings are estimated on the
  trailing 60 months of monthly yield changes only -- OLS
  level/slope/curvature loadings on the core panel, and PCA loadings
  on the extended panel.
* The illustrative zero-coupon portfolio (faces 2M/3M/4M/4M/2M at
  3M/2Y/5Y/10Y/30Y) is valued at curve ``t`` and its factor exposures
  (DV01-weighted loadings) computed.
* Hedge positions are zero-coupon instruments at 2Y/10Y/30Y (10Y only
  for the single-factor hedges), sized to neutralise the targeted
  exposures exactly under the estimated loadings.
* Portfolio plus hedge are held for one month and repriced exactly at
  curve ``t+1``. Tenors are held constant (no ageing/roll-down) and no
  transaction costs or funding are charged, so all strategies are
  compared on curve-move P&L alone; hedge turnover is reported as a
  cost proxy.

Strategies: unhedged; level-only (duration hedge); level+slope+
curvature; PC1-only; PC1+PC2+PC3. Because loadings are re-estimated
each month from trailing data, the comparison includes estimation
error and regime change -- an in-sample hedge test would overstate
effectiveness, especially for the three-factor hedges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import changes_bp, compute_factors
from .pca import pca_yield_changes
from .portfolio import ZeroCouponPortfolio
from .regression import regress_yields_on_factors

STRATEGIES = ["unhedged", "level_only", "level_slope_curvature", "pc1_only", "pc1_pc2_pc3"]


def _dv01_per_million_face(tenor: float, yield_pct: float) -> float:
    """DV01 of a 1,000,000-face zero-coupon position at ``tenor``."""
    price = 1_000_000.0 * (1.0 + yield_pct / 100.0) ** (-tenor)
    modified_duration = tenor / (1.0 + yield_pct / 100.0)
    return price * modified_duration * 1e-4


def hedge_face_amounts(
    portfolio_dv01_by_tenor: np.ndarray,
    portfolio_loadings: np.ndarray,
    hedge_tenors,
    hedge_yields_pct,
    hedge_loadings: np.ndarray,
) -> np.ndarray:
    """Hedge face amounts (currency units) neutralising factor exposures.

    ``portfolio_loadings`` is (portfolio tenors x factors) and
    ``hedge_loadings`` is (hedge instruments x factors); the number of
    factors must equal the number of hedge instruments. A negative face
    amount is a short position. Solves ``A h = -exposure`` where column
    ``j`` of ``A`` is instrument ``j``'s factor exposure per unit face.
    """
    portfolio_loadings = np.asarray(portfolio_loadings, dtype=float)
    hedge_loadings = np.asarray(hedge_loadings, dtype=float)
    if hedge_loadings.shape[0] != len(hedge_tenors):
        raise ValueError("hedge_loadings rows must match hedge instruments")
    if hedge_loadings.shape[1] != len(hedge_tenors):
        raise ValueError("need one hedge instrument per targeted factor")
    exposure = np.asarray(portfolio_dv01_by_tenor, dtype=float) @ portfolio_loadings
    dv01_per_face = np.array(
        [
            _dv01_per_million_face(t, y) / 1_000_000.0
            for t, y in zip(hedge_tenors, hedge_yields_pct)
        ]
    )
    # A[f, j] = factor-f exposure of instrument j per unit face.
    matrix = (hedge_loadings * dv01_per_face[:, None]).T
    return np.linalg.solve(matrix, -exposure)


def _hedged_pnl(
    portfolio: ZeroCouponPortfolio,
    next_curve_pct: np.ndarray,
    hedge_tenors,
    hedge_faces: np.ndarray,
    hedge_yields_now_pct,
    hedge_yields_next_pct,
) -> float:
    """Exact one-month P&L of portfolio plus hedge positions."""
    pnl = portfolio.value(next_curve_pct) - portfolio.value()
    for tenor, face, y_now, y_next in zip(
        hedge_tenors, hedge_faces, hedge_yields_now_pct, hedge_yields_next_pct
    ):
        pnl += face * (
            (1.0 + y_next / 100.0) ** (-tenor) - (1.0 + y_now / 100.0) ** (-tenor)
        )
    return float(pnl)


def rolling_hedge_backtest(
    monthly_core: pd.DataFrame,
    monthly_extended: pd.DataFrame,
    face_by_tenor: dict,
    estimation_window: int = 60,
    hedge_tenors=(2.0, 10.0, 30.0),
) -> dict:
    """Rolling out-of-sample hedge-effectiveness backtest (monthly)."""
    core_tenors = [float(t) for t in monthly_core.columns]
    core_changes = changes_bp(monthly_core)
    extended_changes = changes_bp(monthly_extended)
    factor_changes = changes_bp(compute_factors(monthly_core))
    hedge_tenors = [float(t) for t in hedge_tenors]
    single_instrument = [10.0]

    pnl_rows = []
    hedge_face_rows = {name: [] for name in STRATEGIES[1:]}
    # t indexes the curve at which the hedge is set; evaluation months
    # are t+1. Trailing changes ending at or before curve t are the
    # first (t) rows of the changes frames (change i ends at curve i+1
    # in zero-based curve indexing, i.e. changes.iloc[:t]).
    for t in range(estimation_window, len(monthly_core) - 1):
        curve_now = monthly_core.iloc[t]
        curve_next = monthly_core.iloc[t + 1]
        portfolio = ZeroCouponPortfolio(
            tenors=core_tenors,
            face_amounts=[face_by_tenor[tenor] for tenor in core_tenors],
            yields_pct=[curve_now[tenor] for tenor in core_tenors],
        )
        dv01 = portfolio.dv01_by_tenor()
        next_yields = np.array([curve_next[tenor] for tenor in core_tenors])

        trailing_core = core_changes.iloc[t - estimation_window:t]
        trailing_factors = factor_changes.iloc[t - estimation_window:t]
        trailing_extended = extended_changes.iloc[t - estimation_window:t]
        lsc_loadings = regress_yields_on_factors(
            trailing_core, trailing_factors
        )["loadings_matrix"]
        pca_loadings_frame = pca_yield_changes(trailing_extended)["loadings"]
        pca_loadings = pca_loadings_frame.loc[
            core_tenors, ["PC1", "PC2", "PC3"]
        ].to_numpy()

        def faces_for(loadings, n_factors, instruments):
            rows = [core_tenors.index(tenor) for tenor in instruments]
            return hedge_face_amounts(
                dv01,
                loadings[:, :n_factors],
                instruments,
                [curve_now[tenor] for tenor in instruments],
                loadings[rows, :n_factors],
            )

        plans = {
            "level_only": (single_instrument, faces_for(lsc_loadings, 1, single_instrument)),
            "level_slope_curvature": (hedge_tenors, faces_for(lsc_loadings, 3, hedge_tenors)),
            "pc1_only": (single_instrument, faces_for(pca_loadings, 1, single_instrument)),
            "pc1_pc2_pc3": (hedge_tenors, faces_for(pca_loadings, 3, hedge_tenors)),
        }
        row = {
            "date": monthly_core.index[t + 1],
            "unhedged": portfolio.value(next_yields) - portfolio.value(),
        }
        for name, (instruments, faces) in plans.items():
            row[name] = _hedged_pnl(
                portfolio,
                next_yields,
                instruments,
                faces,
                [curve_now[tenor] for tenor in instruments],
                [curve_next[tenor] for tenor in instruments],
            )
            hedge_face_rows[name].append(
                {str(tenor): float(face) for tenor, face in zip(instruments, faces)}
            )
        pnl_rows.append(row)

    pnl = pd.DataFrame(pnl_rows).set_index("date")
    unhedged_variance = float(pnl["unhedged"].var(ddof=1))
    summary = {
        "design": (
            f"Rolling {estimation_window}-month trailing estimation, "
            "one-month holding period, exact repricing, constant "
            "tenors, no transaction costs or funding."
        ),
        "estimation_window_months": estimation_window,
        "evaluation_months": int(len(pnl)),
        "evaluation_start": str(pnl.index.min().date()),
        "evaluation_end": str(pnl.index.max().date()),
        "hedge_instruments_years": hedge_tenors,
        "single_factor_instrument_years": single_instrument,
        "strategies": {},
    }
    for name in STRATEGIES:
        series = pnl[name]
        entry = {
            "monthly_pnl_mean": float(series.mean()),
            "monthly_pnl_std": float(series.std(ddof=1)),
            "mean_abs_monthly_pnl": float(series.abs().mean()),
            "worst_month_pnl": float(series.min()),
            "worst_month": str(series.idxmin().date()),
            "best_month_pnl": float(series.max()),
            "variance_reduction_vs_unhedged_pct": float(
                100.0 * (1.0 - series.var(ddof=1) / unhedged_variance)
            ),
        }
        if name != "unhedged":
            entry["share_of_months_abs_pnl_below_unhedged"] = float(
                np.mean(series.abs() < pnl["unhedged"].abs())
            )
            faces_frame = pd.DataFrame(hedge_face_rows[name], index=pnl.index)
            entry["mean_abs_hedge_face_by_tenor"] = {
                tenor: float(faces_frame[tenor].abs().mean())
                for tenor in faces_frame.columns
            }
            entry["mean_abs_monthly_hedge_turnover"] = float(
                faces_frame.diff().abs().sum(axis=1).mean()
            )
        summary["strategies"][name] = entry
    return {"pnl": pnl, "summary": summary}
