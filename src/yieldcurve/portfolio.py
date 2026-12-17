"""Portfolio factor sensitivity, shock scenarios and a stylized
leveraged-portfolio case study.

The example portfolio holds zero-coupon positions at the five curve
tenors. Zero-coupon instruments keep the mapping from curve moves to P&L
transparent: each position's DV01 is known in closed form, and factor
DV01s follow by combining position DV01s with the regression loadings of
each tenor on the level/slope/curvature factors.
"""

from __future__ import annotations

import numpy as np

from .factors import FACTOR_NAMES


class ZeroCouponPortfolio:
    """Zero-coupon positions at fixed tenors, valued off observed yields."""

    def __init__(self, tenors, face_amounts, yields_pct):
        self.tenors = np.asarray(tenors, dtype=float)
        self.face = np.asarray(face_amounts, dtype=float)
        self.yields_pct = np.asarray(yields_pct, dtype=float)
        if not (len(self.tenors) == len(self.face) == len(self.yields_pct)):
            raise ValueError("tenors, face_amounts and yields must align")

    def prices(self, yields_pct=None) -> np.ndarray:
        """Position values under the given yields (percent)."""
        y = self.yields_pct if yields_pct is None else np.asarray(yields_pct, float)
        return self.face * (1.0 + y / 100.0) ** (-self.tenors)

    def value(self, yields_pct=None) -> float:
        return float(np.sum(self.prices(yields_pct)))

    def dv01_by_tenor(self) -> np.ndarray:
        """DV01 of each position: value change magnitude per +1bp in its
        own tenor yield (positive number = loss when yields rise)."""
        values = self.prices()
        modified_duration = self.tenors / (1.0 + self.yields_pct / 100.0)
        return values * modified_duration * 1e-4

    def factor_dv01(self, loadings: np.ndarray) -> dict:
        """DV01 with respect to each factor.

        ``loadings`` is the tenors x factors matrix from the yield-on-factor
        regressions: a 1bp move in factor f moves tenor i's yield by
        ``loadings[i, f]`` bp, so factor DV01 is the DV01-weighted sum of
        loadings.
        """
        loadings = np.asarray(loadings, dtype=float)
        if loadings.shape != (len(self.tenors), len(FACTOR_NAMES)):
            raise ValueError("loadings shape does not match portfolio/factors")
        values = self.dv01_by_tenor() @ loadings
        return {name: float(values[j]) for j, name in enumerate(FACTOR_NAMES)}

    def pnl_factor_shock(self, loadings: np.ndarray, shock_bp: dict) -> float:
        """Linear (factor-duration) P&L approximation for a factor shock.

        ``shock_bp`` maps factor names to moves in basis points.
        """
        fdv01 = self.factor_dv01(loadings)
        return float(-sum(fdv01[name] * shock_bp.get(name, 0.0) for name in FACTOR_NAMES))

    def pnl_exact_tenor_shifts(self, shifts_bp) -> float:
        """Exact repricing P&L under tenor yield shifts in basis points."""
        shifted = self.yields_pct + np.asarray(shifts_bp, dtype=float) / 100.0
        return self.value(shifted) - self.value()


def scenario_table(portfolio: ZeroCouponPortfolio, loadings: np.ndarray) -> list[dict]:
    """Standard factor-shock scenarios with linear vs exact P&L.

    Exact P&L reprices the portfolio after translating the factor shock
    into tenor shifts through the loadings matrix, so the gap between the
    two columns isolates convexity/nonlinearity rather than curve-shape
    approximation.
    """
    scenarios = {
        "Parallel +100bp (level)": {"level": 100.0},
        "Parallel -100bp (level)": {"level": -100.0},
        "Steepener (slope +100bp)": {"slope": 100.0},
        "Flattener (slope -100bp)": {"slope": -100.0},
        "Curvature +50bp (belly cheapens)": {"curvature": 50.0},
        "Bear steepener (level +50, slope +50)": {"level": 50.0, "slope": 50.0},
    }
    rows = []
    for label, shock in scenarios.items():
        shock_vector = np.array([shock.get(name, 0.0) for name in FACTOR_NAMES])
        tenor_shifts = loadings @ shock_vector
        rows.append(
            {
                "scenario": label,
                "factor_shock_bp": shock,
                "implied_tenor_shifts_bp": {
                    str(t): float(s) for t, s in zip(portfolio.tenors, tenor_shifts)
                },
                "linear_pnl": portfolio.pnl_factor_shock(loadings, shock),
                "exact_pnl": portfolio.pnl_exact_tenor_shifts(tenor_shifts),
            }
        )
    return rows


def leveraged_portfolio_case(
    equity: float = 100.0,
    leverage: float = 3.0,
    asset_modified_duration: float = 12.0,
    shocks_bp=range(0, 351, 25),
) -> dict:
    """Stylized leveraged long-duration portfolio under rising rates.

    This is an illustrative calculation in the spirit of the 1994 Orange
    County pool failure -- a leveraged holder of long-duration structured
    notes whose equity was wiped out as the Federal Reserve raised rates
    by roughly 300bp during 1994 -- not a reconstruction of that
    portfolio. Parameters are stated explicitly so the arithmetic can be
    audited: assets equal ``leverage`` times equity, losses are
    ``assets * duration * yield rise`` (convexity and funding costs
    ignored, both of which would worsen the outcome once margin calls
    force selling into a falling market).
    """
    assets = equity * leverage
    rows = []
    for shock_bp in shocks_bp:
        loss = assets * asset_modified_duration * shock_bp * 1e-4
        rows.append(
            {
                "parallel_rise_bp": float(shock_bp),
                "asset_loss": float(loss),
                "remaining_equity": float(equity - loss),
                "equity_change_pct": float(-100.0 * loss / equity),
            }
        )
    wipeout_bp = equity / (assets * asset_modified_duration) * 1e4
    return {
        "description": (
            "Stylized illustration only; parameters assumed, not historical "
            "Orange County portfolio data."
        ),
        "equity": equity,
        "leverage_assets_to_equity": leverage,
        "asset_modified_duration": asset_modified_duration,
        "wipeout_parallel_rise_bp": float(wipeout_bp),
        "scenarios": rows,
    }
