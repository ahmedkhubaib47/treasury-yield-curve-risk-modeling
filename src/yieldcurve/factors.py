"""Level / slope / curvature factor construction.

Following the Litterman-Scheinkman tradition, curve movements are
summarised by three interpretable factors built from observed yields
(tenors 3M, 2Y, 5Y, 10Y, 30Y):

* **Level**     -- mean yield across the curve. A parallel shift moves
  level one-for-one and leaves slope and curvature unchanged.
* **Slope**     -- 10Y minus 3M. Positive changes are steepeners.
* **Curvature** -- butterfly ``2*5Y - 3M - 10Y``. Positive changes mean
  the belly of the curve cheapens relative to the wings.

Factors are computed in percentage points and changes are reported in
basis points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTOR_NAMES = ["level", "slope", "curvature"]


def compute_factors(yields_pct: pd.DataFrame) -> pd.DataFrame:
    """Compute level/slope/curvature factors from a yield panel.

    ``yields_pct`` columns are tenors in years (0.25, 2, 5, 10, 30) and
    values are yields in percent. Returns factors in percentage points.
    """
    required = [0.25, 2.0, 5.0, 10.0, 30.0]
    missing = [t for t in required if t not in yields_pct.columns]
    if missing:
        raise ValueError(f"missing tenor columns: {missing}")
    factors = pd.DataFrame(index=yields_pct.index)
    factors["level"] = yields_pct[required].mean(axis=1)
    factors["slope"] = yields_pct[10.0] - yields_pct[0.25]
    factors["curvature"] = 2.0 * yields_pct[5.0] - yields_pct[0.25] - yields_pct[10.0]
    return factors


def changes_bp(frame: pd.DataFrame) -> pd.DataFrame:
    """First differences converted from percentage points to basis points."""
    return frame.diff().dropna(how="any") * 100.0


def factor_summary(factor_changes_bp: pd.DataFrame) -> dict:
    """Volatility and correlation summary of monthly factor changes."""
    return {
        "monthly_volatility_bp": factor_changes_bp.std(ddof=1).to_dict(),
        "correlation": factor_changes_bp.corr().round(4).to_dict(),
        "mean_change_bp": factor_changes_bp.mean().to_dict(),
        "observations": int(len(factor_changes_bp)),
    }
