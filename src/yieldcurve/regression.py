"""OLS regression of tenor yield changes on factor changes.

For each tenor ``i`` the model is

    dY_i = a_i + b_iL dLevel + b_iS dSlope + b_iC dCurvature + e_i

estimated on monthly changes in basis points. The loadings ``b`` describe
how each point on the curve responds to factor moves and are the bridge
between factor shocks and portfolio P&L (see ``portfolio.py``). Because
the factors are linear combinations of the yields themselves, fit is
expected to be tight; the economically interesting output is the pattern
of loadings across tenors and its stability across subsamples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .factors import FACTOR_NAMES


def ols(y: np.ndarray, x: np.ndarray) -> dict:
    """Ordinary least squares with classical standard errors.

    ``x`` should already include an intercept column if one is wanted.
    Returns coefficients, standard errors, t-statistics, p-values, R^2
    and residual standard deviation.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    if n <= k:
        raise ValueError("not enough observations for OLS")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    residuals = y - x @ beta
    dof = n - k
    sigma2 = float(residuals @ residuals / dof)
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    t_stats = beta / se
    p_values = 2.0 * stats.t.sf(np.abs(t_stats), dof)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(residuals @ residuals) / ss_tot if ss_tot > 0 else np.nan
    return {
        "beta": beta,
        "se": se,
        "t_stats": t_stats,
        "p_values": p_values,
        "r_squared": r_squared,
        "residual_std": float(np.sqrt(sigma2)),
        "n_obs": n,
    }


def regress_yields_on_factors(
    yield_changes_bp: pd.DataFrame, factor_changes_bp: pd.DataFrame
) -> dict:
    """Regress each tenor's yield change on the three factor changes.

    Returns a dict keyed by tenor with loadings, inference and fit, plus a
    loadings matrix (tenors x factors) for portfolio calculations.
    """
    aligned = yield_changes_bp.join(factor_changes_bp, how="inner").dropna()
    x = np.column_stack(
        [np.ones(len(aligned)), aligned[FACTOR_NAMES].to_numpy()]
    )
    tenors = [c for c in yield_changes_bp.columns]
    results: dict = {"by_tenor": {}, "observations": int(len(aligned))}
    loadings = np.empty((len(tenors), len(FACTOR_NAMES)))
    for i, tenor in enumerate(tenors):
        fit = ols(aligned[tenor].to_numpy(), x)
        loadings[i] = fit["beta"][1:]
        results["by_tenor"][str(tenor)] = {
            "intercept_bp": float(fit["beta"][0]),
            "loadings": {
                name: float(fit["beta"][j + 1])
                for j, name in enumerate(FACTOR_NAMES)
            },
            "loading_t_stats": {
                name: float(fit["t_stats"][j + 1])
                for j, name in enumerate(FACTOR_NAMES)
            },
            "r_squared": float(fit["r_squared"]),
            "residual_std_bp": float(fit["residual_std"]),
        }
    results["tenors"] = [float(t) for t in tenors]
    results["loadings_matrix"] = loadings
    return results


def subsample_stability(
    yield_changes_bp: pd.DataFrame,
    factor_changes_bp: pd.DataFrame,
    windows: dict[str, tuple[str, str]],
    focus_tenor: float = 10.0,
) -> dict:
    """Re-estimate the focus-tenor regression over subsample windows.

    Used as a robustness check: if loadings or fit collapse in particular
    regimes (e.g. the zero-lower-bound period or the 2022 tightening),
    full-sample factor durations should be applied with caution.
    """
    out = {}
    for label, (start, end) in windows.items():
        y = yield_changes_bp.loc[start:end]
        f = factor_changes_bp.loc[start:end]
        if len(y) < 24:
            out[label] = {"observations": int(len(y)), "note": "too few observations"}
            continue
        fit = regress_yields_on_factors(y, f)
        entry = fit["by_tenor"][str(focus_tenor)]
        entry = dict(entry)
        entry["observations"] = fit["observations"]
        entry["factor_volatility_bp"] = f.std(ddof=1).to_dict()
        out[label] = entry
    return out
