"""Nelson-Siegel and Svensson yield-curve fitting.

The Nelson-Siegel (1987) curve writes the yield at maturity ``m`` as

    y(m) = b0 + b1 * L(m; tau) + b2 * C(m; tau)

with ``L(m; tau) = (1 - exp(-m/tau)) / (m/tau)`` (a decaying loading:
``b0 + b1`` is the instantaneous short rate, ``b0`` the long-run level)
and ``C(m; tau) = L(m; tau) - exp(-m/tau)`` (a hump peaking near
``m ~ 1.8 * tau``). Svensson (1994) adds a second hump term
``b3 * C(m; tau2)`` so the curve can bend twice -- relevant for
inverted-then-steep shapes such as 2022-2023.

Estimation
----------
For fixed decay parameters (``tau``, or ``tau1``/``tau2``) both models
are linear in the betas, so estimation uses variable projection:

1. a log-spaced grid search over the decay parameters with closed-form
   (least-squares) betas at each grid point -- this avoids the local
   minima that plague naive nonlinear fits of these models;
2. a bounded nonlinear least-squares refinement
   (:func:`scipy.optimize.least_squares`) over betas and log-decays,
   initialised at the grid optimum.

Bounds are deliberately wide but finite (betas within +/-12-15pp,
``tau`` in [0.1, 15] years for Nelson-Siegel; ``tau1`` in [0.1, 10],
``tau2`` in [0.3, 30] with ``tau2 >= 1.5 * tau1`` for Svensson). The
bounds matter: unbounded Svensson fits to 10 par yields occasionally
produce offsetting betas in the hundreds -- the second hump is only
weakly identified on some curve shapes, and the parameter summaries
report how often estimates sit at a bound rather than hiding that.

Caveat: FRED constant-maturity yields are *par* yields, while
Nelson-Siegel/Svensson are usually written for spot (zero-coupon)
yields. Fitting the functional form directly to the par curve is
standard descriptive practice (Diebold-Li style factor extraction) but
the fitted betas should not be read as arbitrage-free spot-curve
parameters, and the fit residuals partly reflect the par/spot wedge,
which is largest where the curve is steepest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Parameter bounds: (lower, upper) per beta, then per log-decay.
_NS_BETA_BOUNDS = [(-2.0, 12.0), (-12.0, 12.0), (-12.0, 12.0)]
_NS_TAU_BOUNDS = [(0.1, 15.0)]
_SV_BETA_BOUNDS = [(-2.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (-15.0, 15.0)]
_SV_TAU_BOUNDS = [(0.1, 10.0), (0.3, 30.0)]
_SV_MIN_TAU_RATIO = 1.5

PARAM_NAMES = {
    "nelson_siegel": ["beta0", "beta1", "beta2", "tau"],
    "svensson": ["beta0", "beta1", "beta2", "beta3", "tau1", "tau2"],
}


def _loadings(maturities: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Nelson-Siegel slope/curvature loadings at ``maturities``."""
    x = maturities / tau
    exp_neg = np.exp(-x)
    slope_loading = (1.0 - exp_neg) / x
    curvature_loading = slope_loading - exp_neg
    return slope_loading, curvature_loading


def nelson_siegel_design(maturities, tau: float) -> np.ndarray:
    """Design matrix (n_maturities x 3) for Nelson-Siegel at ``tau``."""
    maturities = np.asarray(maturities, dtype=float)
    slope_loading, curvature_loading = _loadings(maturities, tau)
    return np.column_stack(
        [np.ones_like(maturities), slope_loading, curvature_loading]
    )


def svensson_design(maturities, tau1: float, tau2: float) -> np.ndarray:
    """Design matrix (n_maturities x 4) for Svensson at ``tau1, tau2``."""
    maturities = np.asarray(maturities, dtype=float)
    slope_loading, curvature_loading = _loadings(maturities, tau1)
    _, curvature_loading2 = _loadings(maturities, tau2)
    return np.column_stack(
        [np.ones_like(maturities), slope_loading, curvature_loading,
         curvature_loading2]
    )


def nelson_siegel_yield(maturities, beta0, beta1, beta2, tau) -> np.ndarray:
    """Nelson-Siegel fitted yields (percent) at ``maturities`` (years)."""
    design = nelson_siegel_design(maturities, tau)
    return design @ np.array([beta0, beta1, beta2], dtype=float)


def svensson_yield(maturities, beta0, beta1, beta2, beta3, tau1, tau2) -> np.ndarray:
    """Svensson fitted yields (percent) at ``maturities`` (years)."""
    design = svensson_design(maturities, tau1, tau2)
    return design @ np.array([beta0, beta1, beta2, beta3], dtype=float)


def _design(model: str, maturities: np.ndarray, taus: np.ndarray) -> np.ndarray:
    if model == "nelson_siegel":
        return nelson_siegel_design(maturities, float(taus[0]))
    return svensson_design(maturities, float(taus[0]), float(taus[1]))


def _tau_grid(model: str) -> list[np.ndarray]:
    if model == "nelson_siegel":
        return [np.array([t]) for t in np.exp(np.linspace(np.log(0.1), np.log(15.0), 120))]
    grid1 = np.exp(np.linspace(np.log(0.1), np.log(8.0), 30))
    grid2 = np.exp(np.linspace(np.log(0.3), np.log(25.0), 30))
    return [
        np.array([t1, t2])
        for t1 in grid1
        for t2 in grid2
        if t2 > _SV_MIN_TAU_RATIO * t1
    ]


def _grid_search_taus(model: str, maturities: np.ndarray, yields: np.ndarray):
    """Best grid decay parameters for each curve in ``yields`` (n x m).

    Betas are solved in closed form for all curves at once via the
    pseudo-inverse of each candidate design matrix.
    """
    best_sse = np.full(len(yields), np.inf)
    best_taus: list[np.ndarray | None] = [None] * len(yields)
    for taus in _tau_grid(model):
        design = _design(model, maturities, taus)
        betas = np.linalg.pinv(design) @ yields.T
        sse = np.sum((yields.T - design @ betas) ** 2, axis=0)
        improved = sse < best_sse
        best_sse[improved] = sse[improved]
        for i in np.flatnonzero(improved):
            best_taus[i] = taus
    return best_taus


def _fit_one(model: str, maturities: np.ndarray, yields: np.ndarray,
             taus_init: np.ndarray) -> dict:
    beta_bounds = _NS_BETA_BOUNDS if model == "nelson_siegel" else _SV_BETA_BOUNDS
    tau_bounds = _NS_TAU_BOUNDS if model == "nelson_siegel" else _SV_TAU_BOUNDS
    n_betas = len(beta_bounds)
    design = _design(model, maturities, taus_init)
    betas_init = np.linalg.lstsq(design, yields, rcond=None)[0]
    lower = np.array([b[0] for b in beta_bounds] + [np.log(t[0]) for t in tau_bounds])
    upper = np.array([b[1] for b in beta_bounds] + [np.log(t[1]) for t in tau_bounds])
    x0 = np.clip(
        np.concatenate([betas_init, np.log(taus_init)]), lower + 1e-8, upper - 1e-8
    )

    def residuals(x: np.ndarray) -> np.ndarray:
        taus = np.exp(x[n_betas:])
        resid = yields - _design(model, maturities, taus) @ x[:n_betas]
        if model == "svensson":
            # Keep the two humps separated; a constant-length penalty
            # residual (zero when the constraint holds).
            penalty = 2.0 * max(0.0, _SV_MIN_TAU_RATIO * taus[0] - taus[1])
            resid = np.append(resid, penalty)
        return resid

    solution = least_squares(
        residuals, x0, bounds=(lower, upper), xtol=1e-12, ftol=1e-12
    )
    betas = solution.x[:n_betas]
    taus = np.exp(solution.x[n_betas:])
    fitted = _design(model, maturities, taus) @ betas
    resid_bp = (yields - fitted) * 100.0
    params = {
        name: float(value)
        for name, value in zip(PARAM_NAMES[model], np.concatenate([betas, taus]))
    }
    return {
        "model": model,
        "params": params,
        "fitted_pct": fitted,
        "residuals_bp": resid_bp,
        "rmse_bp": float(np.sqrt(np.mean(resid_bp**2))),
        "mae_bp": float(np.mean(np.abs(resid_bp))),
        "max_abs_residual_bp": float(np.max(np.abs(resid_bp))),
    }


def fit_curve(model: str, maturities, yields_pct) -> dict:
    """Fit one curve. ``model`` is ``"nelson_siegel"`` or ``"svensson"``."""
    if model not in PARAM_NAMES:
        raise ValueError(f"unknown model: {model}")
    maturities = np.asarray(maturities, dtype=float)
    yields_pct = np.asarray(yields_pct, dtype=float)
    if maturities.shape != yields_pct.shape:
        raise ValueError("maturities and yields must align")
    taus_init = _grid_search_taus(model, maturities, yields_pct[None, :])[0]
    return _fit_one(model, maturities, yields_pct, taus_init)


def fit_nelson_siegel(maturities, yields_pct) -> dict:
    return fit_curve("nelson_siegel", maturities, yields_pct)


def fit_svensson(maturities, yields_pct) -> dict:
    return fit_curve("svensson", maturities, yields_pct)


def fit_curve_history(model: str, monthly_yields: pd.DataFrame) -> dict:
    """Fit ``model`` to every curve in a month-end panel.

    Returns parameter and residual panels (indexed like the input),
    per-curve RMSE in bp, and a summary dict with fit quality by tenor
    and parameter distribution / stability diagnostics.
    """
    if model not in PARAM_NAMES:
        raise ValueError(f"unknown model: {model}")
    maturities = np.array([float(c) for c in monthly_yields.columns])
    yields = monthly_yields.to_numpy(dtype=float)
    taus_inits = _grid_search_taus(model, maturities, yields)
    param_rows, residual_rows, rmse = [], [], []
    for i in range(len(yields)):
        fit = _fit_one(model, maturities, yields[i], taus_inits[i])
        param_rows.append(fit["params"])
        residual_rows.append(fit["residuals_bp"])
        rmse.append(fit["rmse_bp"])
    params = pd.DataFrame(param_rows, index=monthly_yields.index)
    residuals = pd.DataFrame(
        residual_rows, index=monthly_yields.index, columns=monthly_yields.columns
    )
    rmse_series = pd.Series(rmse, index=monthly_yields.index, name="rmse_bp")
    return {
        "model": model,
        "params": params,
        "residuals_bp": residuals,
        "rmse_bp": rmse_series,
        "summary": summarise_fits(model, params, residuals, rmse_series),
    }


def summarise_fits(model: str, params: pd.DataFrame, residuals_bp: pd.DataFrame,
                   rmse_bp: pd.Series) -> dict:
    """Fit-quality and parameter-stability summary for a fitted history."""
    beta_bounds = _NS_BETA_BOUNDS if model == "nelson_siegel" else _SV_BETA_BOUNDS
    tau_bounds = _NS_TAU_BOUNDS if model == "nelson_siegel" else _SV_TAU_BOUNDS
    bounds = dict(zip(PARAM_NAMES[model], beta_bounds + tau_bounds))
    param_summary = {}
    for name in PARAM_NAMES[model]:
        series = params[name]
        lo, hi = bounds[name]
        param_summary[name] = {
            "median": float(series.median()),
            "q05": float(series.quantile(0.05)),
            "q95": float(series.quantile(0.95)),
            "min": float(series.min()),
            "max": float(series.max()),
            "median_abs_monthly_change": float(series.diff().abs().median()),
            "share_at_bound": float(
                np.mean((series <= lo + 1e-6) | (series >= hi - 1e-6))
            ),
        }
    return {
        "model": model,
        "curves_fitted": int(len(params)),
        "rmse_bp": {
            "mean": float(rmse_bp.mean()),
            "median": float(rmse_bp.median()),
            "p95": float(rmse_bp.quantile(0.95)),
            "max": float(rmse_bp.max()),
            "worst_curve": str(rmse_bp.idxmax().date()),
            "best_curve": str(rmse_bp.idxmin().date()),
            "min": float(rmse_bp.min()),
        },
        "rmse_by_tenor_bp": {
            str(float(t)): float(np.sqrt(np.mean(residuals_bp[t] ** 2)))
            for t in residuals_bp.columns
        },
        "mean_residual_by_tenor_bp": {
            str(float(t)): float(residuals_bp[t].mean())
            for t in residuals_bp.columns
        },
        "parameters": param_summary,
    }
