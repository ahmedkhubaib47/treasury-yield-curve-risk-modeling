"""Rolling one-day VaR backtest on daily data.

The hypothetical portfolio is the repository's illustrative
zero-coupon book (faces 2M/3M/4M/4M/2M at 3M/2Y/5Y/10Y/30Y) held at
constant tenors: each day it is repriced exactly off that day's curve,
and daily P&L is the change in value. This is a *hypothetical* P&L
series in the regulatory-backtesting sense -- it contains no trading,
ageing, roll-down, funding or costs, only curve moves applied to fixed
exposures. That is the right input for testing whether a VaR model
captures curve-move risk, and the wrong input for claiming what a real
book would have earned.

Forecasts are strictly out of sample: the VaR for day ``t`` uses only
the trailing ``window`` daily P&Ls before ``t``.

* **Historical simulation** -- empirical quantile of trailing P&L.
* **Parametric Gaussian** -- trailing mean and standard deviation with
  a normal quantile (included to show what the normality assumption
  costs in the tail).

Exceedance = realised loss greater than forecast VaR. Coverage is
assessed with the Kupiec (1995) proportion-of-failures likelihood-ratio
test, and the most recent 250 forecasts at 99% are also mapped to the
Basel traffic-light zones (green 0-4 exceedances, yellow 5-9, red 10+),
which are calibrated for exactly that window/confidence pair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def daily_portfolio_pnl(daily_core: pd.DataFrame, face_by_tenor: dict) -> pd.Series:
    """Exact-repricing daily P&L of the constant-tenor portfolio."""
    tenors = np.array([float(t) for t in daily_core.columns])
    faces = np.array([face_by_tenor[t] for t in tenors], dtype=float)
    yields = daily_core.to_numpy(dtype=float)
    values = np.sum(faces * (1.0 + yields / 100.0) ** (-tenors), axis=1)
    pnl = pd.Series(values, index=daily_core.index, name="value").diff()
    pnl.name = "pnl"
    return pnl.dropna()


def kupiec_test(n_forecasts: int, n_exceedances: int, confidence: float) -> dict:
    """Kupiec proportion-of-failures LR test of unconditional coverage.

    Null: exceedances are Bernoulli with probability ``1 - confidence``.
    Returns the LR statistic, chi-square(1) p-value and expected count.
    """
    if n_forecasts <= 0 or not 0 <= n_exceedances <= n_forecasts:
        raise ValueError("invalid forecast/exceedance counts")
    p = 1.0 - confidence
    x, n = n_exceedances, n_forecasts

    def log_likelihood(prob: float) -> float:
        terms = 0.0
        if x > 0:
            terms += x * np.log(prob)
        if n - x > 0:
            terms += (n - x) * np.log(1.0 - prob)
        return terms

    if x == 0:
        lr = -2.0 * log_likelihood(p)  # MLE is p_hat = 0, log-lik 0
    elif x == n:
        lr = -2.0 * log_likelihood(p)
    else:
        lr = -2.0 * (log_likelihood(p) - log_likelihood(x / n))
    return {
        "forecasts": int(n),
        "exceedances": int(x),
        "exceedance_rate": float(x / n),
        "expected_exceedances": float(n * p),
        "kupiec_lr": float(lr),
        "kupiec_p_value": float(stats.chi2.sf(lr, df=1)),
    }


def traffic_light_zone(exceedances_in_250: int) -> str:
    """Basel traffic-light zone for 99% VaR over 250 trading days."""
    if exceedances_in_250 <= 4:
        return "green"
    if exceedances_in_250 <= 9:
        return "yellow"
    return "red"


def _max_consecutive(flags: np.ndarray) -> int:
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return int(longest)


def rolling_var_backtest(
    pnl: pd.Series,
    window: int = 250,
    confidences=(0.95, 0.99),
) -> dict:
    """Rolling historical-simulation and Gaussian VaR backtest.

    Returns a forecasts frame (realised P&L, VaR forecasts, exceedance
    flags) and a JSON-ready summary per method/confidence.
    """
    if len(pnl) <= window:
        raise ValueError("P&L series shorter than estimation window")
    forecasts = pd.DataFrame({"pnl": pnl})
    rolling = pnl.rolling(window)
    trailing_mean = rolling.mean().shift(1)
    trailing_std = rolling.std(ddof=1).shift(1)
    for confidence in confidences:
        tag = f"{int(round(confidence * 100))}"
        hs_var = -rolling.quantile(1.0 - confidence).shift(1)
        forecasts[f"var{tag}_historical"] = hs_var
        forecasts[f"var{tag}_gaussian"] = -(
            trailing_mean + trailing_std * stats.norm.ppf(1.0 - confidence)
        )
    forecasts = forecasts.dropna(how="any")

    summary = {
        "method": (
            f"One-day VaR forecast from trailing {window} daily "
            "hypothetical P&Ls (exact repricing, constant tenors); "
            "exceedance = realised loss above forecast VaR."
        ),
        "window_days": window,
        "forecast_start": str(forecasts.index.min().date()),
        "forecast_end": str(forecasts.index.max().date()),
        "results": {},
    }
    for confidence in confidences:
        tag = f"{int(round(confidence * 100))}"
        for method in ("historical", "gaussian"):
            column = f"var{tag}_{method}"
            exceedance = (-forecasts["pnl"]) > forecasts[column]
            forecasts[f"exceed_{tag}_{method}"] = exceedance
            entry = kupiec_test(
                len(forecasts), int(exceedance.sum()), confidence
            )
            entry["mean_forecast_var"] = float(forecasts[column].mean())
            entry["max_consecutive_exceedances"] = _max_consecutive(
                exceedance.to_numpy()
            )
            excess = (-forecasts.loc[exceedance, "pnl"]
                      - forecasts.loc[exceedance, column])
            entry["mean_excess_loss_beyond_var"] = (
                float(excess.mean()) if len(excess) else 0.0
            )
            entry["exceedances_by_year"] = {
                str(year): int(count)
                for year, count in exceedance.groupby(
                    exceedance.index.year
                ).sum().items()
                if count > 0
            }
            if confidence == 0.99 and len(forecasts) >= 250:
                recent = int(exceedance.iloc[-250:].sum())
                entry["exceedances_last_250_days"] = recent
                entry["traffic_light_last_250_days"] = traffic_light_zone(recent)
            summary["results"][f"{method}_{tag}pct"] = entry
    return {"forecasts": forecasts, "summary": summary}
