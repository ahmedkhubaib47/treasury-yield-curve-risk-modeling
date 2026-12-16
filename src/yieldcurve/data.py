"""Treasury yield data acquisition.

Primary source: FRED (Federal Reserve Economic Data), daily constant
maturity Treasury par yields, downloaded as CSV from the public
``fredgraph.csv`` endpoint (no API key required).

Two panels are used:

* **Core panel** (5 tenors) -- DGS3MO, DGS2, DGS5, DGS10, DGS30. This is
  the panel behind the level/slope/curvature factor definitions, the
  example portfolio and the original VaR analysis, so those definitions
  stay stable.
* **Extended panel** (10 tenors) -- adds DGS6MO, DGS1, DGS3, DGS7 and
  DGS20. Ten points per curve make Nelson-Siegel / Svensson fitting and
  PCA meaningfully identified (a 6-parameter Svensson fit to 5 points
  would interpolate rather than estimate).

If a download is unavailable (offline environment), a clearly labelled
synthetic yield history is generated instead so the pipeline still runs;
the provenance is recorded in the results summary either way and must be
checked before quoting any number. Downloaded panels are cached as CSV
under ``data/`` (git-ignored; delete the cache to force a refresh).
"""

from __future__ import annotations

import io
import os
from datetime import date

import numpy as np
import pandas as pd
import requests

FRED_SERIES = {
    "DGS3MO": 0.25,
    "DGS2": 2.0,
    "DGS5": 5.0,
    "DGS10": 10.0,
    "DGS30": 30.0,
}
EXTENDED_FRED_SERIES = {
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}
TENORS = np.array(sorted(FRED_SERIES.values()))
EXTENDED_TENORS = np.array(sorted(EXTENDED_FRED_SERIES.values()))


def _fred_url(series_map: dict) -> str:
    return (
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
        + ",".join(series_map)
        + "&cosd=2010-01-01"
    )


FRED_URL = _fred_url(FRED_SERIES)


def download_fred(series_map: dict | None = None, timeout: int = 60) -> pd.DataFrame:
    """Download daily Treasury yields from FRED.

    Series are fetched one at a time and merged on date; this is more
    robust than a single multi-series request, which FRED serves slowly.
    Returns a DataFrame indexed by date with one column per tenor
    (column labels are tenors in years), yields in percent. Rows where
    every series is missing (US holidays) are dropped.
    """
    series_map = FRED_SERIES if series_map is None else series_map
    frames = []
    for series_id, tenor in series_map.items():
        url = (
            "https://fred.stlouisfed.org/graph/fredgraph.csv"
            f"?id={series_id}&cosd=2010-01-01"
        )
        for attempt in range(3):
            try:
                response = requests.get(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (research script)"},
                    timeout=timeout,
                )
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
        frame = pd.read_csv(
            io.StringIO(response.text), parse_dates=["observation_date"]
        )
        frame = frame.rename(
            columns={"observation_date": "date", series_id: tenor}
        ).set_index("date")
        frames.append(frame)
    merged = pd.concat(frames, axis=1).sort_index()
    merged = merged.apply(pd.to_numeric, errors="coerce")
    merged = merged.dropna(how="all")
    if merged.empty or merged.shape[1] != len(series_map):
        raise ValueError("unexpected FRED response shape")
    return merged


def synthetic_yields(
    start: str = "2010-01-01",
    end: str = "2025-12-31",
    seed: int = 42,
    tenors=None,
) -> pd.DataFrame:
    """Generate a synthetic daily yield history (fallback only).

    A three-factor (level/slope/curvature) Gaussian process with
    mean reversion, calibrated loosely to post-2010 Treasury behaviour.
    Factor loadings are defined at the core tenors and interpolated for
    any other tenor, so the core-tenor output is unchanged. This is
    simulated data for pipeline testing, not market data.
    """
    tenors = TENORS if tenors is None else np.asarray(tenors, dtype=float)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # Factor states: level (%), slope (pp), curvature (pp).
    level = np.empty(n)
    slope = np.empty(n)
    curvature = np.empty(n)
    level[0], slope[0], curvature[0] = 2.5, 1.5, -0.5
    for t in range(1, n):
        level[t] = level[t - 1] + 0.002 * (2.8 - level[t - 1]) + rng.normal(0, 0.035)
        slope[t] = slope[t - 1] + 0.004 * (1.0 - slope[t - 1]) + rng.normal(0, 0.030)
        curvature[t] = (
            curvature[t - 1] + 0.01 * (-0.4 - curvature[t - 1]) + rng.normal(0, 0.020)
        )
    # Loadings: slope loading rises with tenor, curvature peaks mid-curve.
    anchor_tenors = np.array([0.25, 2.0, 5.0, 10.0, 30.0])
    slope_loading = np.interp(tenors, anchor_tenors, [-0.5, -0.25, 0.0, 0.35, 0.5])
    curvature_loading = np.interp(
        tenors, anchor_tenors, [-0.5, 0.1, 0.5, 0.1, -0.5]
    )
    yields = (
        level[:, None]
        + np.outer(slope, slope_loading)
        + np.outer(curvature, curvature_loading)
        + rng.normal(0, 0.01, size=(n, len(tenors)))
    )
    yields = np.clip(yields, 0.01, None)
    return pd.DataFrame(yields, index=dates, columns=tenors)


def load_yields(
    cache_path: str | None = None, series_map: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """Load daily yields, preferring FRED and falling back to synthetic.

    Returns ``(frame, provenance)`` where provenance records the source so
    downstream results can state exactly what data produced them.
    """
    series_map = FRED_SERIES if series_map is None else series_map
    tenors = np.array(sorted(series_map.values()))
    if cache_path and os.path.exists(cache_path):
        frame = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        frame.columns = [float(c) for c in frame.columns]
        return frame, {
            "source": "FRED (cached download)",
            "series": list(series_map),
            "tenors_years": [float(t) for t in tenors],
            "cache_file": os.path.basename(cache_path),
            "daily_observations": int(len(frame.dropna(how="any"))),
            "first_observation": str(frame.index.min().date()),
            "last_observation": str(frame.index.max().date()),
        }
    try:
        frame = download_fred(series_map)
        provenance = {
            "source": "FRED daily constant maturity Treasury yields",
            "series": list(series_map),
            "tenors_years": [float(t) for t in tenors],
            "downloaded": date.today().isoformat(),
            "url": _fred_url(series_map),
            "daily_observations": int(len(frame.dropna(how="any"))),
            "first_observation": str(frame.index.min().date()),
            "last_observation": str(frame.index.max().date()),
        }
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            frame.to_csv(cache_path, index_label="date")
        return frame, provenance
    except Exception as exc:  # offline or FRED unavailable
        frame = synthetic_yields(tenors=tenors)
        return frame, {
            "source": "SYNTHETIC fallback (FRED download failed)",
            "error": str(exc),
            "seed": 42,
            "tenors_years": [float(t) for t in tenors],
        }


def load_extended_yields(
    cache_path: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load the 10-tenor extended panel (see module docstring)."""
    return load_yields(cache_path=cache_path, series_map=EXTENDED_FRED_SERIES)


def month_end(frame: pd.DataFrame) -> pd.DataFrame:
    """Resample daily yields to month-end observations.

    The index is labelled with the calendar month-end; the value is the
    last available observation within that month (so the final, partial
    month is labelled with its month-end date). Rows with any missing
    tenor are dropped so factor construction always uses a complete
    curve.
    """
    monthly = frame.resample("ME").last()
    return monthly.dropna(how="any")
