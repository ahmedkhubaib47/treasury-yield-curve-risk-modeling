"""Treasury yield data acquisition.

Primary source: FRED (Federal Reserve Economic Data), daily constant
maturity Treasury par yields, downloaded as CSV from the public
``fredgraph.csv`` endpoint (no API key required):

    DGS3MO  3-month      DGS2    2-year       DGS5    5-year
    DGS10   10-year      DGS30   30-year

If the download is unavailable (offline environment), a clearly labelled
synthetic yield history is generated instead so the pipeline still runs;
the provenance is recorded in the results summary either way and must be
checked before quoting any number.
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
TENORS = np.array(sorted(FRED_SERIES.values()))
FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
    + ",".join(FRED_SERIES)
    + "&cosd=2010-01-01"
)


def download_fred(timeout: int = 60) -> pd.DataFrame:
    """Download daily Treasury yields from FRED.

    Series are fetched one at a time and merged on date; this is more
    robust than a single multi-series request, which FRED serves slowly.
    Returns a DataFrame indexed by date with one column per tenor
    (column labels are tenors in years), yields in percent.
    """
    frames = []
    for series_id, tenor in FRED_SERIES.items():
        url = (
            "https://fred.stlouisfed.org/graph/fredgraph.csv"
            f"?id={series_id}&cosd=2010-01-01"
        )
        last_error = None
        for attempt in range(3):
            try:
                response = requests.get(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (research script)"},
                    timeout=timeout,
                )
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                last_error = exc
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
    if merged.empty or merged.shape[1] != len(FRED_SERIES):
        raise ValueError("unexpected FRED response shape")
    return merged


def synthetic_yields(
    start: str = "2010-01-01", end: str = "2025-12-31", seed: int = 42
) -> pd.DataFrame:
    """Generate a synthetic daily yield history (fallback only).

    A three-factor (level/slope/curvature) Gaussian process with
    mean reversion, calibrated loosely to post-2010 Treasury behaviour.
    This is simulated data for pipeline testing, not market data.
    """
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
    slope_loading = np.array([-0.5, -0.25, 0.0, 0.35, 0.5])
    curvature_loading = np.array([-0.5, 0.1, 0.5, 0.1, -0.5])
    yields = (
        level[:, None]
        + np.outer(slope, slope_loading)
        + np.outer(curvature, curvature_loading)
        + rng.normal(0, 0.01, size=(n, len(TENORS)))
    )
    yields = np.clip(yields, 0.01, None)
    return pd.DataFrame(yields, index=dates, columns=TENORS)


def load_yields(cache_path: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load daily yields, preferring FRED and falling back to synthetic.

    Returns ``(frame, provenance)`` where provenance records the source so
    downstream results can state exactly what data produced them.
    """
    if cache_path and os.path.exists(cache_path):
        frame = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        frame.columns = [float(c) for c in frame.columns]
        return frame, {"source": "FRED (cached download)", "cache_path": cache_path}
    try:
        frame = download_fred()
        provenance = {
            "source": "FRED daily constant maturity Treasury yields",
            "series": list(FRED_SERIES),
            "downloaded": date.today().isoformat(),
            "url": FRED_URL,
        }
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            frame.to_csv(cache_path, index_label="date")
        return frame, provenance
    except Exception as exc:  # offline or FRED unavailable
        frame = synthetic_yields()
        return frame, {
            "source": "SYNTHETIC fallback (FRED download failed)",
            "error": str(exc),
            "seed": 42,
        }


def month_end(frame: pd.DataFrame) -> pd.DataFrame:
    """Resample daily yields to month-end observations.

    Rows with any missing tenor are dropped so factor construction always
    uses a complete curve.
    """
    monthly = frame.resample("ME").last()
    return monthly.dropna(how="any")
