# Treasury Yield Curve and Interest Rate Risk

Interest rate risk analysis using public Treasury yield data: decomposing yield curve movements into level, slope and curvature factors and measuring portfolio sensitivity to each.

## Problem

A single duration number assumes parallel yield shifts. Real curve movements twist and bend, so factor-based sensitivity gives a more honest picture of interest rate risk — the Orange County portfolio losses are the classic case study.

## Data

Daily constant-maturity Treasury par yields from FRED (series DGS3MO, DGS2, DGS5, DGS10, DGS30), downloaded from the public `fredgraph.csv` endpoint and cached under `data/`; the analysis uses month-end curves from January 2010 to the latest available observation. If the download is unavailable, the pipeline falls back to a clearly labelled synthetic history and records that in the results summary — check `data_provenance` in `results/summary.json` before quoting any number. The results below use real FRED data.

## Implementation

A Python package (`src/yieldcurve/`) with:

- `data.py` — FRED acquisition (per-series download with retries, local cache), synthetic fallback, month-end resampling
- `factors.py` — level (mean yield), slope (10Y − 3M) and curvature (2·5Y − 3M − 10Y) construction
- `regression.py` — OLS of tenor yield changes on factor changes with inference, plus subsample-stability checks
- `portfolio.py` — zero-coupon portfolio factor durations (factor DV01s), shock scenarios with linear vs exact repricing, stylised leveraged-portfolio case
- `risk.py` — monthly historical-simulation and parametric VaR / Expected Shortfall

```bash
pip install -r requirements.txt
python scripts/run_analysis.py
python -m unittest discover -s tests -v
```

## Results

Month-end sample January 2010 – December 2026 (204 curves; latest curve 3M 4.37%, 2Y 4.74%, 5Y 4.73%, 10Y 4.88%, 30Y 5.26%). Full output in `results/summary.json`; figures in `results/`.

Monthly factor-change volatility: level 18.3bp, slope 24.8bp, curvature 27.0bp. Slope and curvature changes are strongly correlated (0.81), so the three factors are interpretable but not orthogonal — a caveat when attributing P&L across factors.

OLS loadings of monthly tenor yield changes on factor changes (bp of yield per 1bp factor move):

| Tenor | Level | Slope | Curvature | R² |
|---|---:|---:|---:|---:|
| 3M | +1.02 | −0.57 | −0.15 | 0.987 |
| 2Y | +1.02 | −0.47 | +0.44 | 0.930 |
| 5Y | +1.02 | −0.07 | +0.35 | 0.994 |
| 10Y | +1.02 | +0.43 | −0.15 | 0.994 |
| 30Y | +0.94 | +0.68 | −0.50 | 0.971 |

The loading pattern matches the economics: level shifts move the whole curve roughly one-for-one, slope steepening is a front-end rally plus long-end sell-off, and curvature loads positively on the belly. Fit is tight partly by construction (factors are linear combinations of yields), so the loadings pattern and its stability are the informative output. In subsamples, 10Y loadings are stable (level 0.98–1.06, slope 0.42–0.48, R² ≥ 0.993) while factor volatility roughly doubles in 2022–2023 (level 29.8bp vs 14.0bp in 2010–2019) — exposures are stable, risk is not.

Example zero-coupon portfolio (face 2M/3M/4M/4M/2M at 3M/2Y/5Y/10Y/30Y; value 10,801,614): factor DV01s are level 5,667, slope 1,476, curvature −203 per bp. Scenario P&L (linear factor-duration vs exact repricing):

| Scenario | Linear P&L | Exact P&L |
|---|---:|---:|
| Parallel +100bp | −566,749 | −534,882 |
| Parallel −100bp | +566,749 | +602,836 |
| Steepener (slope +100bp) | −147,554 | −137,303 |
| Flattener (slope −100bp) | +147,554 | +159,029 |
| Bear steepener (level +50, slope +50) | −357,152 | −338,962 |

Monthly VaR for this portfolio (historical simulation over 203 monthly factor moves): 95% VaR 220,090 (2.04% of value), 99% VaR 298,591 (2.76%), 99% Expected Shortfall 333,051; parametric Gaussian 99% VaR 290,394. The worst historical month is September 2022 (P&L −387,603), during the tightening sell-off.

The Orange County-style case is a **stylised illustration with assumed parameters** (3x leverage, asset modified duration 12), not a reconstruction of that portfolio: equity is wiped out by a parallel rise of about +278bp, before funding costs or forced selling — the mechanism, leverage times duration, is the point. All 12 unit tests pass.

## Status

Repository reconstruction in progress. The Python implementation above is a reconstructed implementation built from the documented methodology, run on public FRED data as described; original code and numerical results are still being recovered and will be verified before being presented as the original project's results.

## Methodology

- FRED data acquisition
- Level, slope and curvature factor construction
- OLS regression of yield changes on factors
- Factor durations and portfolio sensitivity
- Interest rate shock scenarios
- Orange County portfolio case study
- Monthly Value at Risk
- Robustness analysis

## Limitations

- Three factors summarize, but do not exhaust, curve dynamics.
- Historical factor volatility may understate stressed regimes.

## Future Improvements

- Principal component factors alongside level/slope/curvature
- Key-rate duration comparison
