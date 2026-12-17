# Treasury Yield Curve and Interest Rate Risk

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

Interest rate risk analysis using public Treasury yield data: fitting
Nelson–Siegel and Svensson curves, decomposing curve movements into
level/slope/curvature and principal-component factors, replaying
historical stress episodes on an illustrative portfolio, testing
factor hedges out of sample, and backtesting Value at Risk.

## Research question and contribution

How much interest rate risk does a duration-only view miss when the
Treasury curve twists and bends, and how well do interpretable
level/slope/curvature factors, Nelson–Siegel/Svensson curve fits, and
principal components capture that risk out of sample? The contribution
is a single reproducible pipeline that answers the question on the same
public data from four angles — factor loadings and their stability,
curve-fit accuracy versus parameter identifiability, historical
scenario replays with P&L decomposition, and strictly out-of-sample
factor hedging and rolling VaR backtests — so the methods can be
compared on identical inputs rather than in isolation.

## Problem

A single duration number assumes parallel yield shifts. Real curve
movements twist and bend — the 2022 sell-off was front-end led, March
2020 contained a rally and a liquidity sell-off in the same month, and
the 2013 taper tantrum steepened the curve — so factor-based
sensitivity gives a more complete picture of interest rate risk. The
Orange County portfolio losses are the classic case study of leverage
meeting duration.

## Data

Daily constant-maturity Treasury **par** yields from FRED (Federal
Reserve Economic Data), downloaded from the public `fredgraph.csv`
endpoint (no API key required), accessed 2026-12-15. Two panels:

- **Core panel** (5 tenors): DGS3MO, DGS2, DGS5, DGS10, DGS30 — behind
  the level/slope/curvature definitions, the example portfolio and the
  monthly VaR analysis.
- **Extended panel** (10 tenors): adds DGS6MO, DGS1, DGS3, DGS7, DGS20
  — used for Nelson–Siegel/Svensson fitting and PCA, where five points
  would leave a six-parameter Svensson curve under-identified.

Sample: 4,239 daily observations, 2010-01-04 to 2026-12-14 (latest
available at access), giving 204 month-end curves (January 2010 –
December 2026; month-end rows are labeled with the calendar
month-end and the final partial month uses the 2026-12-14 observation).
Downloads are cached as CSV under `data/` (git-ignored). If the
download is unavailable, the pipeline falls back to a clearly labeled
synthetic history and records that in the results summaries — check
`data_provenance` in `results/summary.json` and
`results/extended_summary.json` before quoting any number. **All
results below use real FRED data.**

**Access and reuse.** The series are Board of Governors H.15
constant-maturity yields retrieved through FRED; no account or API key
is needed for the `fredgraph.csv` endpoint used here. Cite the Board
of Governors as the source and FRED (Federal Reserve Bank of St.
Louis) as the access route, and check the FRED terms of use before
redistributing downloaded data. Raw downloads are not committed to
this repository (git-ignored cache); the committed results files
record the series, sample, and provenance needed to re-download the
same panel.

## Methods

Curve models are fitted by variable projection (grid search over decay
parameters with closed-form betas, then bounded nonlinear refinement);
factor exposures come from OLS of tenor yield changes on
level/slope/curvature changes; principal components are taken from the
covariance matrix of monthly yield changes; scenario and hedge P&Ls
use exact repricing of a stated illustrative portfolio; and VaR is
computed by historical simulation and a Gaussian parametric model,
backtested with Kupiec coverage tests. Full detail is under
Methodology notes below.

## Implementation

A Python package (`src/yieldcurve/`) with:

- `data.py` — FRED acquisition (per-series download with retries, local
  cache) for both panels, synthetic fallback, month-end resampling
- `factors.py` — level (mean yield), slope (10Y − 3M) and curvature
  (2·5Y − 3M − 10Y) construction
- `regression.py` — OLS of tenor yield changes on factor changes with
  inference, plus subsample-stability checks
- `curvefit.py` — Nelson–Siegel and Svensson fitting by tau grid
  search (closed-form betas) plus bounded nonlinear refinement
- `pca.py` — covariance PCA of monthly yield changes, sign conventions,
  comparison with level/slope/curvature
- `portfolio.py` — zero-coupon portfolio factor durations (factor
  DV01s), shock scenarios with linear vs exact repricing, stylized
  leveraged-portfolio case
- `scenarios.py` — historical scenario replays with P&L decomposition
  by maturity bucket and by factor
- `hedging.py` — rolling out-of-sample factor-hedge backtest
- `risk.py` — monthly historical-simulation and parametric VaR /
  Expected Shortfall
- `backtest.py` — rolling one-day VaR backtest on daily hypothetical
  P&L, Kupiec coverage tests, Basel traffic-light zones

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_analysis.py            # factors, OLS, scenarios, monthly VaR
python scripts/run_extended_analysis.py   # curve fitting, PCA, replays, hedging, VaR backtest
python -m unittest discover -s tests -v   # 35 tests
```

Environment: Python 3.10 or later with the pinned-minimum versions in
`requirements.txt` (NumPy, pandas, SciPy, Matplotlib, Requests). The
headline analysis is deterministic given the downloaded FRED panel —
no random seed affects the reported results; the only seeded random
draws are in the clearly labeled synthetic fallback (seed 42), which
is not used for any number reported here. Because FRED revises and
extends the series, a later re-download can shift the latest curve and
the final partial month; the committed `results/summary.json` and
`results/extended_summary.json` record the sample actually used
(2010-01-04 to 2026-12-14, accessed 2026-12-15), and
`data_provenance` in each file states whether real or synthetic data
produced it. Test counts and commands are as shown above.

Outputs: `results/summary.json` and `results/extended_summary.json`
(full numerical detail), `results/extended_results.md` (tables), PNG
figures from the first script and SVG figures from the second.

## Repository structure

```
src/yieldcurve/   data, factors, regression, curve fitting, PCA,
                  portfolio, scenarios, hedging, risk, backtesting
scripts/          run_analysis.py, run_extended_analysis.py
data/             cached FRED downloads (git-ignored; see Data above)
results/          summary JSON files, extended_results.md, figures
tests/            35 unit tests
```

## Methodology notes

- **Curve fitting.** For fixed decay parameters both Nelson–Siegel and
  Svensson are linear in the betas, so estimation is variable
  projection: a log-spaced grid search over `tau` (or `tau1, tau2`,
  with `tau2 ≥ 1.5·tau1`) with closed-form betas, then bounded
  `scipy.optimize.least_squares` refinement over betas and log-decays.
  Bounds are wide but finite (betas within ±12–15pp, `tau` in
  [0.1, 15] years; Svensson `tau1` in [0.1, 10], `tau2` in [0.3, 30]).
  FRED yields are par yields while these models are usually written
  for spot yields; fitting the functional form to the par curve is
  standard descriptive practice, but betas are not arbitrage-free
  spot-curve parameters and residuals partly reflect the par/spot
  wedge.
- **PCA** is on the covariance matrix of *monthly yield changes* (bp),
  extended panel — changes, not near-unit-root levels, are what a risk
  model must explain; covariance rather than correlation so volatile
  tenors carry weight.
- **Illustrative portfolio.** Zero-coupon faces 2M/3M/4M/4M/2M at
  3M/2Y/5Y/10Y/30Y, constant tenors, exact repricing, no aging,
  roll-down, funding or transaction costs. It is a stylized measuring
  instrument for curve moves, not a real book.
- **Hedging backtest** is strictly out of sample: loadings estimated
  on trailing 60 months, hedge set at month-end, held one month,
  repriced exactly. Hedge instruments are zero-coupon 2Y/10Y/30Y (10Y
  only for single-factor hedges).
- **VaR backtest** uses daily hypothetical P&L (exact repricing of the
  fixed portfolio) with one-day VaR forecast from the trailing 250
  days; exceedance = realized loss above forecast VaR.

## Results

### Level, slope, curvature factors

Latest curve (2026-12-14): 3M 4.39%, 2Y 4.72%, 5Y 4.70%, 10Y 4.86%,
30Y 5.24%. Monthly factor-change volatility: level 18.3bp, slope
24.8bp, curvature 27.0bp. Slope and curvature changes are strongly
correlated (0.81), so the three factors are interpretable but not
orthogonal — a caveat when attributing P&L across factors.

OLS loadings of monthly tenor yield changes on factor changes (bp of
yield per 1bp factor move):

| Tenor | Level | Slope | Curvature | R² |
|---|---:|---:|---:|---:|
| 3M | +1.02 | −0.57 | −0.15 | 0.987 |
| 2Y | +1.02 | −0.47 | +0.44 | 0.930 |
| 5Y | +1.02 | −0.07 | +0.35 | 0.994 |
| 10Y | +1.02 | +0.43 | −0.15 | 0.994 |
| 30Y | +0.94 | +0.68 | −0.50 | 0.971 |

The loading pattern matches the economics: level shifts move the whole
curve roughly one-for-one, slope steepening is a front-end rally plus
long-end sell-off, and curvature loads positively on the belly. Fit is
tight **partly by construction** (factors are linear combinations of
yields), so the loadings pattern and its stability are the informative
output. In subsamples, 10Y loadings are stable (level 0.98–1.06,
slope 0.42–0.48, R² ≥ 0.993) while factor volatility roughly doubles
in 2022–2023 (level 29.8bp vs 14.0bp in 2010–2019) — exposures are
stable, risk is not.

Example portfolio value at the latest curve: 10,814,313; factor DV01s
are level 5,682, slope 1,482, curvature −206 per bp. Shock scenarios
(linear factor-duration vs exact repricing):

| Scenario | Linear P&L | Exact P&L |
|---|---:|---:|
| Parallel +100bp | −568,225 | −536,233 |
| Parallel −100bp | +568,225 | +604,459 |
| Steepener (slope +100bp) | −148,230 | −137,924 |
| Flattener (slope −100bp) | +148,230 | +159,767 |
| Bear steepener (level +50, slope +50) | −358,228 | −339,954 |

Monthly VaR for this portfolio (historical simulation over 203 monthly
factor moves): 95% VaR 220,651 (2.04% of value), 99% VaR 299,409
(2.77%), 99% Expected Shortfall 333,880; parametric Gaussian 99% VaR
291,199. The worst historical month is September 2022
(P&L −388,573), during the tightening sell-off.

The Orange County-style case is a **stylized illustration with assumed
parameters** (3x leverage, asset modified duration 12), not a
reconstruction of that portfolio: equity is wiped out by a parallel
rise of about +278bp, before funding costs or forced selling — the
mechanism, leverage times duration, is the point.

### Nelson–Siegel vs Svensson curve fitting

Fitted to all 204 month-end curves on the extended panel:

| Model | Mean RMSE | Median | p95 | Max | Worst curve |
|---|---:|---:|---:|---:|---|
| Nelson–Siegel | 4.45bp | 4.00bp | 9.19bp | 15.33bp | Jul 2022 |
| Svensson | 2.29bp | 1.96bp | 4.98bp | 8.46bp | Sep 2022 |

RMSE by tenor is worst at 20Y for Nelson–Siegel (8.54bp; the 20Y point
sits persistently cheap to a smooth curve) and at 10Y/20Y for Svensson
(3.94bp / 3.84bp). On the latest curve, Nelson–Siegel RMSE is 8.66bp
(it cannot reproduce the dip at 3M–2Y plus the 20Y hump; residual at
3M is −16.1bp) against Svensson's 2.35bp.

![Latest curve fit](results/curve_fit_latest.svg)
![Curve fit history](results/curve_fit_history.svg)

Parameter stability is where the two models differ honestly.
Nelson–Siegel parameters are comparatively well behaved (median
beta0 3.46, beta1 −2.15, beta2 −2.41, tau 2.23 years; tau sits at a
bound in 2% of months). Svensson fits better but its second hump is
weakly identified on many curve shapes: beta3 has median −1.84 with a
5–95% range of −15.0 to +13.1 and sits at its ±15 bound in 11.8% of
months, beta2's median is 0.0 (the second hump absorbs the first),
tau2's median is 13.7 years with a 5–95% range of 1.2–24.3, and the
median absolute monthly change in beta3 is 1.21pp against 0.31pp for
Nelson–Siegel beta2. Unbounded Svensson fits occasionally produce
offsetting betas in the hundreds; the bounds contain that, but the
message stands: use Svensson for fit/interpolation, Nelson–Siegel (or
the PCA factors) for interpretable parameter time series.

### PCA of yield changes

Monthly changes, extended panel (203 observations):

| Component | Variance explained | Cumulative | Score vol |
|---|---:|---:|---:|
| PC1 | 79.3% | 79.3% | 59.5bp |
| PC2 | 13.5% | 92.8% | 24.5bp |
| PC3 | 5.5% | 98.3% | 15.7bp |
| PC4 | 1.0% | 99.3% | 6.7bp |

PC1 loadings rise from 0.12 at 3M to ~0.40 at 5–7Y and fall back to
0.32 at 30Y — a level factor, but one that barely moves the front end,
reflecting how anchored bill yields were for much of the sample. PC2
is a slope factor (−0.50 at 3M to +0.29 at 30Y) and PC3 a curvature
factor (−0.46 at 3M, +0.41 at 3Y, −0.45 at 30Y). Score correlations
with the interpretable factors: PC1 vs level 0.996, PC2 vs slope
0.72, PC3 vs curvature 0.67 — the PCA and level/slope/curvature bases
span nearly the same space, with PCA orthogonal by construction.
Reconstruction RMSE of monthly changes: 9.60bp (1 PC), 5.67bp (2 PCs),
2.78bp (3 PCs) on the extended panel; on core tenors, 3 PCs give
2.96bp vs 3.29bp for OLS level/slope/curvature (in-sample, descriptive
only).

![PCA](results/pca.svg)

### Historical scenario replays

Actual curve moves applied to the illustrative portfolio, valued at
the scenario-start curve (modified duration 6.4–7.6 depending on the
start curve). Windows are defined from observable turning points in
the data (see `scenarios.py` for the rationale of each endpoint).

| Scenario | Window | Total P&L | % of start value | Linear factor P&L | Residual |
|---|---|---:|---:|---:|---:|
| 2013 taper tantrum | 2013-05-01 → 2013-09-05 | −879,721 | −6.71% | −921,369 | +41,648 |
| Mar 2020 COVID rally | 2020-02-28 → 2020-03-31 | +412,213 | +3.04% | +398,091 | +14,121 |
| Mar 2020 dash-for-cash | 2020-03-09 → 2020-03-18 | −611,292 | −4.32% | −676,875 | +65,583 |
| 2022 tightening | 2021-12-31 → 2022-10-24 | −2,144,612 | −16.14% | −2,576,045 | +431,432 |

The residual (exact minus linear factor attribution) is convexity plus
unspanned curve shape; it is large and positive in 2022 because a
324bp level move is far outside the linear approximation's comfort
zone. Bucket decomposition shows where losses concentrate: in 2022,
10Y −801,736, 30Y −587,555, 5Y −525,860, 2Y −209,485, 3M −19,976 —
even though front-end yields rose most (+410bp at 3M vs +250bp at
30Y), DV01 concentration at 5–30Y dominates. The dash-for-cash leg is
the twist case: bills rallied (−31bp at 3M) while 30Y rose 78bp, so a
duration-only view of "yields up 32bp on average" understates the
loss; factor attribution assigns −397,821 to slope alone. Full
bucket/factor detail per scenario is in
`results/extended_summary.json`.

![Historical scenarios](results/historical_scenarios.svg)

### Factor-hedging effectiveness (out of sample)

143 evaluation months (Feb 2015 – Dec 2026 labels), 60-month trailing
estimation, one-month holding, exact repricing:

| Strategy | Monthly P&L std | Mean \|P&L\| | Worst month | Variance reduction |
|---|---:|---:|---:|---:|
| Unhedged | 167,688 | 128,891 | −458,528 (Sep 2022) | — |
| Level only (10Y hedge) | 20,049 | 14,125 | −56,002 | 98.57% |
| Level+slope+curvature | 7,238 | 5,592 | −16,574 | 99.81% |
| PC1 only (10Y hedge) | 15,356 | 11,795 | −52,019 | 99.16% |
| PC1+PC2+PC3 | 5,883 | 4,396 | −19,184 | 99.88% |

A duration hedge removes most variance but leaves twist risk: residual
volatility falls by roughly two-thirds again when slope and curvature
are hedged too, and the PCA basis does slightly better than
level/slope/curvature at both one and three factors (its PC1 already
knows the front end moves less). Three-factor hedges use mean absolute
faces of about 6.1–6.7M at 2Y, 7.2–7.4M at 10Y and 0.8–1.0M at 30Y,
with mean absolute monthly turnover of 271–339k face — before
transaction costs, which would narrow (not erase) the three-factor
advantage. Hedge error is not zero even with three factors:
estimation error, convexity and the 1.7% of variance outside PC1–PC3
remain.

![Hedge effectiveness](results/hedge_effectiveness.svg)

### Rolling VaR backtest (daily)

3,988 one-day forecasts (2011-01-03 – 2026-12-14), 250-day trailing
window, hypothetical P&L of the fixed portfolio:

| Method | Exceedances | Expected | Rate | Kupiec p-value |
|---|---:|---:|---:|---:|
| Historical simulation 95% | 219 | 199.4 | 5.49% | 0.161 |
| Gaussian 95% | 188 | 199.4 | 4.71% | 0.403 |
| Historical simulation 99% | 48 | 39.9 | 1.20% | 0.210 |
| Gaussian 99% | 57 | 39.9 | 1.43% | 0.010 |

Historical simulation is not rejected at either confidence level;
Gaussian VaR is rejected at 99% (p = 0.010) — the normal tail is too
thin for daily curve moves, exactly where it matters. In the most
recent 250 days at 99%, historical simulation has 4 exceedances
(Basel **green** zone) against the Gaussian model's 7 (**yellow**).
Exceedances cluster in stress years (historical 99%: 9 in 2019, 7 in
2022, 6 in 2015; none in 2017, 2023 or 2025), and mean loss beyond
99% historical VaR on exceedance days is 24,414 — coverage on average
is not the same as coverage in a regime change, which is the standard
weakness of a 250-day equally weighted window.

![VaR backtest](results/var_backtest.svg)

## Status

Repository reconstruction in progress. The Python implementation above
is a reconstructed implementation built from the documented
methodology, run on public FRED data as described; original code and
numerical results are still being recovered and will be verified
before being presented as the original project's results.

## Limitations

- Par yields, not spot yields: curve-fit betas are descriptive, and
  zero-coupon positions are valued off par yields as an approximation.
- Three factors summarize, but do not exhaust, curve dynamics (PC4+
  still carries 1.7% of monthly-change variance, and it is where
  kink/liquidity moves like the 20Y point live).
- The illustrative portfolio is stylized: constant tenors, no coupons,
  aging, roll-down, funding, liquidity or transaction costs. Hedge
  and scenario P&Ls isolate curve moves only.
- Historical factor volatility and the 250-day VaR window may
  understate stressed regimes; exceedances cluster (see above).
- Svensson parameters are weakly identified on some curve shapes and
  should not be interpreted structurally month to month.
- Factor attribution in scenario replays uses full-sample loadings
  (ex-post decomposition, not a forecast).
- Sample starts in 2010: it contains the zero-lower-bound era and one
  major tightening cycle, but not 1994 or 2007–2009. PCA loadings —
  especially PC1's small front-end weight — are sample-dependent.

## Future improvements

- Key-rate duration comparison alongside factor DV01s
- Spot-curve bootstrapping before Nelson–Siegel/Svensson fitting
- Volatility-weighted (e.g. EWMA) VaR window and Christoffersen
  independence test alongside Kupiec
- Hedge backtest with transaction costs and aging positions

## References

- Nelson, C. R. and Siegel, A. F. (1987). Parsimonious modeling of
  yield curves. *Journal of Business* 60(4).
- Svensson, L. E. O. (1994). Estimating and interpreting forward
  interest rates: Sweden 1992–1994. IMF Working Paper 94/114.
- Litterman, R. and Scheinkman, J. (1991). Common factors affecting
  bond returns. *Journal of Fixed Income* 1(1).
- Diebold, F. X. and Li, C. (2006). Forecasting the term structure of
  government bond yields. *Journal of Econometrics* 130(2).
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
  measurement models. *Journal of Derivatives* 3(2).
- Board of Governors of the Federal Reserve System. H.15 Selected
  Interest Rates: Market Yield on U.S. Treasury Securities at Constant
  Maturity (series DGS3MO–DGS30), retrieved from FRED, Federal Reserve
  Bank of St. Louis. https://fred.stlouisfed.org

## Citation

If you use this work, please cite it as below (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{khubaib_treasury_yield_curve_risk_modeling_2026,
  author  = {Khubaib, Ahmed},
  title   = {Treasury Yield Curve and Interest Rate Risk},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/ahmedkhubaib47/treasury-yield-curve-risk-modeling}
}
```
