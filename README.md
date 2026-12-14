# Treasury Yield Curve and Interest Rate Risk

Interest rate risk analysis using public Treasury yield data: decomposing yield curve movements into level, slope and curvature factors and measuring portfolio sensitivity to each.

## Problem

A single duration number assumes parallel yield shifts. Real curve movements twist and bend, so factor-based sensitivity gives a more honest picture of interest rate risk — the Orange County portfolio losses are the classic case study.

## Data

Public Treasury yield data acquired from FRED.

## Methodology

- FRED data acquisition
- Level, slope and curvature factor construction
- OLS regression of yield changes on factors
- Factor durations and portfolio sensitivity
- Interest rate shock scenarios
- Orange County portfolio case study
- Monthly Value at Risk
- Robustness analysis

## Status

Repository reconstruction in progress. Original code and numerical results are being recovered and will be verified before publication; where original code cannot be recovered, the implementation will be reconstructed from the documented methodology and labeled as a reconstructed implementation.

## Limitations

- Three factors summarize, but do not exhaust, curve dynamics.
- Historical factor volatility may understate stressed regimes.

## Future Improvements

- Principal component factors alongside level/slope/curvature
- Key-rate duration comparison
