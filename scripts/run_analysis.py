"""End-to-end Treasury yield curve risk analysis.

Pipeline
--------
1. Download daily constant-maturity Treasury yields from FRED (cached
   under ``data/``; synthetic fallback with explicit labelling if the
   download fails).
2. Resample to month-end and construct level/slope/curvature factors.
3. Regress monthly tenor yield changes on factor changes (OLS).
4. Build an example zero-coupon portfolio; compute factor durations
   (factor DV01s) and shock-scenario P&L.
5. Stylised leveraged-portfolio (Orange County-style) case study.
6. Monthly historical and parametric VaR / Expected Shortfall.
7. Robustness: subsample stability of the 10Y factor regression.

Outputs in ``results/``: ``summary.json`` plus figures
(``yield_curves.png``, ``factors.png``, ``factor_loadings.png``,
``scenario_pnl.png``, ``leveraged_case.png``, ``var_distribution.png``).

Run from the repository root:
    python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from yieldcurve import (  # noqa: E402
    FACTOR_NAMES,
    ZeroCouponPortfolio,
    changes_bp,
    compute_factors,
    factor_summary,
    historical_pnl,
    leveraged_portfolio_case,
    load_yields,
    month_end,
    regress_yields_on_factors,
    scenario_table,
    subsample_stability,
    var_report,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "results")
CACHE_PATH = os.path.join(ROOT, "data", "fred_treasury_yields.csv")

# Example portfolio: face amounts (currency units) at each curve tenor.
PORTFOLIO_FACE = {0.25: 2_000_000, 2.0: 3_000_000, 5.0: 4_000_000,
                  10.0: 4_000_000, 30.0: 2_000_000}

SUBSAMPLES = {
    "2010-2019 (post-GFC, low rates)": ("2010-01-01", "2019-12-31"),
    "2020-2021 (pandemic easing)": ("2020-01-01", "2021-12-31"),
    "2022-2023 (tightening)": ("2022-01-01", "2023-12-31"),
    "2024-latest": ("2024-01-01", "2100-01-01"),
}


def plot_yield_curves(monthly: pd.DataFrame, path: str) -> None:
    """Curve snapshots: earliest, latest, and selected regime dates."""
    picks = {}
    for label, target in [
        ("2011-08 (debt-ceiling crisis)", "2011-08-31"),
        ("2020-03 (pandemic trough)", "2020-03-31"),
        ("2022-10 (tightening peak slope inversion)", "2022-10-31"),
        ("2023-10 (10Y peak)", "2023-10-31"),
    ]:
        idx = monthly.index.get_indexer([pd.Timestamp(target)], method="nearest")[0]
        picks[label] = monthly.iloc[idx]
    picks[f"Latest ({monthly.index[-1].date()})"] = monthly.iloc[-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, curve in picks.items():
        ax.plot(curve.index.astype(float), curve.values, marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 2, 5, 10, 30])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Tenor (years, log scale)")
    ax.set_ylabel("Yield (%)")
    ax.set_title("Treasury yield curve snapshots (month-end)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_factors(factors: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for ax, name in zip(axes, FACTOR_NAMES):
        ax.plot(factors.index, factors[name], linewidth=1.2)
        ax.set_ylabel(f"{name} (pp)")
        ax.grid(alpha=0.3)
    axes[0].set_title("Level / slope / curvature factors (month-end)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loadings(tenors, loadings: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(tenors))
    width = 0.25
    for j, name in enumerate(FACTOR_NAMES):
        ax.bar(x + (j - 1) * width, loadings[:, j], width=width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}Y" for t in tenors])
    ax.set_ylabel("Loading (bp of yield per 1bp factor move)")
    ax.set_title("OLS loadings of tenor yield changes on factor changes")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scenarios(scenarios: list[dict], path: str) -> None:
    labels = [s["scenario"] for s in scenarios]
    linear = [s["linear_pnl"] for s in scenarios]
    exact = [s["exact_pnl"] for s in scenarios]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(y - 0.2, linear, height=0.4, label="Linear (factor duration)")
    ax.barh(y + 0.2, exact, height=0.4, label="Exact repricing")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Portfolio P&L (currency units)")
    ax.set_title("Shock scenario P&L: factor-duration approximation vs exact")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_leveraged_case(case: dict, path: str) -> None:
    rows = case["scenarios"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        [r["parallel_rise_bp"] for r in rows],
        [r["remaining_equity"] for r in rows],
        marker="o",
        linewidth=1.8,
    )
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.0, label="Equity wiped out")
    ax.set_xlabel("Parallel rise in yields (bp)")
    ax.set_ylabel("Remaining equity (per 100 initial)")
    ax.set_title(
        "Stylised leveraged long-duration portfolio\n"
        f"({case['leverage_assets_to_equity']:.0f}x leverage, "
        f"asset duration {case['asset_modified_duration']:.0f})"
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_var_distribution(pnl: pd.Series, var99: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pnl, bins=40, alpha=0.75, edgecolor="white")
    ax.axvline(-var99, color="red", linestyle="--", linewidth=1.4,
               label=f"99% monthly VaR = {var99:,.0f}")
    ax.set_xlabel("Monthly portfolio P&L (currency units)")
    ax.set_ylabel("Months")
    ax.set_title("Historical-simulation monthly P&L distribution (factor model)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    daily, provenance = load_yields(cache_path=CACHE_PATH)
    monthly = month_end(daily)
    factors = compute_factors(monthly)
    yield_changes = changes_bp(monthly)
    factor_changes = changes_bp(factors)

    regression = regress_yields_on_factors(yield_changes, factor_changes)
    loadings = regression.pop("loadings_matrix")
    tenors = regression["tenors"]

    latest_curve = monthly.iloc[-1]
    portfolio = ZeroCouponPortfolio(
        tenors=tenors,
        face_amounts=[PORTFOLIO_FACE[t] for t in tenors],
        yields_pct=[latest_curve[t] for t in tenors],
    )
    factor_dv01 = portfolio.factor_dv01(loadings)
    scenarios = scenario_table(portfolio, loadings)
    case = leveraged_portfolio_case()
    risk = var_report(factor_changes, factor_dv01, portfolio.value())
    robustness = subsample_stability(yield_changes, factor_changes, SUBSAMPLES)

    summary = {
        "data_provenance": provenance,
        "sample": {
            "monthly_observations": int(len(monthly)),
            "start": str(monthly.index[0].date()),
            "end": str(monthly.index[-1].date()),
            "tenors_years": tenors,
            "latest_curve_yields_pct": {
                str(t): float(latest_curve[t]) for t in tenors
            },
        },
        "factor_summary": factor_summary(factor_changes),
        "regression": regression,
        "portfolio": {
            "face_by_tenor": {str(k): v for k, v in PORTFOLIO_FACE.items()},
            "value": portfolio.value(),
            "dv01_by_tenor": {
                str(t): float(d)
                for t, d in zip(tenors, portfolio.dv01_by_tenor())
            },
            "factor_dv01": factor_dv01,
            "scenarios": scenarios,
        },
        "leveraged_case_stylised": case,
        "monthly_var": risk,
        "robustness_subsamples_10y": robustness,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    plot_yield_curves(monthly, os.path.join(RESULTS_DIR, "yield_curves.png"))
    plot_factors(factors, os.path.join(RESULTS_DIR, "factors.png"))
    plot_loadings(tenors, loadings, os.path.join(RESULTS_DIR, "factor_loadings.png"))
    plot_scenarios(scenarios, os.path.join(RESULTS_DIR, "scenario_pnl.png"))
    plot_leveraged_case(case, os.path.join(RESULTS_DIR, "leveraged_case.png"))
    pnl = historical_pnl(factor_changes, factor_dv01)
    plot_var_distribution(
        pnl, risk["historical_99pct"]["var"],
        os.path.join(RESULTS_DIR, "var_distribution.png"),
    )

    print(f"Data source: {provenance['source']}")
    print(f"Monthly sample: {summary['sample']['start']} to "
          f"{summary['sample']['end']} ({len(monthly)} curves)")
    print("Factor monthly volatility (bp):",
          {k: round(v, 1) for k, v in
           summary['factor_summary']['monthly_volatility_bp'].items()})
    print("\nOLS loadings (bp yield per 1bp factor) and R^2:")
    for tenor in tenors:
        entry = regression["by_tenor"][str(tenor)]
        loads = entry["loadings"]
        print(f"  {tenor:>5g}Y  level={loads['level']:+.3f}  "
              f"slope={loads['slope']:+.3f}  curvature={loads['curvature']:+.3f}  "
              f"R^2={entry['r_squared']:.4f}")
    print(f"\nPortfolio value={portfolio.value():,.0f}")
    print("Factor DV01:", {k: round(v) for k, v in factor_dv01.items()})
    print("\nScenarios:")
    for row in scenarios:
        print(f"  {row['scenario']:<42s} linear={row['linear_pnl']:>12,.0f}  "
              f"exact={row['exact_pnl']:>12,.0f}")
    print(f"\nStylised leveraged case: equity wiped out at "
          f"+{case['wipeout_parallel_rise_bp']:.0f}bp parallel rise")
    print(f"Monthly VaR 99% historical={risk['historical_99pct']['var']:,.0f} "
          f"({risk['historical_99pct']['var_pct_of_value']:.2f}% of value), "
          f"ES={risk['historical_99pct']['expected_shortfall']:,.0f}; "
          f"parametric={risk['parametric_99pct']['var']:,.0f}")
    print(f"Worst historical month: {risk['worst_month']} "
          f"P&L={risk['worst_month_pnl']:,.0f}")
    print(f"\nWrote results to {os.path.normpath(RESULTS_DIR)}/")


if __name__ == "__main__":
    main()
