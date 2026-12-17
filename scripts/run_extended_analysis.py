"""Extended Treasury yield curve risk analysis.

Pipeline
--------
1. Load the core (5-tenor) and extended (10-tenor) FRED panels
   (cached under ``data/``; labeled synthetic fallback if the
   download fails -- provenance is recorded in the output either way).
2. Fit Nelson-Siegel and Svensson curves to every month-end curve on
   the extended panel; compare fit quality and parameter stability.
3. PCA of monthly yield changes (extended panel) and comparison with
   the level/slope/curvature factors.
4. Historical scenario replays (2013 taper tantrum, March 2020,
   2022 tightening) with P&L decomposition by maturity bucket and
   by factor.
5. Rolling out-of-sample factor-hedging backtest (level-only vs
   level/slope/curvature vs PCA hedges).
6. Rolling one-day VaR backtest on daily hypothetical P&L
   (historical simulation and Gaussian, 95% and 99%, Kupiec tests,
   Basel traffic-light zone for the last 250 days at 99%).

Outputs in ``results/``: ``extended_summary.json``,
``extended_results.md`` and SVG figures (``curve_fit_latest.svg``,
``curve_fit_history.svg``, ``pca.svg``, ``historical_scenarios.svg``,
``hedge_effectiveness.svg``, ``var_backtest.svg``).

Run from the repository root:
    python scripts/run_extended_analysis.py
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
    changes_bp,
    compare_with_lsc,
    compute_factors,
    daily_portfolio_pnl,
    fit_curve_history,
    historical_scenario_table,
    load_extended_yields,
    load_yields,
    month_end,
    nelson_siegel_yield,
    pca_yield_changes,
    regress_yields_on_factors,
    rolling_hedge_backtest,
    rolling_var_backtest,
    svensson_yield,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "results")
CORE_CACHE = os.path.join(ROOT, "data", "fred_treasury_yields.csv")
EXTENDED_CACHE = os.path.join(ROOT, "data", "fred_treasury_yields_extended.csv")

# Illustrative portfolio used across the repository (stylized).
PORTFOLIO_FACE = {0.25: 2_000_000, 2.0: 3_000_000, 5.0: 4_000_000,
                  10.0: 4_000_000, 30.0: 2_000_000}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, name), format="svg")
    plt.close(fig)


def plot_curve_fit_latest(monthly_ext, ns_history, sv_history) -> None:
    maturities = np.array([float(c) for c in monthly_ext.columns])
    latest = monthly_ext.iloc[-1]
    smooth = np.exp(np.linspace(np.log(0.25), np.log(30.0), 200))
    ns_params = ns_history["params"].iloc[-1]
    sv_params = sv_history["params"].iloc[-1]
    fig, (ax, ax_resid) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax.plot(maturities, latest.values, "o", label="Observed (FRED par yields)")
    ax.plot(smooth, nelson_siegel_yield(
        smooth, ns_params["beta0"], ns_params["beta1"],
        ns_params["beta2"], ns_params["tau"]), label="Nelson-Siegel fit")
    ax.plot(smooth, svensson_yield(
        smooth, sv_params["beta0"], sv_params["beta1"], sv_params["beta2"],
        sv_params["beta3"], sv_params["tau1"], sv_params["tau2"]),
        label="Svensson fit")
    ax.set_xscale("log")
    ax.set_xticks(maturities)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylabel("Yield (%)")
    ax.set_title("Latest month-end curve: Nelson-Siegel vs Svensson")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax_resid.plot(maturities, ns_history["residuals_bp"].iloc[-1].values,
                  "o-", label="Nelson-Siegel residual")
    ax_resid.plot(maturities, sv_history["residuals_bp"].iloc[-1].values,
                  "o-", label="Svensson residual")
    ax_resid.axhline(0.0, color="black", linewidth=0.8)
    ax_resid.set_xlabel("Tenor (years, log scale)")
    ax_resid.set_ylabel("Residual (bp)")
    ax_resid.grid(alpha=0.3)
    ax_resid.legend(frameon=False, fontsize=8)
    save(fig, "curve_fit_latest.svg")


def plot_curve_fit_history(ns_history, sv_history) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    ax = axes[0, 0]
    ax.plot(ns_history["rmse_bp"].index, ns_history["rmse_bp"],
            linewidth=1.1, label="Nelson-Siegel")
    ax.plot(sv_history["rmse_bp"].index, sv_history["rmse_bp"],
            linewidth=1.1, label="Svensson")
    ax.set_ylabel("Fit RMSE (bp)")
    ax.set_title("Month-end curve fit RMSE")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for name in ("beta0", "beta1", "beta2"):
        ax.plot(ns_history["params"].index, ns_history["params"][name],
                linewidth=1.0, label=name)
    ax.set_ylabel("Beta (pp)")
    ax.set_title("Nelson-Siegel betas")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    for name in ("beta0", "beta1", "beta2", "beta3"):
        ax.plot(sv_history["params"].index, sv_history["params"][name],
                linewidth=1.0, label=name)
    ax.set_ylabel("Beta (pp)")
    ax.set_title("Svensson betas (note instability of beta2/beta3)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    ax.plot(ns_history["params"].index, ns_history["params"]["tau"],
            linewidth=1.0, label="NS tau")
    ax.plot(sv_history["params"].index, sv_history["params"]["tau1"],
            linewidth=1.0, label="Svensson tau1")
    ax.plot(sv_history["params"].index, sv_history["params"]["tau2"],
            linewidth=1.0, label="Svensson tau2")
    ax.set_yscale("log")
    ax.set_ylabel("Decay parameter (years, log scale)")
    ax.set_title("Decay parameters")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "curve_fit_history.svg")


def plot_pca(pca_result) -> None:
    loadings = pca_result["loadings"]
    tenors = np.array([float(t) for t in loadings.index])
    fig, (ax, ax_var) = plt.subplots(1, 2, figsize=(10, 4.5))
    for name in ("PC1", "PC2", "PC3"):
        ax.plot(tenors, loadings[name].values, "o-", label=name)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(tenors)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Tenor (years, log scale)")
    ax.set_ylabel("Loading")
    ax.set_title("PCA loadings (monthly yield changes)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    variance = pca_result["variance_explained"][:6] * 100.0
    ax_var.bar([f"PC{i + 1}" for i in range(len(variance))], variance)
    ax_var.plot([f"PC{i + 1}" for i in range(len(variance))],
                np.cumsum(variance), "o-", color="black", label="Cumulative")
    ax_var.set_ylabel("Variance explained (%)")
    ax_var.set_title("Variance explained")
    ax_var.grid(axis="y", alpha=0.3)
    ax_var.legend(frameon=False)
    save(fig, "pca.svg")


def plot_scenarios(scenarios) -> None:
    fig, (ax, ax_pnl) = plt.subplots(1, 2, figsize=(11, 4.5))
    for scenario in scenarios:
        changes = scenario["yield_change_bp_extended_panel"]
        tenors = np.array([float(t) for t in changes])
        ax.plot(tenors, list(changes.values()), "o-",
                label=scenario["scenario"])
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(tenors)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Tenor (years, log scale)")
    ax.set_ylabel("Yield change (bp)")
    ax.set_title("Historical curve moves")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)

    buckets = list(scenarios[0]["pnl_by_maturity_bucket"])
    x = np.arange(len(buckets))
    width = 0.8 / len(scenarios)
    for i, scenario in enumerate(scenarios):
        values = [scenario["pnl_by_maturity_bucket"][b] / 1000.0
                  for b in buckets]
        ax_pnl.bar(x + (i - (len(scenarios) - 1) / 2) * width, values,
                   width=width, label=scenario["scenario"])
    ax_pnl.axhline(0.0, color="black", linewidth=0.8)
    ax_pnl.set_xticks(x)
    ax_pnl.set_xticklabels([f"{float(b):g}Y" for b in buckets])
    ax_pnl.set_ylabel("P&L by bucket (thousands)")
    ax_pnl.set_title("Exact P&L by maturity bucket")
    ax_pnl.grid(axis="y", alpha=0.3)
    save(fig, "historical_scenarios.svg")


def plot_hedging(hedge_result) -> None:
    summary = hedge_result["summary"]["strategies"]
    labels = {
        "unhedged": "Unhedged",
        "level_only": "Level only",
        "level_slope_curvature": "Level+slope+curvature",
        "pc1_only": "PC1 only",
        "pc1_pc2_pc3": "PC1+PC2+PC3",
    }
    fig, (ax, ax_cum) = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(labels)
    ax.bar([labels[n] for n in names],
           [summary[n]["monthly_pnl_std"] / 1000.0 for n in names])
    ax.set_ylabel("Monthly P&L std (thousands)")
    ax.set_title("Out-of-sample hedged P&L volatility")
    ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    pnl = hedge_result["pnl"]
    for name in ("unhedged", "level_only", "level_slope_curvature",
                 "pc1_pc2_pc3"):
        ax_cum.plot(pnl.index, pnl[name].cumsum() / 1000.0,
                    linewidth=1.1, label=labels[name])
    ax_cum.set_ylabel("Cumulative P&L (thousands)")
    ax_cum.set_title("Cumulative monthly P&L")
    ax_cum.grid(alpha=0.3)
    ax_cum.legend(frameon=False, fontsize=8)
    save(fig, "hedge_effectiveness.svg")


def plot_var_backtest(forecasts) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    loss = -forecasts["pnl"] / 1000.0
    ax.plot(forecasts.index, loss, linewidth=0.4, color="0.6",
            label="Realised daily loss")
    ax.plot(forecasts.index, forecasts["var99_historical"] / 1000.0,
            linewidth=0.9, color="red",
            label="99% VaR forecast (historical simulation)")
    exceed = forecasts["exceed_99_historical"]
    ax.plot(forecasts.index[exceed], loss[exceed], "o", markersize=3,
            color="red", label="Exceedance")
    ax.set_ylabel("Loss / VaR (thousands)")
    ax.set_title("Rolling one-day 99% VaR backtest (250-day window)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "var_backtest.svg")


def write_results_markdown(summary: dict, path: str) -> None:
    """Human-readable tables mirroring extended_summary.json."""
    ns = summary["curve_fitting"]["nelson_siegel"]
    sv = summary["curve_fitting"]["svensson"]
    pca = summary["pca"]
    lines = [
        "# Extended results",
        "",
        "Generated by `scripts/run_extended_analysis.py`; full detail in "
        "`extended_summary.json`. Check `data_provenance` there before "
        "quoting any number.",
        "",
        "## Curve fitting (month-end, extended 10-tenor panel)",
        "",
        "| Model | Mean RMSE (bp) | Median | p95 | Max | Worst curve |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label, entry in (("Nelson-Siegel", ns), ("Svensson", sv)):
        r = entry["rmse_bp"]
        lines.append(
            f"| {label} | {r['mean']:.2f} | {r['median']:.2f} | "
            f"{r['p95']:.2f} | {r['max']:.2f} | {r['worst_curve']} |"
        )
    lines += ["", "RMSE by tenor (bp):", "",
              "| Tenor | Nelson-Siegel | Svensson |", "|---|---:|---:|"]
    for tenor in ns["rmse_by_tenor_bp"]:
        lines.append(
            f"| {float(tenor):g}Y | {ns['rmse_by_tenor_bp'][tenor]:.2f} | "
            f"{sv['rmse_by_tenor_bp'][tenor]:.2f} |"
        )
    lines += [
        "",
        "## PCA of monthly yield changes",
        "",
        "| Component | Variance explained | Cumulative | Score vol (bp) |",
        "|---|---:|---:|---:|",
    ]
    for name in ("PC1", "PC2", "PC3", "PC4"):
        lines.append(
            f"| {name} | {100 * pca['variance_explained'][name]:.1f}% | "
            f"{100 * pca['cumulative_variance_explained'][name]:.1f}% | "
            f"{pca['score_volatility_bp'][name]:.1f} |"
        )
    lines += [
        "",
        "## Historical scenario replays (stylized portfolio)",
        "",
        "| Scenario | Window | Total P&L | % of start value | "
        "Linear factor P&L | Residual |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in summary["historical_scenarios"]:
        lines.append(
            f"| {s['scenario']} | {s['start_date']} to {s['end_date']} | "
            f"{s['total_pnl']:,.0f} | "
            f"{s['total_pnl_pct_of_start_value']:.2f}% | "
            f"{s['linear_factor_pnl_total']:,.0f} | "
            f"{s['residual_exact_minus_linear']:,.0f} |"
        )
    lines += [
        "",
        "## Rolling hedge backtest (out of sample, monthly)",
        "",
        "| Strategy | P&L std | Mean abs P&L | Worst month | "
        "Variance reduction |",
        "|---|---:|---:|---:|---:|",
    ]
    strategy_labels = {
        "unhedged": "Unhedged",
        "level_only": "Level only",
        "level_slope_curvature": "Level + slope + curvature",
        "pc1_only": "PC1 only",
        "pc1_pc2_pc3": "PC1 + PC2 + PC3",
    }
    for name, entry in summary["hedging"]["strategies"].items():
        lines.append(
            f"| {strategy_labels.get(name, name)} | {entry['monthly_pnl_std']:,.0f} | "
            f"{entry['mean_abs_monthly_pnl']:,.0f} | "
            f"{entry['worst_month_pnl']:,.0f} | "
            f"{entry['variance_reduction_vs_unhedged_pct']:.2f}% |"
        )
    lines += [
        "",
        "## Rolling one-day VaR backtest (daily)",
        "",
        "| Method | Forecasts | Exceedances | Expected | Rate | "
        "Kupiec p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    method_labels = {
        "historical_95pct": "Historical simulation 95%",
        "gaussian_95pct": "Gaussian 95%",
        "historical_99pct": "Historical simulation 99%",
        "gaussian_99pct": "Gaussian 99%",
    }
    for name, entry in summary["var_backtest"]["results"].items():
        lines.append(
            f"| {method_labels.get(name, name)} | {entry['forecasts']} | {entry['exceedances']} | "
            f"{entry['expected_exceedances']:.1f} | "
            f"{100 * entry['exceedance_rate']:.2f}% | "
            f"{entry['kupiec_p_value']:.3f} |"
        )
    lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    daily_core, core_provenance = load_yields(cache_path=CORE_CACHE)
    daily_ext, ext_provenance = load_extended_yields(cache_path=EXTENDED_CACHE)
    daily_core = daily_core.dropna(how="any")
    daily_ext = daily_ext.dropna(how="any")
    monthly_core = month_end(daily_core)
    monthly_ext = month_end(daily_ext)

    print("Fitting Nelson-Siegel to month-end curves...")
    ns_history = fit_curve_history("nelson_siegel", monthly_ext)
    print("Fitting Svensson to month-end curves...")
    sv_history = fit_curve_history("svensson", monthly_ext)

    factor_changes = changes_bp(compute_factors(monthly_core))
    core_changes = changes_bp(monthly_core)
    pca_result = pca_yield_changes(changes_bp(monthly_ext))
    pca_comparison = compare_with_lsc(pca_result, factor_changes, core_changes)

    regression = regress_yields_on_factors(core_changes, factor_changes)
    loadings = regression["loadings_matrix"]
    scenarios = historical_scenario_table(
        daily_core, daily_ext, PORTFOLIO_FACE, loadings
    )

    print("Running rolling hedge backtest...")
    hedge_result = rolling_hedge_backtest(
        monthly_core, monthly_ext, PORTFOLIO_FACE
    )
    daily_pnl = daily_portfolio_pnl(daily_core, PORTFOLIO_FACE)
    var_result = rolling_var_backtest(daily_pnl)

    # Latest-curve fit detail for the summary.
    latest_ns = {
        "date_label": str(monthly_ext.index[-1].date()),
        "params": {k: float(v) for k, v in ns_history["params"].iloc[-1].items()},
        "rmse_bp": float(ns_history["rmse_bp"].iloc[-1]),
        "residuals_bp": {
            str(float(t)): float(v)
            for t, v in ns_history["residuals_bp"].iloc[-1].items()
        },
    }
    latest_sv = {
        "date_label": str(monthly_ext.index[-1].date()),
        "params": {k: float(v) for k, v in sv_history["params"].iloc[-1].items()},
        "rmse_bp": float(sv_history["rmse_bp"].iloc[-1]),
        "residuals_bp": {
            str(float(t)): float(v)
            for t, v in sv_history["residuals_bp"].iloc[-1].items()
        },
    }

    summary = {
        "data_provenance": {
            "core_panel": core_provenance,
            "extended_panel": ext_provenance,
            "note": (
                "Month-end panels are labeled with calendar month-end "
                "dates; the final month uses the last available daily "
                "observation. If either source says SYNTHETIC, all "
                "numbers are from simulated fallback data."
            ),
        },
        "sample": {
            "monthly_curves": int(len(monthly_ext)),
            "monthly_start_label": str(monthly_ext.index[0].date()),
            "monthly_end_label": str(monthly_ext.index[-1].date()),
            "daily_observations": int(len(daily_ext)),
            "daily_start": str(daily_ext.index.min().date()),
            "daily_end": str(daily_ext.index.max().date()),
        },
        "curve_fitting": {
            "nelson_siegel": ns_history["summary"],
            "svensson": sv_history["summary"],
            "latest_curve": {
                "observed_pct": {
                    str(float(t)): float(monthly_ext.iloc[-1][t])
                    for t in monthly_ext.columns
                },
                "nelson_siegel": latest_ns,
                "svensson": latest_sv,
            },
        },
        "pca": pca_result["summary"],
        "pca_vs_level_slope_curvature": pca_comparison,
        "historical_scenarios": scenarios,
        "hedging": hedge_result["summary"],
        "var_backtest": var_result["summary"],
    }
    with open(os.path.join(RESULTS_DIR, "extended_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    write_results_markdown(
        summary, os.path.join(RESULTS_DIR, "extended_results.md")
    )

    plot_curve_fit_latest(monthly_ext, ns_history, sv_history)
    plot_curve_fit_history(ns_history, sv_history)
    plot_pca(pca_result)
    plot_scenarios(scenarios)
    plot_hedging(hedge_result)
    plot_var_backtest(var_result["forecasts"])

    ns_r = ns_history["summary"]["rmse_bp"]
    sv_r = sv_history["summary"]["rmse_bp"]
    print(f"Data source (extended): {ext_provenance['source']}")
    print(f"Monthly curves: {len(monthly_ext)} "
          f"({summary['sample']['monthly_start_label']} to "
          f"{summary['sample']['monthly_end_label']} labels; daily to "
          f"{summary['sample']['daily_end']})")
    print(f"Curve fit RMSE bp: Nelson-Siegel mean={ns_r['mean']:.2f} "
          f"median={ns_r['median']:.2f} max={ns_r['max']:.2f}; "
          f"Svensson mean={sv_r['mean']:.2f} median={sv_r['median']:.2f} "
          f"max={sv_r['max']:.2f}")
    var_exp = pca_result["summary"]["variance_explained"]
    print("PCA variance explained: "
          + ", ".join(f"{k}={100 * var_exp[k]:.1f}%"
                      for k in ("PC1", "PC2", "PC3")))
    for scenario in scenarios:
        print(f"  {scenario['scenario']}: P&L={scenario['total_pnl']:,.0f} "
              f"({scenario['total_pnl_pct_of_start_value']:.2f}% of value)")
    for name, entry in hedge_result["summary"]["strategies"].items():
        print(f"  Hedge {name}: monthly P&L std="
              f"{entry['monthly_pnl_std']:,.0f}, variance reduction="
              f"{entry['variance_reduction_vs_unhedged_pct']:.2f}%")
    for name, entry in var_result["summary"]["results"].items():
        print(f"  VaR {name}: {entry['exceedances']} exceedances / "
              f"{entry['forecasts']} forecasts "
              f"(expected {entry['expected_exceedances']:.1f}, "
              f"Kupiec p={entry['kupiec_p_value']:.3f})")
    print(f"Wrote extended results to {os.path.normpath(RESULTS_DIR)}/")


if __name__ == "__main__":
    main()
