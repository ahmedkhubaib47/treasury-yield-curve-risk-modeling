"""Principal-component decomposition of yield changes.

PCA is run on the covariance matrix of *monthly yield changes in basis
points* across the extended 10-tenor panel (not on yield levels: levels
are near-unit-root, so a levels PCA mostly recovers the sample mean
curve; changes are the object a risk model must explain). Covariance
rather than correlation PCA is used so that tenors with larger yield
volatility -- economically, where the risk is -- carry more weight;
this is the Litterman-Scheinkman (1991) setup.

Sign conventions (eigenvectors are only identified up to sign) are fixed
so results are reproducible and interpretable:

* PC1: mean loading positive (a parallel shift up);
* PC2: loading at the longest tenor positive (steepening);
* PC3: loading at the tenor closest to 5Y positive (belly cheapening);
* higher PCs: loading of largest absolute value positive.

Scores are in bp-like units: a 1-unit PC1 score moves tenor ``i`` by
``loading[i, 0]`` bp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _apply_sign_conventions(loadings: np.ndarray, tenors: np.ndarray) -> np.ndarray:
    loadings = loadings.copy()
    for j in range(loadings.shape[1]):
        column = loadings[:, j]
        if j == 0:
            reference = column.mean()
        elif j == 1:
            reference = column[-1]
        elif j == 2:
            reference = column[int(np.argmin(np.abs(tenors - 5.0)))]
        else:
            reference = column[int(np.argmax(np.abs(column)))]
        if reference < 0:
            loadings[:, j] = -column
    return loadings


def pca_yield_changes(changes_bp: pd.DataFrame) -> dict:
    """PCA of a panel of yield changes (bp), columns = tenors in years.

    Returns eigenvalues, variance explained, loadings (tenors x PCs),
    scores (observations x PCs) and a JSON-ready summary.
    """
    clean = changes_bp.dropna(how="any")
    tenors = np.array([float(c) for c in clean.columns])
    values = clean.to_numpy(dtype=float)
    covariance = np.cov(values, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    loadings = _apply_sign_conventions(eigenvectors[:, order], tenors)
    total_variance = float(np.sum(eigenvalues))
    variance_explained = eigenvalues / total_variance
    scores = (values - values.mean(axis=0)) @ loadings
    pc_names = [f"PC{j + 1}" for j in range(len(tenors))]
    loadings_frame = pd.DataFrame(loadings, index=clean.columns, columns=pc_names)
    scores_frame = pd.DataFrame(scores, index=clean.index, columns=pc_names)

    reconstruction_rmse = {}
    for k in (1, 2, 3):
        approx = scores[:, :k] @ loadings[:, :k].T + values.mean(axis=0)
        reconstruction_rmse[f"{k}_pc"] = float(
            np.sqrt(np.mean((values - approx) ** 2))
        )

    summary = {
        "basis": "covariance of monthly yield changes (bp), extended panel",
        "observations": int(len(clean)),
        "tenors_years": [float(t) for t in tenors],
        "variance_explained": {
            name: float(v) for name, v in zip(pc_names, variance_explained)
        },
        "cumulative_variance_explained": {
            name: float(v)
            for name, v in zip(pc_names, np.cumsum(variance_explained))
        },
        "score_volatility_bp": {
            name: float(scores_frame[name].std(ddof=1)) for name in pc_names
        },
        "loadings": {
            name: {
                str(float(t)): float(loadings_frame.loc[t, name])
                for t in clean.columns
            }
            for name in pc_names[:3]
        },
        "reconstruction_rmse_bp": reconstruction_rmse,
    }
    return {
        "eigenvalues": eigenvalues,
        "variance_explained": variance_explained,
        "loadings": loadings_frame,
        "scores": scores_frame,
        "summary": summary,
    }


def compare_with_lsc(pca_result: dict, factor_changes_bp: pd.DataFrame,
                     yield_changes_bp: pd.DataFrame) -> dict:
    """Compare PC scores with level/slope/curvature factor changes.

    Reports the correlation matrix between the first three PC scores and
    the three interpretable factor changes, and the in-sample
    reconstruction RMSE of monthly yield changes using 3 PCs versus
    OLS on the level/slope/curvature factors. The comparison is
    restricted to the core
    tenors present in ``yield_changes_bp`` for the regression, while the
    PC reconstruction uses the same columns of the extended loadings so
    both are scored on identical data.
    """
    scores = pca_result["scores"][["PC1", "PC2", "PC3"]]
    aligned = scores.join(factor_changes_bp, how="inner").dropna()
    correlations = {
        pc: {
            factor: float(aligned[pc].corr(aligned[factor]))
            for factor in ("level", "slope", "curvature")
        }
        for pc in ("PC1", "PC2", "PC3")
    }

    # Reconstruction on the core tenors: 3 PCs (loadings rows for those
    # tenors, scores from the extended panel) vs OLS on LSC factors.
    core_tenors = list(yield_changes_bp.columns)
    y = yield_changes_bp.loc[aligned.index].to_numpy(dtype=float)
    pc_loadings = pca_result["loadings"].loc[core_tenors, ["PC1", "PC2", "PC3"]]
    pc_approx = (
        aligned[["PC1", "PC2", "PC3"]].to_numpy() @ pc_loadings.to_numpy().T
        + y.mean(axis=0)
    )
    x = np.column_stack(
        [np.ones(len(aligned)),
         aligned[["level", "slope", "curvature"]].to_numpy()]
    )
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    lsc_approx = x @ beta
    return {
        "score_correlations_with_lsc": correlations,
        "core_tenor_reconstruction_rmse_bp": {
            "three_pcs": float(np.sqrt(np.mean((y - pc_approx) ** 2))),
            "level_slope_curvature_ols": float(
                np.sqrt(np.mean((y - lsc_approx) ** 2))
            ),
            "note": (
                "Both scored in-sample on monthly changes at the core "
                "tenors; PCs are estimated on the extended 10-tenor "
                "panel, LSC loadings by OLS on the same core-tenor "
                "changes. In-sample fit favours whichever basis was "
                "fitted to the scored data, so treat this as descriptive."
            ),
        },
    }
