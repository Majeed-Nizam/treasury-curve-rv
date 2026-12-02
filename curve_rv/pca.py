"""PCA of daily yield changes.

Changes rather than levels, because levels drift for decades (about 8% in 1990
to about 0% in 2020) and that trend would dominate the covariance.
PC1 = level, PC2 = slope, PC3 = curvature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    loadings: pd.DataFrame      # tenors x PCs, unit-length eigenvectors
    explained: pd.Series        # share of variance
    eigenvalues: pd.Series      # bp^2 per day


def _orient(vecs: np.ndarray) -> np.ndarray:
    # eigenvector signs are arbitrary and flip between windows, so pin them down
    # (PC1 > 0 = yields up, PC2 > 0 = steeper, PC3 > 0 = belly up vs wings)
    v = vecs.copy()
    n = v.shape[0]
    mid = n // 2
    if v[:, 0].sum() < 0:
        v[:, 0] *= -1
    if len(v[0]) > 1 and v[-1, 1] - v[0, 1] < 0:
        v[:, 1] *= -1
    if len(v[0]) > 2 and v[mid, 2] - 0.5 * (v[0, 2] + v[-1, 2]) < 0:
        v[:, 2] *= -1
    return v


def pca(changes: pd.DataFrame, n_components: int = 3) -> PCAResult:
    """PCA on a days x tenors table of daily changes in bp.

    Covariance rather than correlation, since everything is already in bp and
    the difference in vol between tenors is information worth keeping.
    """
    x = changes.dropna()
    x = x - x.mean()
    cov = np.cov(x.to_numpy(), rowvar=False)
    vals, vecs = np.linalg.eigh(cov)          # ascending order
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vecs = _orient(vecs[:, :n_components])
    names = [f"PC{i + 1}" for i in range(n_components)]
    return PCAResult(
        loadings=pd.DataFrame(vecs, index=changes.columns, columns=names),
        explained=pd.Series(vals[:n_components] / vals.sum(), index=names),
        eigenvalues=pd.Series(vals[:n_components], index=names),
    )


def rolling_pca(changes: pd.DataFrame, window: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """PCA on the trailing `window` days at each date, to see if the factors are stable."""
    rows = []
    idx = changes.index
    for d in dates:
        loc = idx.get_loc(d)
        if loc + 1 < window:
            continue
        res = pca(changes.iloc[loc + 1 - window: loc + 1])
        row = {f"{pc}_share": res.explained[pc] for pc in res.explained.index}
        for pc in res.loadings.columns:
            for tenor, val in res.loadings[pc].items():
                row[f"{pc}_{tenor}"] = val
        row["date"] = d
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")
