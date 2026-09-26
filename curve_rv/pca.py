"""Principal component analysis of daily yield-curve moves.

We run PCA on daily *changes* in yields, not on yield levels. Levels drift for
decades (rates fell from ~8% in 1990 to ~0% in 2020), so their covariance is
dominated by that trend. Daily changes are closer to stationary, and their
covariance describes how the curve actually moves from one day to the next.

The first three components have a standard reading:
  PC1 "level":     all tenors move the same way (the whole curve shifts)
  PC2 "slope":     short end and long end move in opposite directions
  PC3 "curvature": the middle of the curve (the belly) moves against both ends
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    loadings: pd.DataFrame      # rows = tenors, columns = PC1, PC2, PC3 (unit-length eigenvectors)
    explained: pd.Series        # share of total variance explained by each component
    eigenvalues: pd.Series      # variance of each component, in bp^2 per day


def _orient(vecs: np.ndarray) -> np.ndarray:
    """Eigenvectors are only defined up to sign. Fix the sign so that
    PC1 > 0 means yields rose, PC2 > 0 means the curve steepened, and
    PC3 > 0 means the belly rose relative to the wings. Without this the
    components flip sign at random between estimation windows."""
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
    """PCA on a (days x tenors) table of daily yield changes in bp.

    We use the covariance matrix rather than the correlation matrix because
    every column is already in the same unit (bp), and the fact that some
    tenors move more than others is information we want to keep.
    """
    x = changes.dropna()
    x = x - x.mean()
    cov = np.cov(x.to_numpy(), rowvar=False)
    vals, vecs = np.linalg.eigh(cov)          # eigh: for symmetric matrices, ascending order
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
    """Re-estimate PCA on the trailing `window` days at each date in `dates`.

    Returns one row per date with the explained-variance shares and loadings,
    which is how we check whether the factor structure is stable over time.
    """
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
