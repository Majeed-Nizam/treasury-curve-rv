"""2s5s10s butterfly, tracked as F = y5 - a*y2 - b*y10 in bp.

a and b are DV01 per $1 of 5Y DV01, so a 1bp move in F is $1 of P&L.
The 50/50 fly (a = b = 0.5) still moves with level and slope. The PCA fly picks
a and b so F has no PC1 or PC2 exposure, which leaves mostly curvature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEGS = ("2Y", "5Y", "10Y")  # (short wing, belly, long wing)


def pca_neutral_weights(loadings: pd.DataFrame, legs=LEGS) -> tuple[float, float]:
    """(a, b) that give the fly zero PC1 and PC2 exposure.

    The fly's exposure to PCj is e_j(belly) - a*e_j(short) - b*e_j(long), so
    setting it to zero for j = 1, 2 is a 2x2 linear system.
    """
    short, belly, long_ = legs
    m = np.array([
        [loadings.loc[short, "PC1"], loadings.loc[long_, "PC1"]],
        [loadings.loc[short, "PC2"], loadings.loc[long_, "PC2"]],
    ])
    rhs = np.array([loadings.loc[belly, "PC1"], loadings.loc[belly, "PC2"]])
    a, b = np.linalg.solve(m, rhs)
    return float(a), float(b)


def fly_level(yields_bp: pd.DataFrame, a: float, b: float, legs=LEGS) -> pd.Series:
    short, belly, long_ = legs
    return yields_bp[belly] - a * yields_bp[short] - b * yields_bp[long_]


def fly_exposures(loadings: pd.DataFrame, a: float, b: float, legs=LEGS) -> pd.Series:
    """bp of fly move per unit of each PC."""
    short, belly, long_ = legs
    return loadings.loc[belly] - a * loadings.loc[short] - b * loadings.loc[long_]


def half_life(fly: pd.Series) -> float:
    """Mean-reversion half-life in trading days (inf if there's no pull back).

    OLS fit of dF_t = c + phi*F_{t-1}, half-life = ln2 / -ln(1 + phi).
    Biased towards faster reversion on short samples, so it's a rough number.
    """
    f = fly.dropna()
    d = f.diff().iloc[1:]
    lag = f.shift(1).iloc[1:]
    X = np.column_stack([np.ones(len(lag)), lag.to_numpy()])
    phi = np.linalg.lstsq(X, d.to_numpy(), rcond=None)[0][1]
    return float(np.log(2) / -np.log(1 + phi)) if phi < 0 else float("inf")
