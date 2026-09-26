"""2s5s10s butterfly construction.

A butterfly ("fly") is a three-leg trade on the curve: the belly (5Y) against
the two wings (2Y and 10Y). We track it as a yield spread in bp:

    F = y5 - a * y2 - b * y10

Receiving the fly (betting F falls) means buying the 5Y bond and selling a and b
units of the 2Y and 10Y, where units are DV01 (the dollar P&L of a position for
a 1bp move in its yield). With $1 of DV01 on the belly, a 1bp fall in F makes $1.

The whole question is how to choose a and b.

* The textbook "50/50" fly uses a = b = 0.5. It is simple, but it is usually not
  neutral to the other curve moves: if the curve steepens, the 50/50 fly moves too,
  so a position in it is partly a hidden bet on the slope of the curve.

* The PCA-weighted fly picks a and b so that F has zero exposure to PC1 (level)
  and PC2 (slope). What is left is mostly PC3 (curvature) plus noise, which is
  the thing we actually want to trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEGS = ("2Y", "5Y", "10Y")  # (short wing, belly, long wing)


def pca_neutral_weights(loadings: pd.DataFrame, legs=LEGS) -> tuple[float, float]:
    """Solve for (a, b) so that the fly has zero PC1 and PC2 exposure.

    A move of one unit of PCj changes each tenor's yield by its loading e_j(tenor).
    The fly moves by  e_j(belly) - a*e_j(short) - b*e_j(long).  Setting that to zero
    for j = 1 and j = 2 gives two linear equations in two unknowns:

        [e1(short) e1(long)] [a]   [e1(belly)]
        [e2(short) e2(long)] [b] = [e2(belly)]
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
    """Exposure of the fly to each principal component (bp of fly per unit of PC)."""
    short, belly, long_ = legs
    return loadings.loc[belly] - a * loadings.loc[short] - b * loadings.loc[long_]


def half_life(fly: pd.Series) -> float:
    """Rough mean-reversion half-life of the fly, in trading days.

    Fits an AR(1) in difference form,  dF_t = c + phi * F_{t-1} + noise,  by OLS.
    If phi < 0 the fly is pulled back towards its mean, and deviations halve in
    ln(2) / -ln(1 + phi) days. If phi >= 0 there is no measurable pull (returns inf).
    Short samples bias phi towards more reversion, so treat the number as indicative.
    """
    f = fly.dropna()
    d = f.diff().iloc[1:]
    lag = f.shift(1).iloc[1:]
    X = np.column_stack([np.ones(len(lag)), lag.to_numpy()])
    phi = np.linalg.lstsq(X, d.to_numpy(), rcond=None)[0][1]
    return float(np.log(2) / -np.log(1 + phi)) if phi < 0 else float("inf")
