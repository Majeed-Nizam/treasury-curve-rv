"""Sanity tests. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd

from curve_rv.backtest import Params, run
from curve_rv.fly import fly_exposures, pca_neutral_weights
from curve_rv.pca import pca

TENORS = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
MAT = np.array([1, 2, 3, 5, 7, 10], dtype=float)


def synthetic_curve(n_days=3000, seed=0, curvature_speed=0.05):
    """Yields (bp) built from a random-walk level, a random-walk slope, and a
    mean-reverting curvature factor, plus a little noise."""
    rng = np.random.default_rng(seed)
    level = 300 + np.cumsum(rng.normal(0, 5, n_days))
    slope = 100 + np.cumsum(rng.normal(0, 2, n_days))
    curv = np.zeros(n_days)
    for t in range(1, n_days):  # Ornstein-Uhlenbeck: pulled back towards 0
        curv[t] = curv[t - 1] * (1 - curvature_speed) + rng.normal(0, 1.5)
    slope_shape = (MAT - MAT.mean()) / MAT.std()
    curv_shape = -((MAT - 4.5) ** 2)
    curv_shape = (curv_shape - curv_shape.mean()) / curv_shape.std()
    y = (level[:, None] + slope[:, None] * slope_shape / 3 + curv[:, None] * curv_shape
         + rng.normal(0, 0.5, (n_days, len(MAT))))
    idx = pd.bdate_range("2000-01-03", periods=n_days)
    return pd.DataFrame(y, index=idx, columns=TENORS)


def test_pca_weights_neutralise_level_and_slope():
    y = synthetic_curve()
    res = pca(y.diff().dropna())
    a, b = pca_neutral_weights(res.loadings)
    exp = fly_exposures(res.loadings, a, b)
    assert abs(exp["PC1"]) < 1e-10 and abs(exp["PC2"]) < 1e-10
    assert abs(exp["PC3"]) > 0.1  # but it keeps its curvature exposure


def test_explained_variance_ordering():
    res = pca(synthetic_curve().diff().dropna())
    assert res.explained.is_monotonic_decreasing
    assert res.explained["PC1"] > 0.5


def test_no_lookahead():
    """Positions up to a cutoff must not change when later data is added or altered."""
    y = synthetic_curve(seed=1)
    p = Params(pca_window=504, z_window=126)
    cutoff = y.index[2200]
    full = run(y, p)
    truncated = run(y.loc[:cutoff], p)
    # Scramble everything after the cutoff: the past must be unaffected.
    scrambled = y.copy()
    scrambled.loc[scrambled.index > cutoff] = scrambled.loc[scrambled.index > cutoff].to_numpy()[::-1]
    alt = run(scrambled, p)
    common = truncated.index
    pd.testing.assert_series_equal(full.loc[common, "position"], truncated["position"])
    pd.testing.assert_series_equal(alt.loc[common, "position"], truncated["position"])
    pd.testing.assert_series_equal(full.loc[common, "a"], truncated["a"])


def test_makes_money_when_the_fly_mean_reverts():
    """Build a curve whose 50/50 fly is a pure mean-reverting process: the
    strategy must make money before costs. This checks the P&L sign convention."""
    rng = np.random.default_rng(2)
    n = 2500
    level = 300 + np.cumsum(rng.normal(0, 5, n))
    curv = np.zeros(n)
    for t in range(1, n):
        curv[t] = 0.9 * curv[t - 1] + rng.normal(0, 2)
    y = pd.DataFrame({t: level for t in TENORS}, index=pd.bdate_range("2000-01-03", periods=n))
    y["5Y"] = level + curv
    out = run(y, Params(pca_window=504, z_window=126, cost_bp=0.0, weighting="5050"))
    assert out["pnl"].sum() > 0


def test_costs_reduce_pnl():
    y = synthetic_curve(seed=3)
    free = run(y, Params(pca_window=504, cost_bp=0.0))["pnl"].sum()
    costly = run(y, Params(pca_window=504, cost_bp=0.5))["pnl"].sum()
    assert costly < free
