"""Walk-forward backtest of a mean-reversion trade on the 2s5s10s fly.

Timing (to avoid look-ahead)
- The weights (a, b) are refit on the first trading day of each month from the
  trailing `pca_window` days, then frozen until the next refit. First day rather
  than last, because you only know a day was the last of the month once the
  next one arrives.
- The z-score at close t only uses data up to t and sets the position held
  overnight, which earns the fly's move from t to t+1.
- Every change in holdings, refits included, pays `cost_bp` per leg.
tests/test_backtest.py checks the no-look-ahead part by truncating the data.

Signal. z > entry means the belly is cheap against the wings, so receive the fly
(position -1, makes money if F falls). z < -entry means pay it (+1). Close when
z crosses back through `exit`.

P&L is in bp per $1 of belly DV01.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fly import LEGS, fly_level, pca_neutral_weights
from .pca import pca


@dataclass(frozen=True)
class Params:
    # defaults fixed before running on real data
    pca_window: int = 756     # ~3 years of daily changes to estimate the weights
    z_window: int = 126       # ~6 months lookback for the fly's mean and std
    entry: float = 1.0        # open when |z| > entry
    exit: float = 0.0         # close when z crosses back through +/- exit
    cost_bp: float = 0.25     # cost per leg, in bp of yield per unit of DV01 traded
    weighting: str = "pca"    # "pca" (level- and slope-neutral) or "5050"


def refit_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each calendar month (knowable on the day itself)."""
    months = pd.Series(index.to_period("M"), index=index)
    return index[(months != months.shift(1)).to_numpy()]


def _next_position(pos: int, z: float, entry: float, exit_: float) -> int:
    if np.isnan(z):
        return pos
    if z > entry:
        return -1                 # fly cheap -> receive it (bet F falls)
    if z < -entry:
        return 1                  # fly rich -> pay it (bet F rises)
    if pos == -1 and z <= exit_:
        return 0
    if pos == 1 and z >= -exit_:
        return 0
    return pos


def run(yields_bp: pd.DataFrame, params: Params = Params(), pca_tenors=None, legs=LEGS) -> pd.DataFrame:
    """yields_bp: daily yields in bp, including the fly legs and the PCA tenors.

    Returns one row per day from the first refit, with the weights in force, the
    fly, its z-score, the position and gross/cost/net P&L in bp.
    """
    pca_tenors = list(yields_bp.columns) if pca_tenors is None else list(pca_tenors)
    y = yields_bp.dropna()
    dy = y.diff()
    idx = y.index
    need = max(params.pca_window + 1, params.z_window)
    refits = [d for d in refit_dates(idx) if idx.get_loc(d) >= need]
    if not refits:
        raise ValueError("Not enough history for the chosen windows")

    pieces = []
    for i, r in enumerate(refits):
        loc = idx.get_loc(r)
        if params.weighting == "pca":
            window = dy.iloc[loc + 1 - params.pca_window: loc + 1][pca_tenors]
            a, b = pca_neutral_weights(pca(window).loadings, legs)
        elif params.weighting == "5050":
            a, b = 0.5, 0.5
        else:
            raise ValueError(f"Unknown weighting {params.weighting!r}")

        stop = idx.get_loc(refits[i + 1]) if i + 1 < len(refits) else len(idx)
        # fly with these weights, going back far enough to fill the z-score window
        hist = y.iloc[loc + 1 - params.z_window: stop]
        f = fly_level(hist, a, b, legs)
        z = (f - f.rolling(params.z_window).mean()) / f.rolling(params.z_window).std()
        seg = pd.DataFrame({"a": a, "b": b, "fly": f, "z": z}).iloc[params.z_window - 1:]
        pieces.append(seg)  # days from r up to the next refit

    df = pd.concat(pieces)

    # positions have to be built day by day since each depends on the previous one
    pos, positions = 0, []
    for z in df["z"].to_numpy():
        pos = _next_position(pos, z, params.entry, params.exit)
        positions.append(pos)
    df["position"] = positions

    # holdings per leg in DV01, sign convention P&L = holding * change in yield
    short, belly, long_ = legs
    hold = pd.DataFrame({
        short: -df["position"] * df["a"],
        belly: df["position"],
        long_: -df["position"] * df["b"],
    })
    # P&L on day t comes from the holdings chosen at close t-1
    day_move = dy.loc[df.index, list(legs)]
    df["pnl_gross"] = (hold.shift(1) * day_move).sum(axis=1, min_count=1).fillna(0.0)
    traded = hold.diff().abs().sum(axis=1)
    traded.iloc[0] = hold.iloc[0].abs().sum()
    df["cost"] = params.cost_bp * traded
    df["pnl"] = df["pnl_gross"] - df["cost"]
    return df


def metrics(pnl: pd.Series, position: pd.Series | None = None) -> dict:
    """Summary statistics for a daily P&L series in bp."""
    pnl = pnl.dropna()
    if len(pnl) < 2 or pnl.std() == 0:
        return {"ann_pnl_bp": np.nan, "ann_vol_bp": np.nan, "sharpe": np.nan,
                "max_drawdown_bp": np.nan, "days": len(pnl)}
    cum = pnl.cumsum()
    out = {
        "ann_pnl_bp": pnl.mean() * 252,
        "ann_vol_bp": pnl.std() * np.sqrt(252),
        "sharpe": pnl.mean() / pnl.std() * np.sqrt(252),
        "max_drawdown_bp": (cum - cum.cummax()).min(),
        "days": len(pnl),
    }
    if position is not None:
        position = position.loc[pnl.index]
        in_mkt = position != 0
        out["time_in_market"] = in_mkt.mean()
        entries = (position != 0) & (position != position.shift(1))
        out["trades_per_year"] = entries.sum() / (len(pnl) / 252)
    return out

