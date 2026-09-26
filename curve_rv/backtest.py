"""Walk-forward backtest of a mean-reversion trade on the 2s5s10s fly.

Timeline rules (this is where most backtests go wrong):

1. On the first trading day of each month ("refit date") we estimate the fly
   weights (a, b) using only the trailing `pca_window` days of data up to that
   day's close. Those weights are then frozen until the next refit date.
   (The first trading day is used rather than the last, because on any given day
   you already know whether it is the first of a new month, but you only know
   it was the last one after the next day arrives.)
2. At the close of each day t we compute a z-score of the fly using only data up
   to and including day t, and decide the position we hold overnight.
3. That position earns the fly's move from close t to close t+1.
4. Every change in holdings (entry, exit, or a re-weighting at a refit date)
   pays a transaction cost.

So nothing that happens after day t can influence the position held after day t.
tests/test_backtest.py checks this directly by truncating the data.

Signal: if the fly is more than `entry` standard deviations above its trailing
mean, it is "cheap" (belly yield too high versus the wings), so we receive it
(position -1, profits if F falls). If it is more than `entry` below, we pay it
(position +1). We close when the z-score crosses back through `exit`.

P&L is in bp per $1 of belly DV01. Multiply by the DV01 you would run
(say $10,000 per bp) to get dollars.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .fly import LEGS, fly_level, pca_neutral_weights
from .pca import pca


@dataclass(frozen=True)
class Params:
    # These defaults were fixed before the strategy was run on real data.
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
    """Run the walk-forward backtest.

    yields_bp:  daily yields in bp, must contain the fly legs and the PCA tenors.
    Returns one row per trading day from the first refit onwards with the weights
    in force, the fly level, z-score, position, and gross / cost / net P&L (bp).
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
        # Fly history with *these* weights, far enough back to fill the z-score window.
        hist = y.iloc[loc + 1 - params.z_window: stop]
        f = fly_level(hist, a, b, legs)
        z = (f - f.rolling(params.z_window).mean()) / f.rolling(params.z_window).std()
        seg = pd.DataFrame({"a": a, "b": b, "fly": f, "z": z}).iloc[params.z_window - 1:]
        pieces.append(seg)  # days r .. (next refit - 1), decided with weights fixed at r

    df = pd.concat(pieces)

    # Position decided at each close, sequentially (state depends on yesterday's position).
    pos, positions = 0, []
    for z in df["z"].to_numpy():
        pos = _next_position(pos, z, params.entry, params.exit)
        positions.append(pos)
    df["position"] = positions

    # Holdings per leg, in DV01 units, with the sign convention P&L = holding * change in yield.
    short, belly, long_ = legs
    hold = pd.DataFrame({
        short: -df["position"] * df["a"],
        belly: df["position"],
        long_: -df["position"] * df["b"],
    })
    # Gross P&L on day t comes from the holdings chosen at close t-1.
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


def params_dict(p: Params) -> dict:
    return asdict(p)
