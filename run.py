"""Run the full study: PCA of the curve, the fly backtest, and the robustness checks.

    python run.py data/fredgraph.csv

Writes tables to results/ and charts to results/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from curve_rv.backtest import Params, metrics, run
from curve_rv.data import PCA_TENORS, curve_panel, load_fred
from curve_rv.fly import LEGS, fly_exposures, fly_level, half_life, pca_neutral_weights  # noqa: F401
from curve_rv.pca import pca, rolling_pca

OUT = Path("results")
DEV_END = "2014-12-31"      # parameters were never tuned on anything after this date
START = "1990-01-01"

EPISODES = {
    "1994 bond sell-off": ("1994-02-01", "1994-12-31"),
    "2008 financial crisis": ("2008-09-01", "2009-03-31"),
    "2013 taper tantrum": ("2013-05-01", "2013-09-30"),
    "2020 Covid shock": ("2020-02-15", "2020-06-30"),
    "2022 hiking cycle": ("2022-03-01", "2023-07-31"),
}


def split_metrics(bt: pd.DataFrame) -> dict:
    periods = {
        "development (to 2014)": bt.loc[:DEV_END],
        "holdout (2015 on)": bt.loc[pd.Timestamp(DEV_END) + pd.Timedelta(days=1):],
        "full": bt,
    }
    return {k: metrics(v["pnl"], v["position"]) for k, v in periods.items()}


def exposure_regression(y: pd.DataFrame, bt: pd.DataFrame) -> dict:
    """Regress the fly's daily move (with the weights in force) on curve level and slope moves.
    A clean curvature trade should show betas near zero and a low R^2."""
    dy = y.diff().loc[bt.index]
    short, belly, long_ = LEGS
    a, b = bt["a"].shift(1), bt["b"].shift(1)
    d_fly = dy[belly] - a * dy[short] - b * dy[long_]
    d_level = dy[list(PCA_TENORS)].mean(axis=1)
    d_slope = dy["10Y"] - dy["2Y"]
    df = pd.concat({"fly": d_fly, "level": d_level, "slope": d_slope}, axis=1).dropna()
    X = np.column_stack([np.ones(len(df)), df["level"], df["slope"]])
    coef, *_ = np.linalg.lstsq(X, df["fly"].to_numpy(), rcond=None)
    resid = df["fly"].to_numpy() - X @ coef
    r2 = 1 - resid.var() / df["fly"].var(ddof=0)
    return {"beta_level": coef[1], "beta_slope": coef[2], "r2": r2,
            "fly_daily_vol_bp": df["fly"].std()}


def main(csv_paths: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    raw = load_fred(csv_paths)
    y = curve_panel(raw, PCA_TENORS, start=START)
    dy = y.diff().dropna()
    summary: dict = {"data": {"first_day": str(y.index[0].date()), "last_day": str(y.index[-1].date()),
                              "days": len(y), "tenors": list(PCA_TENORS)}}

    # 1. Full-sample PCA ---------------------------------------------------------------
    full = pca(dy)
    full.loadings.to_csv(OUT / "pca_loadings_full_sample.csv")
    a_full, b_full = pca_neutral_weights(full.loadings)
    summary["pca_full_sample"] = {
        "explained_share": full.explained.round(4).to_dict(),
        "daily_vol_bp": np.sqrt(full.eigenvalues).round(2).to_dict(),
        "fly_weights": {"a_2Y": round(a_full, 3), "b_10Y": round(b_full, 3)},
        "fly_exposure_pca_weights": fly_exposures(full.loadings, a_full, b_full).round(4).to_dict(),
        "fly_exposure_5050": fly_exposures(full.loadings, 0.5, 0.5).round(4).to_dict(),
    }

    # PCA by regime: does the factor structure hold up?
    regimes = {
        "1990-2007": ("1990-01-01", "2007-12-31"),
        "2009-2015 (near-zero rates)": ("2009-01-01", "2015-11-30"),
        "2016-2021": ("2016-01-01", "2021-12-31"),
        "2022 onwards": ("2022-01-01", None),
    }
    reg_rows = {}
    for name, (s, e) in regimes.items():
        r = pca(dy.loc[s:e])
        a_r, b_r = pca_neutral_weights(r.loadings)
        reg_rows[name] = {**{f"{k}_share": v for k, v in r.explained.items()},
                          "a_2Y": a_r, "b_10Y": b_r,
                          **{f"PC1_{t}": r.loadings.loc[t, "PC1"] for t in PCA_TENORS}}
    reg = pd.DataFrame(reg_rows).T
    reg.to_csv(OUT / "pca_by_regime.csv")
    summary["pca_by_regime"] = reg.round(3).to_dict(orient="index")

    # Rolling 3-year PCA, monthly
    month_starts = dy.index[(dy.index.to_period("M") != pd.Series(dy.index.to_period("M")).shift(1).to_numpy())]
    roll = rolling_pca(dy, 756, month_starts)
    ab = [pca_neutral_weights(pd.DataFrame(
        {pc: [roll.loc[d, f"{pc}_{t}"] for t in PCA_TENORS] for pc in ("PC1", "PC2", "PC3")},
        index=list(PCA_TENORS))) for d in roll.index]
    roll["a_2Y"], roll["b_10Y"] = zip(*ab)
    # How fast does the PCA fly mean-revert in each trailing 3-year window?
    hl = []
    for d, (a_, b_) in zip(roll.index, ab):
        loc = y.index.get_loc(d)
        hl.append(half_life(fly_level(y.iloc[loc + 1 - 756: loc + 1], a_, b_)))
    roll["fly_half_life_days"] = hl
    roll.to_csv(OUT / "rolling_pca.csv")

    hl_s = roll["fly_half_life_days"]
    summary["fly_half_life_rolling"] = {
        name: {"median_days": round(float(part.median())),
               "share_of_months_above_z_window": round(float((part > Params().z_window).mean()), 2)}
        for name, part in {"development (to 2014)": hl_s.loc[:DEV_END],
                           "holdout (2015 on)": hl_s.loc["2015":],
                           "2015-2019": hl_s.loc["2015":"2019"],
                           "2020-2024": hl_s.loc["2020":"2024"],
                           "2025 on": hl_s.loc["2025":]}.items()}

    # 2. Backtests with the pre-committed parameters ---------------------------------------
    base = Params()
    bts = {"PCA-weighted fly": run(y, base, PCA_TENORS),
           "50/50 fly": run(y, Params(weighting="5050"), PCA_TENORS)}
    for name, bt in bts.items():
        bt.to_csv(OUT / f"backtest_{'pca' if 'PCA' in name else '5050'}.csv")
    summary["params"] = base.__dict__
    summary["performance"] = {n: split_metrics(bt) for n, bt in bts.items()}

    # 3. Is the PCA fly really neutral to level and slope, out of sample? ----------------
    summary["exposure"] = {}
    for n, bt in bts.items():
        summary["exposure"][n] = {
            "development (to 2014)": exposure_regression(y, bt.loc[:DEV_END]),
            "holdout (2015 on)": exposure_regression(y, bt.loc[pd.Timestamp(DEV_END) + pd.Timedelta(days=1):]),
        }

    # 4. Where does it make and lose money? ------------------------------------------------
    yearly = pd.DataFrame({n: bt["pnl"].groupby(bt.index.year).sum() for n, bt in bts.items()})
    yearly.to_csv(OUT / "pnl_by_year.csv")
    episodes = {}
    for ep, (s, e) in EPISODES.items():
        episodes[ep] = {n: bt.loc[s:e, "pnl"].sum() for n, bt in bts.items()}
    summary["episodes_pnl_bp"] = episodes

    # 5. Sensitivity: costs, and parameters on the development period only ------------------
    cost_rows = {}
    for c in (0.0, 0.25, 0.5, 1.0):
        bt = run(y, Params(cost_bp=c), PCA_TENORS)
        m = split_metrics(bt)
        cost_rows[c] = {"dev_sharpe": m["development (to 2014)"]["sharpe"],
                        "holdout_sharpe": m["holdout (2015 on)"]["sharpe"],
                        "full_ann_pnl_bp": m["full"]["ann_pnl_bp"]}
    summary["cost_sensitivity"] = cost_rows

    grid_dev, grid_hold = {}, {}
    for zw in (63, 126, 252):
        for ent in (0.5, 1.0, 1.5, 2.0):
            bt = run(y, Params(z_window=zw, entry=ent), PCA_TENORS)
            m = split_metrics(bt)
            grid_dev[(zw, ent)] = m["development (to 2014)"]["sharpe"]
            grid_hold[(zw, ent)] = m["holdout (2015 on)"]["sharpe"]
    gd = pd.Series(grid_dev).unstack()
    gh = pd.Series(grid_hold).unstack()
    gd.index.name = gh.index.name = "z_window"
    gd.to_csv(OUT / "grid_sharpe_development.csv")
    gh.to_csv(OUT / "grid_sharpe_holdout.csv")
    summary["grid_sharpe_development"] = {str(k): v for k, v in gd.round(2).stack().to_dict().items()}
    summary["grid_sharpe_holdout"] = {str(k): v for k, v in gh.round(2).stack().to_dict().items()}

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    from charts import make_all  # imported here so the numbers can be produced without matplotlib
    make_all(y, full, roll, bts, gd, DEV_END)
    print(json.dumps(summary, indent=2, default=lambda o: round(float(o), 3) if isinstance(o, (np.floating, np.integer)) else str(o)))


if __name__ == "__main__":
    main(sys.argv[1:] or ["data/fredgraph.csv"])
