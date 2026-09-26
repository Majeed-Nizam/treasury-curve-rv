"""Charts for the README. Light surface, thin marks, recessive grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path("results/figures")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#f0efec"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"   # categorical slots 1-3, fixed order

NEAR_ZERO = [("2008-12-16", "2015-12-16"), ("2020-03-16", "2022-03-16")]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.labelcolor": INK,
})


def _frame(title: str, subtitle: str, size=(8, 3.8)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(top=0.80, left=0.08, right=0.97, bottom=0.14)
    fig.text(0.08, 0.95, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.08, 0.885, subtitle, fontsize=9, color=INK_2, ha="left", va="top")
    return fig, ax


def _save(fig, name: str):
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def _shade_near_zero(ax, label_y=None):
    for s, e in NEAR_ZERO:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=BAND, zorder=0, lw=0)
    if label_y is not None:
        ax.text(pd.Timestamp("2009-03-01"), label_y, "policy rate near zero", color=MUTED,
                fontsize=8, va="bottom", ha="left")


def loadings(full) -> None:
    mats = np.array([1, 2, 3, 5, 7, 10])
    fig, ax = _frame("How the Treasury curve moves: three factors",
                     "PCA of daily yield changes, 1Y-10Y, 1990-2026. Loading = move at each tenor per unit of the factor.")
    names = {"PC1": "Level", "PC2": "Slope", "PC3": "Curvature"}
    for pc, col in zip(("PC1", "PC2", "PC3"), (S1, S2, S3)):
        ax.plot(mats, full.loadings[pc].to_numpy(), color=col, lw=1.8, marker="o", ms=4.5,
                label=f"{names[pc]} ({pc}, {full.explained[pc]:.1%} of variance)")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(mats, [f"{m}Y" for m in mats])
    ax.set_xlabel("Tenor")
    ax.set_ylabel("Loading")
    ax.legend(loc="lower right", fontsize=8.5)
    _save(fig, "1_pca_loadings.png")


def hedge_ratios(roll) -> None:
    fig, ax = _frame("The fly's hedge ratios move with the policy regime",
                     "PCA-neutral 2s5s10s weights, re-estimated monthly on the trailing 3 years (DV01 per $1 of 5Y DV01)")
    ax.plot(roll.index, roll["a_2Y"], color=S1, lw=1.6, label="2Y wing (a)")
    ax.plot(roll.index, roll["b_10Y"], color=S2, lw=1.6, label="10Y wing (b)")
    ax.set_ylim(0.2, max(1.0, roll[["a_2Y", "b_10Y"]].max().max() + 0.05))
    _shade_near_zero(ax, label_y=0.22)
    ax.set_ylabel("DV01 ratio")
    ax.legend(loc="lower right", fontsize=8.5, ncol=2)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, "2_hedge_ratios.png")


def cumulative_pnl(bts: dict, dev_end: str) -> None:
    fig, ax = _frame("Mean reversion on the 2s5s10s fly: worked until 2014, not since",
                     "Cumulative P&L after costs, bp per $1 of belly DV01. Parameters fixed on data up to 2014.")
    cols = {"PCA-weighted fly": S1, "50/50 fly": S2}
    for name, bt in bts.items():
        cum = bt["pnl"].cumsum()
        ax.plot(cum.index, cum, color=cols[name], lw=1.5, label=name)
        ax.text(cum.index[-1] + pd.Timedelta(days=60), cum.iloc[-1], f"{cum.iloc[-1]:.0f}",
                color=INK_2, fontsize=8, va="center")
    cut = pd.Timestamp(dev_end)
    ax.axvline(cut, color=MUTED, lw=0.8)
    top = ax.get_ylim()[1]
    ax.text(cut - pd.Timedelta(days=120), top, "development", color=MUTED, fontsize=8, ha="right", va="top")
    ax.text(cut + pd.Timedelta(days=120), top, "holdout", color=MUTED, fontsize=8, ha="left", va="top")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_ylabel("Cumulative P&L (bp)")
    ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0.0, 0.93))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(right=bts["PCA-weighted fly"].index[-1] + pd.Timedelta(days=500))
    _save(fig, "3_cumulative_pnl.png")


def half_life(roll, z_window: int = 126) -> None:
    fig, ax = _frame("Why it stopped working: the fly stopped snapping back as fast",
                     "Mean-reversion half-life of the PCA fly, trailing 3-year AR(1) estimate (log scale, clipped to 3-1,000 days)")
    hl = roll["fly_half_life_days"].clip(lower=3, upper=1000)
    ax.plot(hl.index, hl, color=S1, lw=1.6)
    ax.set_yscale("log")
    ax.set_ylim(2.5, 1300)
    ax.set_yticks([3, 10, 30, 100, 300, 1000], ["3", "10", "30", "100", "300", "1,000"])
    ax.axhline(z_window, color=INK_2, lw=0.9)
    ax.text(pd.Timestamp("2003-03-01"), z_window / 1.1, f"{z_window}-day lookback", color=INK_2,
            fontsize=8, va="top", ha="left")
    _shade_near_zero(ax)
    ax.set_ylabel("Half-life (trading days)")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, "4_half_life.png")


def make_all(y, full, roll, bts, grid_dev, dev_end) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    loadings(full)
    hedge_ratios(roll)
    cumulative_pnl(bts, dev_end)
    half_life(roll)
