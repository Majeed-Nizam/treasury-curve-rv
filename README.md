# When does a Treasury butterfly mean-revert?

A PCA study of the US Treasury curve (1990-2026), and a walk-forward test of a
mean-reversion trade on the 2s5s10s butterfly.

## Summary

- **Three factors explain almost all curve moves.** PCA on daily yield changes
  (1Y-10Y) gives level 89.6%, slope 7.0% and curvature 1.9% of variance.
- **The textbook 50/50 fly is partly a hidden directional bet.** About 24% of its
  daily variance is explained by level and slope moves. A PCA-weighted fly (hedge
  ratios solved so it has zero level and slope exposure) cuts that to about 1%,
  and it stays near 1% out of sample.
- **The hedge ratios are not constant.** When the Fed held rates near zero
  (2009-2015), the 2Y barely moved, and the DV01 needed on the 2Y wing rose from
  about 0.45 to above 1.0 per $1 of 5Y.
- **Mean reversion worked, then stopped.** With parameters fixed before the
  holdout, the strategy earned a Sharpe of 0.62 after costs from 1993 to 2014
  (19 of 22 years positive) and -0.39 from 2015 on. Every parameter combination
  tested was positive before 2015 and negative after, so this is not a case of
  one lucky setting.
- **The likely reason is that the fly stopped snapping back.** The median
  half-life of fly deviations was about 22 trading days before 2015 and about 75
  after, and it was longer than the 126-day signal window in about half of the
  months from 2020 to 2024. In 2025-2026 it is back near 23 days. That is too
  little data to say whether the edge has returned.

![PCA loadings](results/figures/1_pca_loadings.png)

## Method

**Data.** Daily constant-maturity Treasury yields (DGS1, DGS2, DGS3, DGS5, DGS7,
DGS10), 2 Jan 1990 to 24 Sep 2026, converted to basis points. Source: U.S.
Department of the Treasury, retrieved from FRED, Federal Reserve Bank of St. Louis.
20Y and 30Y are excluded from the PCA because the 30Y was not issued between
2002 and 2006.

**PCA.** Covariance-matrix PCA on daily yield *changes*, since yield levels
trend for decades and their covariance mostly reflects that trend. Eigenvector
signs are fixed so that PC1 > 0 means yields rose, PC2 > 0 means the curve
steepened and PC3 > 0 means the belly rose against the wings.

**The fly.** F = y5 - a·y2 - b·y10, in bp. With $1 of DV01 on the 5Y, a 1bp move
in F is $1 of P&L. The PCA weights solve two linear equations so that the fly
has zero exposure to PC1 and PC2:

```
e1(5Y) - a·e1(2Y) - b·e1(10Y) = 0
e2(5Y) - a·e2(2Y) - b·e2(10Y) = 0
```

Over the full sample this gives a = 0.44 and b = 0.68.

**Strategy.**
- On the first trading day of each month, re-estimate a and b from the trailing
  756 days (about 3 years) of data.
- Each day, compute the fly's z-score against its trailing 126-day mean and
  standard deviation.
- If z > 1, receive the fly (long the 5Y, short the wings), betting it falls
  back. If z < -1, pay it. Close when z crosses back through 0.
- Positions are decided at the close of day t and earn the move from t to t+1.
- Every change in holdings, including re-weighting at a refit, pays 0.25bp of
  yield per unit of DV01 traded on each leg.

**Out-of-sample discipline.** All parameters were fixed in code before the
strategy was run on real data. The data is split into a development period
(1993-2014; the first 3 years are needed to estimate the weights) and a holdout
(2015 onwards). `tests/test_backtest.py` checks that positions up to any date are
identical whether later data is present, absent or scrambled.

## Results

### Performance (after 0.25bp per leg costs)

| | Period | Sharpe | P&L (bp/yr) | Vol (bp/yr) | Max drawdown (bp) | Trades/yr |
|---|---|---|---|---|---|---|
| PCA fly | 1993-2014 | **0.62** | 12.4 | 19.9 | -30 | 7.0 |
| PCA fly | 2015-2026 | **-0.39** | -7.3 | 18.5 | -112 | 3.3 |
| 50/50 fly | 1993-2014 | 0.21 | 4.7 | 22.9 | -58 | 5.3 |
| 50/50 fly | 2015-2026 | 0.22 | 3.9 | 17.7 | -43 | 5.4 |

P&L is in bp per $1 of belly DV01. At $10,000 DV01, 12.4bp a year is $124,000.

The 50/50 fly held up better after 2015, but about a quarter of its daily moves
come from level and slope, so its P&L is partly directional exposure that the
PCA fly deliberately hedges out. For example, it made money in the 2022 hiking
cycle (+10.5bp) while the PCA fly lost 32bp.

![Cumulative P&L](results/figures/3_cumulative_pnl.png)

### Is the PCA fly really neutral? (out of sample, weights in force each day)

Regression of the fly's daily move on the curve's level move (average of the six
tenors) and slope move (10Y minus 2Y):

| | Period | Level beta | Slope beta | R² |
|---|---|---|---|---|
| PCA fly | 1993-2014 | 0.01 | -0.02 | 0.4% |
| PCA fly | 2015-2026 | -0.03 | -0.01 | 1.2% |
| 50/50 fly | 1993-2014 | 0.13 | 0.09 | 24.5% |
| 50/50 fly | 2015-2026 | 0.12 | 0.08 | 23.2% |

![Hedge ratios](results/figures/2_hedge_ratios.png)

### Sensitivity

Sharpe by z-score lookback (rows) and entry threshold (columns). The first
table is the development period and the second is the holdout.

| Lookback | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| 63 days | 0.52 | 0.66 | 0.54 | 0.61 |
| 126 days | 0.56 | 0.62 | 0.62 | 0.70 |
| 252 days | 0.59 | 0.50 | 0.53 | 0.56 |

| Lookback | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| 63 days | -0.29 | -0.22 | -0.29 | -0.29 |
| 126 days | -0.40 | -0.39 | -0.34 | -0.34 |
| 252 days | -0.18 | -0.32 | -0.42 | -0.38 |

Transaction costs matter a lot at this trade frequency:

| Cost per leg | 0bp | 0.25bp | 0.5bp | 1bp |
|---|---|---|---|---|
| Sharpe 1993-2014 | 0.98 | 0.62 | 0.24 | -0.51 |
| Sharpe 2015-2026 | -0.20 | -0.39 | -0.59 | -0.98 |

### Why it stopped working

The strategy assumes that when the fly moves away from its recent average, it
comes back within a few weeks. The chart below estimates how fast that happened,
using an AR(1) fit on the trailing 3 years of the fly.

| | Median half-life (trading days) | Months with half-life above 126 days |
|---|---|---|
| 1993-2014 | 22 | 4% |
| 2015-2019 | 82 | 7% |
| 2020-2024 | 100 | 48% |
| 2025-2026 | 23 | 0% |

When deviations take months to decay, a signal built on a 126-day window keeps
fading moves that keep going. This diagnostic was added *after* seeing the
holdout result, so it explains the result but is not a tested trading rule.

![Half-life](results/figures/4_half_life.png)

## Limitations

- **CMT yields are not tradeable prices.** They are interpolated from on-the-run
  securities. A real fly would trade specific bonds or swaps, with their own
  basis to this curve.
- **No carry, roll-down or financing.** A butterfly has a carry profile that can
  be as large as the mean-reversion signal over a holding period of weeks.
- **Fixed DV01 sizing.** Positions are not scaled by volatility, so calm and
  turbulent periods get the same size.
- **Costs are an assumption.** 0.25bp per leg is reasonable for on-the-run
  Treasuries in normal markets and optimistic in stressed ones.
- **Half-life estimates are noisy.** AR(1) half-lives on 3-year windows are
  biased and imprecise, so the table above is indicative.
- **One curve, one fly.** Nothing here has been tested on other markets.

## Next steps

- Test a regime filter (trade only when the measured half-life is short) on
  data it has not seen: other flies (5s10s30s from 2006) and other curves
  (Bunds, Gilts, swaps). Tuning it on this holdout would be overfitting.
- Add carry and roll-down, and size positions by the fly's volatility.
- Replace the fixed 126-day window with one tied to the estimated half-life.

## Run it

```bash
pip install -r requirements.txt
# Download the data from FRED (one CSV with all tenors):
# https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10,DGS20,DGS30
# and save it as data/fredgraph.csv
python run.py data/fredgraph.csv
python -m pytest -q
```

| File | What it does |
|---|---|
| `curve_rv/data.py` | Reads the FRED CSV, converts to bp, selects tenors |
| `curve_rv/pca.py` | PCA on daily changes, sign conventions, rolling PCA |
| `curve_rv/fly.py` | PCA-neutral weights, fly level, exposures, half-life |
| `curve_rv/backtest.py` | Walk-forward signal, positions, costs, metrics |
| `run.py` | Runs the whole study and writes `results/` |
| `charts.py` | The four charts above |
| `tests/test_backtest.py` | No-look-ahead, sign convention and neutrality tests |
