# When does a Treasury butterfly mean-revert?

A PCA study of the US Treasury curve from 1990 to 2026, and a walk-forward test
of a mean-reversion trade on the 2s5s10s butterfly. Side project, September 2026.

## Why I did this

I did this to feed a growing interest in economics and markets, and a short
study seemed like a good way to learn more about both. I wanted to focus on the
economics and on planning the study and its logic, so I built it together with
an AI coding assistant (Claude), which sped up the process a lot. I set the
direction and worked through each part with it, from the method to the code and
the results, until I could explain all of it.

## What I found

- Three factors explain almost all of the curve's daily moves. PCA on daily
  yield changes (1Y-10Y) gives level 89.6%, slope 7.0% and curvature 1.9% of
  the variance.
- The textbook 50/50 fly is partly a directional bet. Level and slope moves
  explain about 24% of its daily variance. Weighting the fly with PCA (hedge
  ratios solved so it has no level or slope exposure) brings that down to about
  1%, and it stays there out of sample.
- The hedge ratios aren't constant. While the Fed held rates near zero
  (2009-2015) the 2Y barely moved, and the DV01 needed on the 2Y wing went from
  about 0.45 to above 1.0 per $1 of 5Y.
- Mean reversion worked, then stopped. With the parameters fixed before looking
  at the holdout, the trade made a Sharpe of 0.62 after costs from 1993 to 2014
  (19 of 22 years positive) and -0.39 from 2015 on. Every parameter combination
  I tried was positive before 2015 and negative after, so it isn't one lucky
  setting.
- The likely reason is that the fly stopped snapping back. The median half-life
  of fly deviations went from about 22 trading days before 2015 to about 75
  after, and in roughly half the months from 2020 to 2024 it was longer than the
  126-day signal window. In 2025-2026 it's back near 23 days, which is too little
  data to say whether the edge has returned.

![PCA loadings](results/figures/1_pca_loadings.png)

## Method

### Data

Daily constant-maturity Treasury yields (DGS1, DGS2, DGS3, DGS5, DGS7, DGS10)
from 2 Jan 1990 to 24 Sep 2026, in basis points. Source is the U.S. Department
of the Treasury, via FRED (Federal Reserve Bank of St. Louis). I left the 20Y and
30Y out of the PCA because the 30Y wasn't issued between 2002 and 2006.

### PCA

Covariance PCA on daily yield changes rather than levels, since levels trend for
decades and their covariance mostly picks up that trend. Signs are fixed so that
PC1 > 0 means yields rose, PC2 > 0 means the curve steepened and PC3 > 0 means
the belly rose against the wings.

### The fly

F = y5 - a·y2 - b·y10, in bp. With $1 of DV01 on the 5Y, a 1bp move in F is $1
of P&L. The PCA weights come from two linear equations that set the fly's
exposure to PC1 and PC2 to zero.

```
e1(5Y) - a·e1(2Y) - b·e1(10Y) = 0
e2(5Y) - a·e2(2Y) - b·e2(10Y) = 0
```

Over the full sample this gives a = 0.44 and b = 0.68.

### Strategy

- On the first trading day of each month, re-estimate a and b from the trailing
  756 days (about 3 years).
- Each day, compute the fly's z-score against its trailing 126-day mean and
  standard deviation.
- If z > 1, receive the fly (long the 5Y, short the wings), betting it falls
  back. If z < -1, pay it. Close when z crosses back through 0.
- Positions are decided at the close of day t and earn the move from t to t+1.
- Every change in holdings, including re-weighting at a refit, costs 0.25bp of
  yield per unit of DV01 traded on each leg.

### Holdout

All parameters were fixed in code before the strategy was run on real data. The
data is split into a development period (1993-2014, since the first 3 years go
into estimating the weights) and a holdout from 2015 on. `tests/test_backtest.py`
checks that positions up to any date are the same whether later data is there,
missing or scrambled.

## Results

### Performance after 0.25bp per leg costs

| | Period | Sharpe | P&L (bp/yr) | Vol (bp/yr) | Max drawdown (bp) | Trades/yr |
|---|---|---|---|---|---|---|
| PCA fly | 1993-2014 | 0.62 | 12.4 | 19.9 | -30 | 7.0 |
| PCA fly | 2015-2026 | -0.39 | -7.3 | 18.5 | -112 | 3.3 |
| 50/50 fly | 1993-2014 | 0.21 | 4.7 | 22.9 | -58 | 5.3 |
| 50/50 fly | 2015-2026 | 0.22 | 3.9 | 17.7 | -43 | 5.4 |

P&L is in bp per $1 of belly DV01, so at $10,000 DV01, 12.4bp a year is $124,000.

The 50/50 fly held up better after 2015, but about a quarter of its daily moves
come from level and slope, so part of its P&L is the directional exposure the
PCA fly hedges out on purpose. In the 2022 hiking cycle, for example, it made
10.5bp while the PCA fly lost 32bp.

![Cumulative P&L](results/figures/3_cumulative_pnl.png)

### Is the PCA fly really neutral?

Out of sample, with the weights in force each day, I regressed the fly's daily
move on the curve's level move (average of the six tenors) and slope move (10Y
minus 2Y).

| | Period | Level beta | Slope beta | R² |
|---|---|---|---|---|
| PCA fly | 1993-2014 | 0.01 | -0.02 | 0.4% |
| PCA fly | 2015-2026 | -0.03 | -0.01 | 1.2% |
| 50/50 fly | 1993-2014 | 0.13 | 0.09 | 24.5% |
| 50/50 fly | 2015-2026 | 0.12 | 0.08 | 23.2% |

![Hedge ratios](results/figures/2_hedge_ratios.png)

### Sensitivity

Sharpe by z-score lookback (rows) and entry threshold (columns), development
period first, then the holdout.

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

Costs matter a lot at this trade frequency.

| Cost per leg | 0bp | 0.25bp | 0.5bp | 1bp |
|---|---|---|---|---|
| Sharpe 1993-2014 | 0.98 | 0.62 | 0.24 | -0.51 |
| Sharpe 2015-2026 | -0.20 | -0.39 | -0.59 | -0.98 |

### Why it stopped working

The trade assumes that when the fly moves away from its recent average, it comes
back within a few weeks. The chart below estimates how fast that actually
happened, using an AR(1) fit on the trailing 3 years of the fly.

| | Median half-life (trading days) | Months with half-life above 126 days |
|---|---|---|
| 1993-2014 | 22 | 4% |
| 2015-2019 | 82 | 7% |
| 2020-2024 | 100 | 48% |
| 2025-2026 | 23 | 0% |

When deviations take months to decay, a signal built on a 126-day window keeps
fading moves that keep going. I added this diagnostic after seeing the holdout
result, so it explains the result but isn't a tested trading rule.

![Half-life](results/figures/4_half_life.png)

## Limitations

- CMT yields aren't tradeable prices. They're interpolated from on-the-run
  bonds, and a real fly would trade specific bonds or swaps with their own basis
  to this curve.
- No carry, roll-down or financing. Over a holding period of weeks, a fly's
  carry can be as big as the mean-reversion signal.
- Fixed DV01 sizing, so calm and volatile periods get the same position size.
- 0.25bp per leg is an assumption. It's reasonable for on-the-run Treasuries in
  normal markets and optimistic in stressed ones.
- AR(1) half-lives on 3-year windows are biased and noisy, so treat that table
  as indicative.
- One curve and one fly. Nothing here has been tested on other markets.

## Next steps

- Test a regime filter (only trade when the measured half-life is short) on data
  it hasn't seen, such as other flies (5s10s30s from 2006) and other curves
  (Bunds, Gilts, swaps). Tuning it on this holdout would just be overfitting.
- Add carry and roll-down, and size positions by the fly's volatility.
- Tie the z-score window to the estimated half-life instead of fixing it at 126
  days.

## Running it

The data is in `data/fredgraph.csv`, downloaded from FRED in September 2026. To
refresh it, download
[this CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10,DGS20,DGS30)
and overwrite that file.

```bash
pip install -r requirements.txt
python run.py          # writes the tables and charts to results/
python -m pytest -q
```

| File | What it does |
|---|---|
| `curve_rv/data.py` | Reads the FRED CSV, converts to bp, picks the tenors |
| `curve_rv/pca.py` | PCA on daily changes, sign conventions, rolling PCA |
| `curve_rv/fly.py` | PCA-neutral weights, fly level, exposures, half-life |
| `curve_rv/backtest.py` | Walk-forward signal, positions, costs, metrics |
| `run.py` | Runs the whole study and writes `results/` |
| `charts.py` | The four charts above |
| `tests/test_backtest.py` | No-look-ahead, sign convention and neutrality tests |
