# Cross Asset Regime Features for a 10AM QQQ Trading Model

FTEC Assignment 3: ML Model Design for Algorithmic Trading
Ticker: QQQ (Invesco QQQ Trust, tracks the Nasdaq 100)
Decision time: 10:00 AM CST, using 5 minute bars
Trade horizon: 10:00 AM entry to 3:00 PM CST market close, same day

## 1. Model Overview

This model decides once per day, at 10:00 AM CST, whether to buy, sell short, or
stay in cash on QQQ for the rest of the trading session. The decision uses five
features that are all fully observable by 10:00 AM: two are built from the
8:30 to 10:00 AM opening window, one is a pure volume/liquidity measure, one is
a classic technical oscillator, and one is a cross asset market regime signal
built from the VIX. The five features intentionally use five different
analytical approaches (return/momentum, volatility, volume, technical
oscillator, cross asset regime) rather than five variations on moving averages.

## 2. Y Variable

**Plain English:** Y is the return QQQ earns from the moment of the 10:00 AM
trade decision to the 3:00 PM CST market close, on the same trading day. It is
the realized outcome the model is trying to predict, and it is the return an
investor would actually earn by buying (or shorting) at 10:00 AM and closing
the position at the end of the regular session.

**Formula, as of Feb 17th, 2026:**

Y_Feb17 = (Close_15:00CST,Feb17 - Price_10:00CST,Feb17) / Price_10:00CST,Feb17

Where:
- Price_10:00CST,Feb17 is the QQQ price recorded in the 5 minute bar timestamped
  10:00 AM CST on Feb 17, 2026 (the Open of the 10:00 to 10:05 bar).
- Close_15:00CST,Feb17 is the QQQ closing price of the final 5 minute bar of the
  regular session on Feb 17, 2026 (the Close of the 2:55 to 3:00 PM CST bar,
  which is the official 3:00 PM CST market close price).

## 3. The Five Features

### X1: Opening Range Return (momentum approach, uses the 8:30 to 10:00 window)

**Plain English:** The return QQQ has already earned from the 8:30 AM open to
the 10:00 AM decision moment. This captures the morning's directional
momentum immediately before the trade is placed.

**Formula, as of Feb 17th, 2026:**

X1_Feb17 = (Price_10:00CST,Feb17 - Price_8:30CST,Feb17) / Price_8:30CST,Feb17

Where Price_8:30CST,Feb17 is the QQQ price in the 5 minute bar timestamped
8:30 AM CST on Feb 17, 2026 (the market open print).

### X2: Opening Window Realized Volatility (volatility approach, uses the 8:30 to 10:00 window)

**Plain English:** How choppy or turbulent QQQ's price path was between 8:30
and 10:00 AM, measured as the sample standard deviation of the eighteen
consecutive 5 minute returns recorded in that window. A high value means a
jumpy, uncertain morning; a low value means a calm, orderly move. This is a
risk measure, not a directional signal, so it is methodologically distinct
from X1 even though both use the same time window.

**Formula, as of Feb 17th, 2026:**

Let P_0, P_1, ..., P_18 be the QQQ prices recorded at the Open of each 5
minute bar from 8:30 AM through 10:00 AM CST on Feb 17, 2026 (nineteen price
points, one every 5 minutes, with P_0 = Price_8:30CST,Feb17 and
P_18 = Price_10:00CST,Feb17). Define the eighteen 5 minute returns:

r_i = (P_i - P_(i-1)) / P_(i-1), for i = 1 to 18

X2_Feb17 = sample standard deviation of {r_1, r_2, ..., r_18}

### X3: Relative Morning Volume (liquidity approach, based on volume, not price)

**Plain English:** How much heavier or lighter trading activity was during
the 8:30 to 10:00 AM window today, compared to QQQ's own typical volume during
that same window over the last 10 trading days. A ratio above 1 signals
unusually high participation (news, institutional flow, index rebalancing);
a ratio below 1 signals a quiet morning. This feature uses volume data only
and contains no price information, making it methodologically independent of
X1, X2, X4, and X5.

**Formula, as of Feb 17th, 2026:**

Let V_(8:30-10:00,d) be the sum of the reported trading volume of the eighteen
5 minute bars between 8:30 AM and 10:00 AM CST (bars starting at 8:30, 8:35,
..., 9:55) on trading day d.

X3_Feb17 = V_(8:30-10:00,Feb17) / [(1/10) * sum for k=1 to 10 of V_(8:30-10:00, day -k)]

Where "day -k" denotes the k-th trading day before Feb 17, 2026.

### X4: 14 Period RSI at 10:00 AM (technical oscillator approach)

**Plain English:** The classic Wilder Relative Strength Index, computed on
the sequence of 5 minute prices ending at the 10:00 AM bar, using a 14 period
look back (the last 14 of the eighteen 5 minute price changes in the 8:30 to
10:00 AM window). RSI captures whether QQQ looks technically overbought
(values near 100) or oversold (values near 0) at the moment of the trade
decision, independent of the raw size of the recent move. This makes X4
distinct from X1 (which only measures total return) even though both draw on
the same underlying price series.

**Formula, as of Feb 17th, 2026:**

Using the same price sequence P_0, ..., P_18 defined for X2, take the last 14
five minute price changes ending at the 10:00 AM bar:

Delta_j = P_j - P_(j-1), for j = 5 to 18 (14 changes)

AvgGain = average of the positive Delta_j values (treating any non positive
Delta_j as 0) across those 14 changes

AvgLoss = average of the absolute value of the negative Delta_j values
(treating any non negative Delta_j as 0) across those 14 changes

RS_Feb17 = AvgGain / AvgLoss

X4_Feb17 = 100 - 100 / (1 + RS_Feb17)

(If AvgLoss is 0, X4_Feb17 = 100. If AvgGain is 0, X4_Feb17 = 0.)

### X5: VIX Regime Z-Score at 10:00 AM (cross asset, innovative approach)

**Plain English:** How stretched the overall market's fear gauge, the CBOE
Volatility Index (VIX), is right now relative to its own recent normal
level, measured at the same 10:00 AM moment on each day. This tells the
model whether today's macro backdrop is unusually calm or unusually fearful
compared to the last 20 trading days. It is the only feature that looks
outside QQQ itself, giving the model a market wide regime signal that pure
price and volume features derived from QQQ cannot capture on their own.

**Formula, as of Feb 17th, 2026:**

Let VIX_10:00,d be the VIX index level recorded at the 10:00 AM CST bar on
trading day d.

mean_VIX = (1/20) * sum for k=1 to 20 of VIX_10:00, day -k

std_VIX = sample standard deviation of {VIX_10:00, day -k : k = 1 to 20}

X5_Feb17 = (VIX_10:00,Feb17 - mean_VIX) / std_VIX

Where "day -k" denotes the k-th trading day before Feb 17, 2026.

## 4. Feature Rules Check

- At least one feature uses the 8:30 to 10:00 AM window: X1, X2, and X4 all
  use it (X1 and X2 directly on price, X4 on the same price series but as a
  bounded oscillator rather than a raw return).
- Different approaches: X1 is a momentum/return measure, X2 is a volatility
  measure, X3 is a pure volume/liquidity measure with no price content, X4 is
  a bounded technical oscillator, and X5 is a cross asset macro regime
  z-score. No two features are simple variants of the same idea (there is,
  for example, no moving average feature repeated five times).
- Innovation: X5 (VIX regime z-score sampled at the exact decision time) and
  X3 (volume compared against its own 10 day seasonal baseline for the same
  clock window, rather than a flat daily average) are both deliberately
  different from the moving-average and trend-slope style features shown in
  the class example.

## 5. Y-hat (Model Output)

**Plain English:** Y-hat is the model's predicted value for Y: the machine
learning model's forecast, made at 10:00 AM CST, of the return QQQ will earn
between the 10:00 AM entry and the 3:00 PM CST close that same day. It is
produced by feeding the five features (X1 through X5), all observed as of
10:00 AM, into a regression model that has been fitted on historical
(X1, X2, X3, X4, X5, Y) observations from prior trading days. In this project
the model is a linear regression fitted on standardized features, but the
same five features could equally be used to train a gradient boosted tree
model or another regressor; the feature definitions do not depend on which
learner is used.

## 6. Trading Strategy

At 10:00 AM CST each trading day:

1. Compute X1 through X5 using that day's real time data.
2. Feed the five features into the trained model to obtain Y-hat.
3. If Y-hat is greater than +0.15%, buy QQQ at the 10:00 AM price and hold
   the position until the 3:00 PM CST close, then sell.
4. If Y-hat is less than -0.15%, sell QQQ short at the 10:00 AM price and
   cover the position at the 3:00 PM CST close.
5. If Y-hat is between -0.15% and +0.15%, take no position for the day. The
   predicted edge is judged too small relative to trading costs and noise to
   justify a trade.
6. Risk overlay: position size is reduced on mornings where X2 (opening
   window realized volatility) is unusually high, so that trades taken on
   turbulent mornings use a smaller position while trades taken on calm
   mornings use a full position. This keeps the expected dollar risk of each
   trade more consistent across different market conditions.

This is intentionally the same style of rule used in the class example
(a fixed percentage threshold on Y-hat), extended with a volatility based
sizing overlay because X2 is one of the five features already being computed
every morning.

## 7. Data Availability Constraint (read this section carefully)

The assignment requires every formula above to be defined, and demonstrated,
"as of Feb 17th, 2026." This report and the accompanying Python script were
produced in an environment where the current date is in mid to late August
2026, roughly six months after Feb 17, 2026.

Yahoo Finance's free intraday data feed (accessed in this project through the
`yfinance` Python library) only serves 5 minute bars for the trailing
approximately 60 calendar days. Feb 17, 2026 is far outside that window. This
was not assumed. It was tested directly by running:

```
yfinance.download("QQQ", start="2026-02-16", end="2026-02-19", interval="5m")
```

The request returned an empty dataframe, and Yahoo's own error message
stated explicitly: "5m data not available for startTime=..., endTime=...
The requested range must be within the last 60 days." That exact test and
its output are captured in `Cross_Asset_Regime_Features_for_a_10AM_QQQ_Trading_Model.py`
(the `check_feb17_2026_availability` function) and saved to
`outputs/feb17_availability_check.txt` every time the script runs.

**How this was handled honestly:**

- No price, volume, or VIX value for Feb 17, 2026 appears anywhere in this
  project. Every number labeled "Feb17" in Section 2 through Section 4 above
  is a symbolic placeholder inside a general formula, not an invented
  figure. The formulas are written so that, given the right data feed (a
  paid intraday vendor, or simply waiting until Feb 17, 2026 falls inside
  the 60 day free window), they would compute correctly on that exact date
  without any changes to the logic.
- Separately, the Python script fully implements and demonstrates every one
  of the five features, Y, and Y-hat using real 5 minute QQQ and VIX bars
  for the approximately 60 trading days that Yahoo Finance actually serves
  right now. Every date printed by the script and saved in the `outputs/`
  folder is a genuine calendar date with genuine market prices, never
  Feb 17, 2026.

## 8. What the Python Demonstration Actually Shows

Running `Cross_Asset_Regime_Features_for_a_10AM_QQQ_Trading_Model.py` performs
the following, entirely on real market data:

1. Runs the Feb 17, 2026 availability test described above and prints the
   real result.
2. Downloads real 5 minute QQQ and VIX bars for the trailing 60 days
   available at run time (in this run: QQQ and VIX bars from 2026-05-21 /
   2026-05-26 through 2026-08-17).
3. Builds a feature table of 39 complete real trading days (2026-06-23
   through 2026-08-17) once enough trailing history exists to compute the
   10 day volume baseline (X3) and the 20 day VIX baseline (X5).
4. Splits the 39 days chronologically into a 25 day training set and a 14
   day test set, standardizes the five features using train-only statistics,
   and fits a linear regression of Y on X1 through X5.
5. Generates Y-hat for every day, but only trades on the 14 test days, since
   those are the days the model never saw during fitting (a genuinely out of
   sample demonstration, not an in sample curve fit).
6. Applies the trading strategy rule from Section 6 to the test set Y-hat
   values and computes the resulting equity curve against a buy and hold
   benchmark.

**Results from this real data run** (all dates are real, none is Feb 17,
2026):

- Worked single day example, 2026-08-17: X1 = 0.000853, X2 = 0.000728,
  X3 = 0.6346, X4 (RSI) = 53.90, X5 (VIX z-score) = -1.0472, realized
  Y = -0.5078%, model Y-hat = -0.3042%.
- Out of sample fit quality on the 14 test days: mean absolute error of
  Y versus Y-hat = 0.0038 (0.38 percentage points), out of sample
  R-squared = 0.159.
- The strategy traded on 7 of the 14 test days (staying flat when Y-hat was
  inside the 0.15% dead zone) and ended the test window up 1.73% cumulative,
  versus -0.70% for a naive buy and hold of the same 10:00 AM to close window
  over the same days.
- Full daily output, including every feature value, Y, Y-hat, position, and
  equity curve point, is saved to `outputs/feature_table.csv`,
  `outputs/predictions_table.csv`, and `outputs/strategy_backtest.csv`.
  Chart images are saved to `outputs/equity_curve.png` and
  `outputs/feature_coefficients.png`.

**Important caveat on the backtest:** 39 total days and 14 out of sample days
is a small sample. The R-squared of 0.159 and the strategy outperforming buy
and hold over this particular 14 day window are illustrative of the pipeline
working correctly end to end, not a claim that this exact model is a proven,
production ready trading strategy. A real deployment would require a much
longer out of sample history, transaction cost modeling, and slippage
assumptions before any conclusion about live profitability could be drawn.
