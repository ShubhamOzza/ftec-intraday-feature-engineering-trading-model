<!-- My submitted report (23 February 2026), converted from Word to Markdown. The text is unchanged. -->

# SPY Algorithmic Trading Model
10:00 AM CST Decision Engine  |  5-Minute Bar Frequency
February 17, 2026  |  Instrument: SPY (S&P 500 ETF)

| Instrument | Bar Interval | Model Type | Decision Time |
|---|---|---|---|
| SPY | 5-Minute OHLCV | Logistic Regression | 10:00 AM CST |

Note: February 16, 2026 is Presidents' Day, so the market was closed. Any reference to the prior trading session's closing price uses Friday, February 13, 2026.

## Part 1: Y Variable and Features in Plain English

### Target Variable (Y)
Y is the 30-minute forward return on SPY, measured from 10:00 AM to 10:30 AM CST.
This is what the model is trained to predict. If price goes up over that window, Y is positive; if it goes down, Y is negative. The 30-minute horizon was chosen because it sits inside the most active part of the trading day, giving the model a meaningful directional move to target without venturing into mid-day low-volume drift.

### The Five Features

| # | Feature Name | Plain English Description |
|---|---|---|
| F1 | Opening Range Position | This tells us where the 10:00 AM price sits within the full high-low range of the morning session (8:30 to 10:00 AM). A reading of 1 means price is at the session high; 0 means it is at the session low. It gives the model a sense of whether buyers or sellers have been in control all morning, and how far price has traveled from the extremes. |
| F2 | EMA Trend Ratio | The ratio of a fast 5-period EMA to a slow 20-period EMA on 5-minute closes up to 9:55 AM. When the short EMA is above the long EMA the near-term trend is bullish, and when it is below the trend is bearish. This gives the model a smoothed view of the prevailing intraday direction without overreacting to individual bars. |
| F3 | Relative Volume Surge | Compares the total volume in the three bars just before 10:00 AM (9:45 to 9:55) to the average per-bar volume earlier in the session. A ratio above 1 means volume is picking up into the decision window, which usually means money is moving with conviction. A ratio below 1 means things are quiet. |
| F4 | Price Acceleration | Measures whether momentum is getting stronger or weaker. Specifically, it compares the last 10-minute return to the 10-minute return right before it. If the most recent window is more positive than the prior one, momentum is accelerating. If it is less positive or has flipped negative, momentum is slowing down or reversing. Think of it as the second derivative of price. |
| F5 * | Cumulative Volume-Weighted Price Pressure (CVWPP) | Innovative Feature: For each 5-minute bar, this feature measures how strongly the close landed toward the top or bottom of that bar's range, then scales that reading by how much volume traded. Summing across all morning bars gives a session-wide score for whether buyers or sellers were winning each individual candle, weighted by how much participation there was. This is a microstructure proxy for order flow imbalance built entirely from standard OHLCV data. |

* Full details on F5 are in Section 5.

## Part 2: Specific Formulas as of February 17, 2026

All formulas below use 5-minute bar data from February 17, 2026. Each bar is labeled by its open time, so the bar labeled 9:55 AM opens at 9:55 and closes at 10:00 AM CST. That close is what we treat as the 10:00 AM price for all calculations.

### Y: 30-Minute Forward Return
Y = [ C(10:30, Feb 17) - C(10:00, Feb 17) ] / C(10:00, Feb 17)  x  100
C(10:00) is the close of the 9:55 AM bar on February 17, 2026, which is the SPY price at exactly 10:00 AM CST. C(10:30) is the close of the 10:25 AM bar, the SPY price at 10:30 AM CST. Y is expressed as a percentage. A positive value means price rose; negative means it fell.

### F1: Opening Range Position
Uses all 18 five-minute bars from 8:30 AM through 9:55 AM on February 17, 2026.
F1 = [ C(9:55) - min(Low(8:30), Low(8:35), ..., Low(9:55)) ]
   / [ max(High(8:30), ..., High(9:55)) - min(Low(8:30), ..., Low(9:55)) ]

| Variable | What It Is | Date and Time |
|---|---|---|
| C(9:55) | Close of the 9:55 AM bar | Feb 17, 2026 at 10:00 AM CST |
| min(Low) | Lowest 5-min low across all 18 bars | 8:30 AM to 9:55 AM, Feb 17 |
| max(High) | Highest 5-min high across all 18 bars | 8:30 AM to 9:55 AM, Feb 17 |

The result is always between 0 and 1. A value of 0.85 means the 10:00 AM price closed in the top 15% of the morning's range.

### F2: EMA Trend Ratio
Both EMAs are calculated on 5-minute closing prices ending at the 9:55 AM bar. The smoothing factor used is alpha = 2 / (n + 1).
F2 = EMA(5, closes ending at 9:55 AM) / EMA(20, closes ending at 9:55 AM) - 1
EMA(5) uses the 5 most recent 5-min closes (9:15 to 9:55 AM). EMA(20) uses the 20 most recent closes (8:35 to 9:55 AM). A positive result means the fast average is above the slow one, pointing to a bullish short-term trend. A negative result means the opposite.

### F3: Relative Volume Surge
F3 = [ V(9:45) + V(9:50) + V(9:55) ]
   / [ (1/15) x sum of V(8:30) through V(9:40) ]
The numerator is the total volume in the three bars just before 10:00 AM. The denominator is the average volume per bar across the 15 earlier bars from 8:30 to 9:40 AM. A reading of 1.0 is completely average. Above 1 means volume is surging; below 1 means it is quieter than usual.

### F4: Price Acceleration
r_recent = [ C(9:55) - C(9:45) ] / C(9:45)     (last 10-minute return)
r_prior  = [ C(9:45) - C(9:35) ] / C(9:35)     (the 10-minute return before that)

F4 = r_recent - r_prior
All three prices come from 5-minute bars on February 17, 2026. If F4 is positive, price is picking up speed heading into 10:00 AM. If it is negative, momentum is fading or starting to reverse.

### F5: Cumulative Volume-Weighted Price Pressure  (Innovative Feature)
The idea: for each 5-minute bar, measure how close the bar's close was to its high relative to its range, then weight that by the bar's volume. Summing across all morning bars gives a single number that reflects whether buyers or sellers were consistently winning each candle on volume.

For each bar i from 8:30 AM to 9:55 AM on Feb 17:
  bp(i) = [ Close(i) - Low(i) ] / [ High(i) - Low(i) + 0.0001 ]
  pressure(i) = (2 x bp(i) - 1) x Volume(i)

F5 = sum[ pressure(i) ] / sum[ Volume(i) ]   for i = 8:30 to 9:55
bp(i) is how high within the bar the close landed (0 = closed at the low, 1 = closed at the high). The transformation 2 x bp - 1 rescales this to a range of -1 to +1, where 0 is completely neutral. Multiplying by volume means high-participation bars count for more. After normalizing by total volume, F5 gives a session-level score for directional order flow. The result sits between -1 and +1.

| F5 Value | What It Means | Signal Implication |
|---|---|---|
| Close to +1.0 | Buyers dominated nearly every bar, on heavy volume | Supports a BUY signal |
| Near 0.0 | Roughly balanced; no clear side winning | Likely falls in the no-trade zone |
| Close to -1.0 | Sellers dominated nearly every bar, on heavy volume | Supports a SHORT signal |

## Part 3: Y-Hat (Model Output) in Plain English

Once the model is trained, it produces a single output for any given 10:00 AM observation:

Y-hat = P( Y > 0 )   the predicted probability that SPY's 30-minute return from 10:00 to 10:30 AM CST will be positive

Formally, Y-hat is the output of a logistic regression fitted on historical values of the five features:
Y-hat = 1 / [ 1 + exp( -(b0 + b1*F1 + b2*F2 + b3*F3 + b4*F4 + b5*F5) ) ]
The beta coefficients are estimated from past data using maximum likelihood. Because the sigmoid squashes everything to a range of 0 to 1, Y-hat is a proper probability rather than an unbounded score, which makes it easy to interpret and to build threshold-based trading rules on top of.

| Y-hat Range | What the Model Is Saying | Confidence Level |
|---|---|---|
| Y-hat > 0.60 | The model puts the probability of a positive 30-minute return above 60%. In other words, based on everything it learned from historical data, conditions at 10:00 AM look bullish. | High - consider buying |
| 0.40 to 0.60 | The model does not have a strong view in either direction. The signal is too uncertain to trade after accounting for transaction costs. | Low - sit this one out |
| Y-hat < 0.40 | The model puts the probability of a positive return below 40%, meaning it expects a decline with more than 60% confidence. Conditions look bearish. | High - consider shorting |

## Part 4: Trading Strategy

### Execution Rules
At exactly 10:00 AM CST, once all five features are computed and Y-hat is generated, we do the following:

| Condition | Action | Entry | Exit | Stop-Loss |
|---|---|---|---|---|
| Y-hat > 0.60 | Buy 1 unit of SPY (long) | Market order at 10:00 AM | Sell at 10:30 AM close | Entry price x 0.998 (-0.20%) |
| 0.40 to 0.60 | No trade | n/a | n/a | n/a |
| Y-hat < 0.40 | Short sell 1 unit of SPY | Market order at 10:00 AM | Cover at 10:30 AM close | Entry price x 1.002 (+0.20%) |

### Why the Strategy Is Set Up This Way
The 0.60 and 0.40 thresholds create a buffer zone in the middle so we only trade when the model has a clear lean. Marginal signals get filtered out before transaction costs erode any edge.
The 30-minute hold period matches exactly what the model was trained to predict, so there is no mismatch between the forecast horizon and how long we stay in the trade.
The 0.20% hard stop is there to handle the unexpected. Macro news, surprise Fed commentary, or a geopolitical headline can hit at any time after 10:00 AM, and the stop limits the damage.
SPY is one of the most liquid instruments in the world, so using a market order at 10:00 AM results in very little slippage in practice.

## Section 5: The Innovative Feature in Detail (F5 / CVWPP)

### What Makes This Different
Nearly every retail trading feature falls into one of two buckets: it is either based on price (EMAs, RSI, MACD, Bollinger Bands) or based on volume (On Balance Volume, VWAP deviation). Very few combine both at the per-bar level. That is what CVWPP does.
The key insight comes from market microstructure research. When a 5-minute bar closes near its high on strong volume, it tells us that buyers stepped in, absorbed whatever sell orders were sitting in the book, and pushed price up. The bar's close is not random, it reflects the outcome of a real-time auction. CVWPP reads that outcome for every single bar in the morning session and accumulates a score.
### How the Calculation Works, Step by Step
bp(i) = (Close - Low) / (High - Low)  gives a value from 0 to 1 based on where the close landed in the bar
2 x bp(i) - 1  rescales to -1 to +1 so that 0 is perfectly neutral
x Volume(i)  bars with more volume count for proportionally more
Dividing the sum by total volume at the end normalizes the result so the output is always between -1 and +1 regardless of how heavy or light volume is that day.
### Why It Should Have Predictive Power on Y
When buyers consistently win intrabar, especially on heavier bars, that kind of pressure tends to carry forward into the next window. CVWPP picks that up before a trend has become obvious in the simple close-to-close return.
If price is drifting higher but CVWPP is negative (sellers winning each candle even as price rises), that is a classic sign of distribution. Institutions are quietly selling into retail buying. This divergence is predictive of reversal.
Unlike On Balance Volume, which gives full credit to any bar that closes up regardless of how it closed within the range, CVWPP uses a partial credit system. A bar that closes right at the midpoint gets a score of exactly 0. A bar that closes at 70% of its range gets 0.4. This makes the measure more nuanced and more accurate.
### How F5 Complements the Other Four Features

| Feature | Type of Information | What It Contributes |
|---|---|---|
| F1: Opening Range Position | Price position | Where price is relative to the morning range |
| F2: EMA Ratio | Price trend | Short vs. long-term directional bias |
| F3: Volume Surge | Volume level | How much participation is behind the move |
| F4: Price Acceleration | Price rate of change | Whether momentum is building or fading |
| F5: CVWPP | Intrabar microstructure (price + volume combined) | Who won the buyer vs. seller battle inside each candle, weighted by conviction |

F5 is the only feature that works at the intrabar level. The other four all compare closes across bars. CVWPP looks inside each candle at the tug of war between buyers and sellers and asks who came out ahead, and by how much. That is a dimension of information the other features simply do not see.

## Appendix: Feature Quick Reference

| # | Name | Approach | Formula (Short) | Range | Rule Met |
|---|---|---|---|---|---|
| F1 | Opening Range Position | Price range position | (C - Low) / (High - Low) | [0, 1] | 8:30-10:00 AM price |
| F2 | EMA Ratio | Moving average | EMA5 / EMA20 - 1 | (-inf, +inf) | Only one MA feature |
| F3 | Relative Volume Surge | Volume analysis | Sum(last 3 V) / avg(prior V) | [0, +inf) | Different approach |
| F4 | Price Acceleration | Momentum derivative | Delta(10-min ret) - Delta(prior 10-min) | (-inf, +inf) | Not MA-based |
| F5 (Innovative) | CVWPP | Microstructure (price + volume) | Sum[(2xbp-1)xV] / Sum[V] | [-1, +1] | Unique approach |

Feature Rule Check: F1 uses 8:30-10:00 AM price data (meets the morning data requirement). All five features use a different analytical approach with no two relying on moving averages. F5 is the innovative feature bringing microstructure-level insight from standard OHLCV data.
