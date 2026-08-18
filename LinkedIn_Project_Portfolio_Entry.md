# LinkedIn Project Portfolio Entry

## Title

Cross Asset Regime Features for a 10AM QQQ Trading Model

## Description

Designed and implemented a five feature machine learning model that decides,
every trading day at 10:00 AM CST, whether to go long, short, or stay flat on
QQQ (Nasdaq 100 ETF) through the 3:00 PM market close, using 5 minute intraday
bars. The model combines five methodologically distinct signals observable by
10:00 AM: an opening range momentum return, an opening window realized
volatility measure, a relative morning volume ratio, a 14 period RSI
technical oscillator, and an original cross asset feature that z-scores the
VIX at the exact decision time against its own trailing 20 day history. Built
a full Python pipeline that pulls real 5 minute QQQ and VIX data, engineers
all five features and the target return from scratch, fits a standardized
linear regression to produce the model's predicted return (Y-hat), and
backtests a threshold based, volatility scaled trading rule out of sample
against a buy and hold benchmark. The project also documents, transparently,
a real data availability constraint: free intraday data providers only serve
roughly 60 trailing days of 5 minute history, so the assignment's specific
target date fell outside the available window. Rather than fabricate prices
for that date, the formulas were written to be fully general and
date-agnostic, and the entire pipeline was demonstrated end to end on the
most recent real intraday data actually available, with every result clearly
labeled by its true calendar date.

## Skills

- Algorithmic trading strategy design
- Feature engineering for intraday machine learning models
- Time series and intraday data analysis (5 minute bar data)
- Python (pandas, numpy, scikit-learn, matplotlib)
- Financial data acquisition via APIs (yfinance)
- Technical indicators (RSI) and volatility estimation
- Cross asset signal construction (VIX regime analysis)
- Backtesting and out-of-sample model evaluation
- Data visualization for financial time series
- Data availability diagnostics and honest technical documentation

## Media Recommendations

- Screenshot or embed `outputs/equity_curve.png`: the out-of-sample strategy
  versus buy and hold equity curve, the strongest single visual for this
  project.
- Screenshot or embed `outputs/feature_coefficients.png`: the standardized
  feature coefficient chart showing how each of the five features
  contributes to the model, useful for explaining the feature engineering
  choices at a glance.
- A short code snippet from the feature functions section of
  `Cross_Asset_Regime_Features_for_a_10AM_QQQ_Trading_Model.py` (for example
  the VIX regime z-score function) to show the formulas are implemented, not
  just described.
- Optionally, a one paragraph callout quoting the Feb 17, 2026 data
  availability test result, since honestly diagnosing and documenting a real
  data constraint is itself a demonstrable, hire-relevant skill.
