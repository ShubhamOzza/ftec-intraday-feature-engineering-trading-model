# Proposal: can five features known at 10:00 AM CST predict QQQ's return from 10:00 AM to the close?

Written on 2026-12-30, before I ran any of the extension below. The homework was done and graded earlier in 2026, and
my first Python version of it (August 2026) is in `original_python/`.

## The assignment

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for the design of an algorithmic trading model
that decides at 10:00 AM CST, using 5-minute data. The report must

1. define Y in plain English and give its formula as of 17 February 2026;
2. define five features (X1 to X5) the same way;
3. define Y-hat in plain English;
4. describe a trading strategy based on the model.

At least one feature has to use the 8:30 to 10:00 AM price data. The features should make sense, have predictive
power, each use a different approach, and be innovative. The class example uses Y = (close - open) / open, the mean
of the last five days' (close - open) / open, the slope of the last ten closes, and a rule that buys when Y-hat is
above 1%.

## What my first version did and what I will change

The first version set Y to the return from the 10:00 AM bar's open to the close. Its five features were the opening
range return (X1), the standard deviation of the eighteen 5-minute returns before 10:00 (X2), the morning's volume
against its 10-day mean (X3), a 14-period RSI on the 5-minute changes (X4) and the 10:00 AM VIX as a z-score against
its last 20 days (X5). It fitted a linear regression on 25 days and traded the next 14 with a +-0.15% threshold:
+1.73% against -0.70% for always long. Yahoo serves 5-minute bars for 60 days only, so the formulas for 17 February
2026 were left symbolic.

Problems I see now:

* 39 days, 25 to fit five coefficients and an intercept, and 14 to test. A 2.4-point gap over 14 days says little.
* There is no forecast baseline. The R-squared of 0.159 is not compared with a zero or mean forecast.
* The report describes a position-size overlay for turbulent mornings. I need to check whether the code has it.
* The brief asks for the formulas as of 17 February 2026, and the numbers for that day were never computed.
* The RSI is called Wilder's, but the code takes simple averages of gains and losses.

Changes on purpose:

* the first version reproduced from its saved feature table, then checked against a fresh 60-day Yahoo download with
  its model frozen;
* consolidated 5-minute bars from Alpaca for 2016 to 2026, which gives the real 17 February 2026 numbers and about
  2,700 days instead of 39;
* X5 for the long sample from the VIX's daily opening level, measured against the exact X5 in the Yahoo window;
* a train (2016-2022), validation (2023-2024) and test (2025-2026) split, with the model and the threshold chosen on
  validation and the test years used once;
* forecast baselines (zero and the training mean) and the out-of-sample R-squared of Campbell and Thompson (2008);
* ridge regression and a shallow random forest next to the first version's linear regression;
* trading costs, the volatility overlay, a yearly walk-forward refit and a permutation test of the first window;
* a check of the intraday momentum result of Gao, Han, Li and Zhou (2018) on QQQ, since X1 is close to their
  predictor.

## The claims

They are in `config.yaml` under `claims`, each with a pass mark and a note on whether the first version had already
shown me the answer. Seven of nine are blind.

## Resources

* Shah, C. (2023). *A Hands-On Introduction to Machine Learning*. Cambridge University Press. Chapter 4 (linear,
  ridge and lasso regression, pp. 81-117), Chapter 5 (decision trees and random forests, pp. 118-143) and Chapter 12
  (designing and evaluating ML systems, pp. 326-347).
* Campbell, J. Y., and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the
  historical average? *Review of Financial Studies*, 21(4), 1509-1531.
* Gao, L., Han, Y., Li, S. Z., and Zhou, G. (2018). Market intraday momentum. *Journal of Financial Economics*,
  129(2), 394-414.
