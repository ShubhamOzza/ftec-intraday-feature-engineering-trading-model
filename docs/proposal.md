# Proposal: can five features known at 10:00 AM CST tell whether SPY rises over the next 30 minutes?

Written on 2026-12-31, before I ran any of the work below. The homework was submitted on 23 February 2026. My report
and the Python script I ran for it are in `original_python/`.

## The assignment

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for the design of an algorithmic trading model
that decides at 10:00 AM CST from 5-minute data. The report must

1. define Y in plain English and give its formula as of 17 February 2026;
2. define five features the same way;
3. define Y-hat in plain English;
4. describe a trading strategy based on the model.

At least one feature has to use the 8:30 to 10:00 AM price data, and the features should each take a different
approach, make sense, have predictive power and include something new.

## What I submitted

The report picks SPY. Y is the return from 10:00 to 10:30 AM. The features are where the 10:00 price sits in the
morning's range (F1), a 5-bar over 20-bar EMA ratio (F2), the volume of the last three bars against the earlier
morning (F3), the change in the 10-minute return (F4) and a volume-weighted score of where each bar closed inside its
range (F5, which the report calls the innovative feature). Y-hat is a logistic regression's probability that Y is
positive. The strategy buys above 0.60, shorts below 0.40, exits at 10:30 and has a 0.20% stop.

The script ran on the last 58 days of Yahoo bars, fitted the model on 31 days and printed SHORT for 17 February with
a Y-hat of 0.279. SPY rose that morning.

## Problems I see now

Reading the script against the report:

* The script's F5 is the overnight gap. The report's F5 never made it into the code.
* The script's Y ends at the close of the bar stamped 10:30, which is 10:35, not 10:30.
* Fewer than 20 bars exist between 8:30 and 9:55, so the script's EMA(20) is an 18-bar EMA. The report's bar
  ranges for the two EMAs (9:15 to 9:55, 8:35 to 9:55) do not match 5 and 20 bars either.
* The report's F5 is the Chaikin Money Flow formula applied to the 18 morning bars, a long-standing indicator, so the
  report's claim that few features combine price and volume per bar is wrong.
* 31 days cannot fit and test a model. The script's cross-validated accuracy was 0.48, below a coin toss, and its
  backtest ran on the same days it trained on, with no stop and no costs.

## The plan

* Reproduce the submitted run on Alpaca's consolidated 5-minute bars for the same window, with the script's own
  functions, and compare it with the dashboard it saved.
* Compute Y and the five features exactly as the report defines them for 17 February 2026, then for every day from
  2016 to 2026.
* A train (2016-2022), validation (2023-2024) and test (2025-2026) split. The regularisation strength is chosen on
  validation log loss and the test years are used once.
* A constant-probability baseline (the training share of up days), with AUC, log loss, Brier score and accuracy.
* The report's strategy with its stop, 1 basis point a side, against always long and against random days with the
  same number of longs and shorts.
* The submitted code's feature set (with the gap) and F1 to F4 alone, to measure what F5 adds.
* A yearly walk-forward from 2019.

## The claims

They are in `config.yaml` under `claims`, each with a pass mark and a note on whether the submitted files had
already shown me the answer. Seven of eleven are blind.

## References

* *Machine Learning for Business*, the FTEC 6V96 class notes (`Class Notes (2).docx` in my course folder).
  Chapter 7 (logistic regression and cross entropy), Chapter 10 (performance metrics: the confusion matrix depends on
  the threshold, AUC does not) and Chapter 15 (train, in-time validation and out-of-time test samples;
  regularisation).
* Alpaca market data API v2, consolidated (SIP) 5-minute bars.
