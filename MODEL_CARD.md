# Model card: 10:00 AM SPY direction model (FTEC 6V96 Assignment 3, rebuilt)

## What it is

A logistic regression that gives, at 10:00 AM CST, the probability that SPY's price at 10:30 is above its price at
10:00. Inputs are the five features of my submitted report, computed from the eighteen 5-minute bars between 8:30 and
10:00 (and two bars of the prior session for EMA(20)): the opening range position, an EMA(5) / EMA(20) ratio, a volume
surge ratio, price acceleration and a volume-weighted close-location score (Chaikin Money Flow). Features are
standardised on the training years; class weights are balanced; the regularisation strength C =
0.01 was chosen on validation log loss.

## Data

Alpaca consolidated (SIP) 5-minute bars for SPY, 2016-01-05 to 2026-12-30,
2,759 days after dropping days with a missing bar. Train 2016-2022
(1,757 days), validation 2023-2024 (502), test 2025-2026
(500).

## How well it does

| | Validation | Test |
|---|---|---|
| AUC | 0.484 | 0.454 |
| Log loss | 0.6936 | 0.6969 |
| Log loss of a constant 0.5 | 0.6931 | 0.6931 |
| Range of Y-hat | 0.453 to 0.542 | 0.380 to 0.573 |

Refitted every January from 2019, the AUC is above 0.5 in 1 of
8 years (pooled 0.477).

## Intended use

A worked homework example of building, checking and testing a trading classifier. It is not a trading signal.

## Do not use it to trade

It has no measurable skill out of sample. The report's strategy (long above 0.60, short below 0.40) traded
1 of 500 test days, and the looser rule tested
instead averaged -3.7 bp a trade after costs.

## Known issues

* The submitted script computes a different F5 (the overnight gap) and a Y that ends at 10:35; this card describes the
  report's model.
* Balanced class weights centre Y-hat on 0.5 regardless of the base rate, so fixed thresholds rarely trigger.
* Fills at bar closes and a 1 bp cost each way are simplifications.
