# Model card: 10:00 AM SPY direction model (FTEC 6V96 Assignment 3, rebuilt)

## What it is

A logistic regression that gives, at 10:00 AM CST, the probability that SPY's price at 10:30 is above its price at
10:00. Inputs are the five features of my submitted report, computed from the eighteen 5-minute bars between 8:30 and
10:00 (and two bars of the prior session for EMA(20)): the opening range position, an EMA(5) / EMA(20) ratio, a volume
surge ratio, price acceleration and a volume-weighted close-location score (Chaikin Money Flow). Features are
standardised on the training years; class weights are balanced; the regularisation strength C =
{{results.chosen_C.report}} was chosen on validation log loss.

## Data

Alpaca consolidated (SIP) 5-minute bars for SPY, {{results.data.table.first_day}} to {{results.data.table.last_day}},
{{results.data.table.n_days:,}} days after dropping days with a missing bar. Train 2016-2022
({{results.split.train.n:,}} days), validation 2023-2024 ({{results.split.validation.n}}), test 2025-2026
({{results.split.test.n}}).

## How well it does

| | Validation | Test |
|---|---|---|
| AUC | {{results.model.report_validation.auc:.3f}} | {{results.model.report_test.auc:.3f}} |
| Log loss | {{results.model.report_validation.log_loss:.4f}} | {{results.model.report_test.log_loss:.4f}} |
| Log loss of a constant 0.5 | {{results.model.half_validation.log_loss:.4f}} | {{results.model.half_test.log_loss:.4f}} |
| Range of Y-hat | {{results.model.report_validation.p_min:.3f}} to {{results.model.report_validation.p_max:.3f}} | {{results.model.report_test.p_min:.3f}} to {{results.model.report_test.p_max:.3f}} |

Refitted every January from 2019, the AUC is above 0.5 in {{results.walk_forward.n_auc_above_half}} of
{{results.walk_forward.n_years}} years (pooled {{results.walk_forward.pooled_auc:.3f}}).

## Intended use

A worked homework example of building, checking and testing a trading classifier. It is not a trading signal.

## Do not use it to trade

It has no measurable skill out of sample. The report's strategy (long above 0.60, short below 0.40) traded
{{results.strategy.report_thresholds.n_trades}} of {{results.split.test.n}} test days, and the looser rule tested
instead averaged {{results.strategy.main.mean_bp:+.1f}} bp a trade after costs.

## Known issues

* The submitted script computes a different F5 (the overnight gap) and a Y that ends at 10:35; this card describes the
  report's model.
* Balanced class weights centre Y-hat on 0.5 regardless of the base rate, so fixed thresholds rarely trigger.
* Fills at bar closes and a 1 bp cost each way are simplifications.
