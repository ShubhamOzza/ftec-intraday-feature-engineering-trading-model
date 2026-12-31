# Can five features known at 10:00 AM CST tell whether SPY rises over the next 30 minutes?

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for an algorithmic trading model that decides at
10:00 AM CST from 5-minute data: a target Y, five features and a forecast Y-hat, each in plain English with its formula
as of 17 February 2026, and a trading strategy built on the forecast. I submitted a SPY model on 23 February 2026; this
repo is that homework rebuilt after submission. It computes the report's formulas on
{{results.data.table.n_days:,}} days of Alpaca's consolidated 5-minute bars, checks the submitted script against the
report, and tests the model with a train, validation and out-of-time test split, costs, the report's stop and a
walk-forward.

Full write-up with every table and chart: [`notebooks/SPY_10AM_Model.ipynb`](notebooks/SPY_10AM_Model.ipynb)
(project page: [shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model](https://shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model/)).

## The story in one minute

1. On 17 February 2026 SPY was ${{results.example.entry:.2f}} at 10:00 and ${{results.example.exit:.2f}} at 10:30
   (Y {{results.example.Y:+.3%}}). My submitted script said SHORT with a Y-hat of {{targets.submitted.y_hat:.3f}}; the
   0.20% stop was hit and the trade returned {{results.example.short_return:.2%}}. Rerun unchanged on Alpaca bars, the
   script gives the same 10:00 price and still says SHORT ({{results.rerun.example.Y_hat:.3f}}).
2. The script did not implement the report. Its F5 is the overnight gap, not the report's volume-weighted price
   pressure, and its Y ends at 10:35. The report's F5, called the innovative feature, is Chaikin Money Flow
   (correlation {{results.code.f5_cmf_corr:.6f}}).
3. On the test years 2025-2026 the report's model has an AUC of {{results.model.report_test.auc:.3f}} (z
   {{results.model.report_test_auc_z:.1f}} against 0.5). Refitted every January from 2019, its AUC is above 0.5 in
   {{results.walk_forward.n_auc_above_half}} of {{results.walk_forward.n_years}} years.
4. Y-hat stays between {{results.model.report_test.p_min:.2f}} and {{results.model.report_test.p_max:.2f}}, so the
   report's 0.60 / 0.40 thresholds traded {{results.strategy.report_thresholds.n_trades}} of
   {{results.split.test.n}} test days. With {{results.strategy.used_hi:.2f}} / {{results.strategy.used_lo:.2f}}, the
   {{results.strategy.main.n_trades}} trades average {{results.strategy.main.mean_bp:+.1f}} bp after
   {{config.extension.cost_bps_per_side}} bp a side, and random placements match that
   {{results.strategy.shuffle.share_at_least:.0%}} of the time.

In plain terms: these five features carry no information about the next half hour, and the submitted SHORT call came
from fitting a model to 31 days.

## What I changed from the submission

| | Submission (`original_python/`) | This version | Why |
|---|---|---|---|
| 17 February 2026 | the script's numbers for a different F5 and Y | every input by the report's formulas | the brief asks for the report's formulas on that day |
| Sample | {{targets.submitted.n_train_days}} days of Yahoo bars | {{results.data.table.n_days:,}} days of Alpaca bars, 2016-2026 | 31 days cannot fit and test a model |
| Split | 5-fold CV inside 31 days | train 2016-2022, validation 2023-2024, test 2025-2026 | an out-of-time test sample |
| Model choice | C = 1 | C chosen on validation log loss | logistic regression minimises cross entropy |
| Scores | accuracy | AUC, log loss, Brier, accuracy, constant forecasts | AUC does not depend on a threshold |
| Backtest | in-sample, no stop, no cost | test years, the report's 0.20% stop, {{config.extension.cost_bps_per_side}} bp a side, random-day placebo | the strategy as specified, on unseen days |
| Comparisons | none | the script's feature set; F1 to F4 alone; a yearly walk-forward | to see what F5 and the gap add, and whether one split was unlucky |

## Results

17 February 2026 by the report's formulas:

{{table:example}}

![SPY on 17 February 2026](docs/figures/fig1_example_day.png)

The submitted script, rerun unchanged on Alpaca bars for the window its Yahoo download covered:

{{table:rerun}}

Each feature on the training years, alone:

{{table:profile}}

![Up-day share by feature quintile](docs/figures/fig2_feature_bins.png)

The models on each sample (C chosen on validation: {{results.chosen_C.report}} for the report's features,
{{results.chosen_C.code}} for the script's, {{results.chosen_C.four}} for F1 to F4):

{{table:models}}

![Y-hat on the test years](docs/figures/fig3_calibration.png)

The strategy on 2025-2026:

{{table:strategy_test}}

![Test years](docs/figures/fig4_test_strategy.png)

Refitted every January:

{{table:walk_forward}}

![Walk-forward](docs/figures/fig5_walk_forward.png)

## Claims written down before anything ran

Each claim was committed in `config.yaml` before the rebuild ran. The "Blind" column says whether the submitted files
had already shown me the answer. {{results.n_claims_hold}} of {{results.n_claims}} hold, {{results.n_blind_hold}} of
the {{results.n_blind}} blind ones.

{{table:claims}}

c3 fails only on its pass mark: the largest gap between F5 and Chaikin Money Flow is
{{results.code.f5_cmf_max_gap:.4f}}, caused by the report's 0.0001 in the denominator on a quiet day. c10 fails because
the stop raised the mean per trade by {{results.strategy.stop_effect_bp:+.1f}} bp on the test years.

## Splits

Train {{results.split.train.first}} to {{results.split.train.last}} ({{results.split.train.n:,}} days), validation
{{results.split.validation.first}} to {{results.split.validation.last}} ({{results.split.validation.n}}), test
{{results.split.test.first}} to {{results.split.test.last}} ({{results.split.test.n}}). Every feature uses bars up to
9:55 and the prior session only. Profiling and every choice use the training and validation years; the test years
were scored once.

## What is in this repo

| Path | What it is |
|---|---|
| `notebooks/SPY_10AM_Model.ipynb` | the write-up, executed, every feature, model and backtest run live |
| `src/tenam/` | data download, features, the logistic model, the strategy, the script rerun, figures, `run_all` |
| `config.yaml` | the report's model and the script's settings (recorded after submission), the rebuild settings, the pre-registered claims |
| `paper/targets.json` | the numbers on the submitted dashboard |
| `reports/results.json` | every number in this README, the notebook and the project page |
| `reports/feature_table.csv` | the features and Y for every day (no prices) |
| `docs/figures/` | the five figures |
| `original_python/` | my submitted report, the script and the dashboard it saved |
| `docs/proposal.md`, `HISTORY.md` | the plan written before the rebuild, and the research log |
| `MODEL_CARD.md` | what the model is, what it was tested on, and why not to use it |
| `tools/` | renders this README, the model card and the docs page, writes the notebook and the portfolio card |
| `tests/` | my features against hand calculations and the script's own functions, F5 against Chaikin Money Flow, the stop, results and document sync |

## Reproducing it

```bash
pip install -r requirements.txt
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...   # a free Alpaca account
cd src && python -m tenam.run_all     # downloads into data/ on the first run, seconds after that
cd .. && python tools/render.py && python tools/make_notebook.py && python tools/make_card.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/SPY_10AM_Model.ipynb
python -m pytest -q
```

Bars come from Alpaca's market data API and are downloaded by code into `data/`, which is not committed. The run used
bars retrieved {{results.data.bars.retrieved}}.

## Method and limits

* Y and F1 to F5 exactly as the report writes them, including EMA(20) over the 20 most recent closes and the 0.0001 in
  F5. A unit test checks them by hand and against the script's own functions where the two agree.
* Logistic regression with balanced class weights on standardised features, as submitted. Balanced weights centre
  Y-hat on 0.5, which is why the report's thresholds are almost never reached.
* Fills at the 9:55 bar's close and the 10:25 bar's close; a touched stop fills at the stop price;
  {{config.extension.cost_bps_per_side}} bp a side, no market impact or borrowing cost.
* The strategy test moved to wider thresholds by a rule written before the run, because the report's thresholds made
  {{results.strategy.report_thresholds.n_trades}} trade.

## References

* Machine Learning for Business, FTEC 6V96 class notes, UT Dallas, Spring 2026. Chapters 7, 10 and 15.
* Hanley, J. A. and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143(1), 29-36.
