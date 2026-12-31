# Can five features known at 10:00 AM CST tell whether SPY rises over the next 30 minutes?

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for an algorithmic trading model that decides at
10:00 AM CST from 5-minute data: a target Y, five features and a forecast Y-hat, each in plain English with its formula
as of 17 February 2026, and a trading strategy built on the forecast. I submitted a SPY model on 23 February 2026; this
repo is that homework rebuilt after submission. It computes the report's formulas on
2,759 days of Alpaca's consolidated 5-minute bars, checks the submitted script against the
report, and tests the model with a train, validation and out-of-time test split, costs, the report's stop and a
walk-forward.

Full write-up with every table and chart: [`notebooks/SPY_10AM_Model.ipynb`](notebooks/SPY_10AM_Model.ipynb)
(project page: [shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model](https://shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model/)).

## The story in one minute

1. On 17 February 2026 SPY was $678.61 at 10:00 and $681.60 at 10:30
   (Y +0.441%). My submitted script said SHORT with a Y-hat of 0.279; the
   0.20% stop was hit and the trade returned -0.20%. Rerun unchanged on Alpaca bars, the
   script gives the same 10:00 price and still says SHORT (0.267).
2. The script did not implement the report. Its F5 is the overnight gap, not the report's volume-weighted price
   pressure, and its Y ends at 10:35. The report's F5, called the innovative feature, is Chaikin Money Flow
   (correlation 0.999999).
3. On the test years 2025-2026 the report's model has an AUC of 0.454 (z
   -1.8 against 0.5). Refitted every January from 2019, its AUC is above 0.5 in
   1 of 8 years.
4. Y-hat stays between 0.38 and 0.57, so the
   report's 0.60 / 0.40 thresholds traded 1 of
   500 test days. With 0.52 / 0.48, the
   50 trades average -3.7 bp after
   1 bp a side, and random placements match that
   71% of the time.

In plain terms: these five features carry no information about the next half hour, and the submitted SHORT call came
from fitting a model to 31 days.

## What I changed from the submission

| | Submission (`original_python/`) | This version | Why |
|---|---|---|---|
| 17 February 2026 | the script's numbers for a different F5 and Y | every input by the report's formulas | the brief asks for the report's formulas on that day |
| Sample | 31 days of Yahoo bars | 2,759 days of Alpaca bars, 2016-2026 | 31 days cannot fit and test a model |
| Split | 5-fold CV inside 31 days | train 2016-2022, validation 2023-2024, test 2025-2026 | an out-of-time test sample |
| Model choice | C = 1 | C chosen on validation log loss | logistic regression minimises cross entropy |
| Scores | accuracy | AUC, log loss, Brier, accuracy, constant forecasts | AUC does not depend on a threshold |
| Backtest | in-sample, no stop, no cost | test years, the report's 0.20% stop, 1 bp a side, random-day placebo | the strategy as specified, on unseen days |
| Comparisons | none | the script's feature set; F1 to F4 alone; a yearly walk-forward | to see what F5 and the gap add, and whether one split was unlucky |

## Results

17 February 2026 by the report's formulas:

| Quantity | Inputs on 17 February 2026 | Value |
|---|---|---|
| C(10:00), the 9:55 close | entry price | $678.61 |
| F1 opening range position | C(10:00), 18-bar low and high | 0.403 |
| F2 EMA trend ratio | EMA(5) and EMA(20) of closes to 9:55 | -0.00127 |
| F3 relative volume surge | volume 9:45-9:55 over the 8:30-9:40 average | 1.998 |
| F4 price acceleration | C(10:00), C(9:50), C(9:40) | -0.00134 |
| F5 volume-weighted price pressure | 18 bars' close location and volume | -0.0405 |
| Y | C(10:30) over C(10:00) | +0.441% |
| Y-hat, model fitted on every earlier day | 2,539 days | 0.495 |
| Signal | long above 0.60, short below 0.40 | NO TRADE |

![SPY on 17 February 2026](docs/figures/fig1_example_day.png)

The submitted script, rerun unchanged on Alpaca bars for the window its Yahoo download covered:

| Quantity | Submitted dashboard (Yahoo) | Script rerun on Alpaca bars |
|---|---|---|
| Training days | 31 | 33 |
| Cross-validated accuracy, mean of 5 folds | 0.480 | 0.480 |
| Trades in the in-sample backtest | 19 | 20 |
| 17 Feb entry price (9:55 close) | $678.61 | $678.61 |
| F1 opening range position | 0.403 | 0.403 |
| F2 EMA ratio | -0.00112 | -0.00113 |
| F3 volume surge | 0.625 | 0.666 |
| F4 acceleration | -0.00132 | -0.00134 |
| F5 as coded (overnight gap, %) | not readable | -0.222 |
| Y-hat | 0.2792 | 0.2669 |
| Signal | SHORT | SHORT |
| Y as coded (10:00 to 10:35) | +0.461% | +0.461% |

Each feature on the training years, alone:

| Feature | Mean | SD | Min | Median | Max | AUC alone |
|---|---|---|---|---|---|---|
| F1 opening range position | 0.5405 | 0.3022 | 0.0000 | 0.5730 | 1.0000 | 0.500 |
| F2 EMA trend ratio | 0.0001 | 0.0020 | -0.0094 | 0.0002 | 0.0108 | 0.503 |
| F3 relative volume surge | 2.2321 | 1.0229 | 0.5791 | 2.0283 | 18.9546 | 0.507 |
| F4 price acceleration | -0.0001 | 0.0020 | -0.0114 | -0.0001 | 0.0143 | 0.499 |
| F5 volume-weighted price pressure | 0.0133 | 0.1586 | -0.5893 | 0.0156 | 0.4556 | 0.499 |
| gap overnight gap | 0.0405 | 0.7072 | -7.0577 | 0.0565 | 6.0419 | 0.501 |

![Up-day share by feature quintile](docs/figures/fig2_feature_bins.png)

The models on each sample (C chosen on validation: 0.01 for the report's features,
10 for the script's, 0.01 for F1 to F4):

| Model | Sample | AUC | Log loss | Brier | Accuracy at 0.5 |
|---|---|---|---|---|---|
| constant (training up share) | train | 0.500 | 0.68759 | 0.24723 | 0.553 |
| constant 0.5 (added later) | train | 0.500 | 0.69315 | 0.25000 | n/a |
| report features | train | 0.513 | 0.69233 | 0.24959 | 0.508 |
| code features | train | 0.514 | 0.69228 | 0.24957 | 0.511 |
| four features | train | 0.513 | 0.69241 | 0.24963 | 0.515 |
| constant (training up share) | validation | 0.500 | 0.68483 | 0.24585 | 0.566 |
| constant 0.5 (added later) | validation | 0.500 | 0.69315 | 0.25000 | n/a |
| report features | validation | 0.484 | 0.69362 | 0.25024 | 0.478 |
| code features | validation | 0.492 | 0.69321 | 0.25003 | 0.474 |
| four features | validation | 0.503 | 0.69278 | 0.24982 | 0.488 |
| constant (training up share) | test | 0.500 | 0.70041 | 0.25361 | 0.492 |
| constant 0.5 (added later) | test | 0.500 | 0.69315 | 0.25000 | n/a |
| report features | test | 0.454 | 0.69692 | 0.25188 | 0.462 |
| code features | test | 0.467 | 0.69844 | 0.25261 | 0.486 |
| four features | test | 0.467 | 0.69641 | 0.25162 | 0.480 |

![Y-hat on the test years](docs/figures/fig3_calibration.png)

The strategy on 2025-2026:

| Rule (test years) | Trades | Share of days | Winning trades | Mean net per trade (bp) | Total |
|---|---|---|---|---|---|
| Report thresholds 0.60 / 0.40, stop, 1 bp a side | 1 | 0.2% | 0.0% | -22.00 | -0.22% |
| Wider thresholds 0.52 / 0.48, stop, 1 bp a side | 50 | 10.0% | 34.0% | -3.71 | -1.85% |
| Same trades, no stop | 50 | 10.0% | 36.0% | -11.68 | -5.73% |
| Same trades, stop, no cost | 50 | 10.0% | 34.0% | -1.71 | -0.86% |
| Always long, no stop, 1 bp a side | 500 | 100.0% | 42.6% | -2.78 | -13.07% |
| Always long, stop, 1 bp a side | 500 | 100.0% | 40.2% | -2.58 | -12.18% |

![Test years](docs/figures/fig4_test_strategy.png)

Refitted every January:

| Year | Days | AUC | Log loss saved vs constant (x1000) |
|---|---|---|---|
| 2019 | 252 | 0.486 | -0.59 |
| 2020 | 250 | 0.534 | -7.87 |
| 2021 | 252 | 0.445 | -7.87 |
| 2022 | 251 | 0.466 | +1.08 |
| 2023 | 250 | 0.491 | -10.50 |
| 2024 | 252 | 0.476 | -7.67 |
| 2025 | 250 | 0.460 | +7.77 |
| 2026 | 250 | 0.478 | +1.36 |

![Walk-forward](docs/figures/fig5_walk_forward.png)

## Claims written down before anything ran

Each claim was committed in `config.yaml` before the rebuild ran. The "Blind" column says whether the submitted files
had already shown me the answer. 9 of 11 hold, 6 of
the 7 blind ones.

| Claim | Text | Blind | Holds |
|---|---|---|---|
| c1 | the submitted code computes F5 as the overnight gap, not the report's volume-weighted price pressure | no | yes |
| c2 | the submitted code's Y ends at the close of the 10:30 bar (10:35 CST), five minutes after the report's Y | no | yes |
| c3 | the report's F5 equals Chaikin Money Flow over the 18 morning bars, up to the 0.0001 in the denominator (largest gap below 0.001 on the sample) | no | no |
| c4 | on Alpaca bars the submitted code's 17 February inputs come back with the entry price within 0.05% of $678.61, F1, F2 and F4 within 5% and F3 within 15% of the dashboard values | yes | yes |
| c5 | the submitted code run on Alpaca bars over the same window still says SHORT on 17 February (Y-hat below 0.40) | yes | yes |
| c6 | under the report's rules (exit at 10:30 or at the 0.20% stop) the 17 February short loses money | no | yes |
| c7 | on 2025-2026 the report's model has an AUC below 0.53 | yes | yes |
| c8 | on 2025-2026 the report's 0.60 / 0.40 thresholds trade on fewer than 20% of days | yes | yes |
| c9 | on 2025-2026 the report's strategy earns a mean net return per trade at or below zero after 1 bp a side | yes | yes |
| c10 | on 2025-2026 the 0.20% stop lowers the strategy's mean return per trade against holding to 10:30 | yes | no |
| c11 | on 2023-2024 F5 adds less than 0.005 to the AUC of the model with F1 to F4 alone | yes | yes |

c3 fails only on its pass mark: the largest gap between F5 and Chaikin Money Flow is
0.0018, caused by the report's 0.0001 in the denominator on a quiet day. c10 fails because
the stop raised the mean per trade by +8.0 bp on the test years.

## Splits

Train 2016-01-05 to 2022-12-30 (1,757 days), validation
2023-01-03 to 2024-12-31 (502), test
2025-01-02 to 2026-12-30 (500). Every feature uses bars up to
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
bars retrieved 2026-12-31.

## Method and limits

* Y and F1 to F5 exactly as the report writes them, including EMA(20) over the 20 most recent closes and the 0.0001 in
  F5. A unit test checks them by hand and against the script's own functions where the two agree.
* Logistic regression with balanced class weights on standardised features, as submitted. Balanced weights centre
  Y-hat on 0.5, which is why the report's thresholds are almost never reached.
* Fills at the 9:55 bar's close and the 10:25 bar's close; a touched stop fills at the stop price;
  1 bp a side, no market impact or borrowing cost.
* The strategy test moved to wider thresholds by a rule written before the run, because the report's thresholds made
  1 trade.

## References

* Machine Learning for Business, FTEC 6V96 class notes, UT Dallas, Spring 2026. Chapters 7, 10 and 15.
* Hanley, J. A. and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143(1), 29-36.
