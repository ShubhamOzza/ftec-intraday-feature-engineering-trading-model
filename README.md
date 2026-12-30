# Can five features known at 10:00 AM CST predict QQQ's return from 10:00 AM to the close?

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for an algorithmic trading model that decides at
10:00 AM CST from 5-minute data: a target Y, five features and a forecast Y-hat, each in plain English with its formula
as of 17 February 2026, and a trading strategy built on the forecast. My first version did this on 39 days of Yahoo
bars and could not fill in 17 February. This version keeps its five features, computes them on that day and on every
day from 2016 with Alpaca's consolidated 5-minute bars, and tests the model with a train, validation and test split,
baselines, costs and a walk-forward.

Full write-up with every table and chart: [`notebooks/QQQ_10AM_Model.ipynb`](notebooks/QQQ_10AM_Model.ipynb)
(project page: [shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model](https://shubhamozza.github.io/ftec-intraday-feature-engineering-trading-model/)).

## The story in one minute

1. The first version's +1.73% in 14 test days
   (always long -0.70%) reproduces exactly, and random positions do as well
   13% of the time. Frozen and run on 37
   later days, its model scores -24% against a zero forecast.
2. On 17 February 2026, Y was +0.712%: QQQ went from $596.95 at 10:00 to
   $601.20 at the close.
3. On 2,726 days from 2016-01-19, the linear model scores
   -0.02% against zero on 2023-2024 and 0.45% on 2025-2026. A
   shallow random forest scores 1.61% on 2023-2024 and 1.14%
   on 2025-2026, mostly through the opening range return.
4. After 1 bp a side, its daily long or short rule makes
   +8.8% over 2025-2026 against -5.2% for
   always long. Without 9 April 2025 it makes -2.7%, and shuffled positions
   match it 15% of the time.
5. Refitted every January, the forest beats zero in 4 of
   8 years, all from 2023 on.

In plain terms: the features carry a small, recent signal, too small for two years of trading to tell it from luck.

## What I changed from my first version

| | First version (`original_python/`) | This version | Why |
|---|---|---|---|
| 17 February 2026 | formulas only | the formulas with that day's real inputs | the brief asks for them |
| Sample | 39 days from Yahoo | 2,726 days from Alpaca | 14 test days cannot separate skill from luck |
| Baselines | none | zero forecast, training mean, always long, random positions | an R-squared or a return needs a comparison |
| Split | 65/35 of 39 days | train 2016-2022, validation 2023-2024, test 2025-2026 | the model and threshold are chosen before the test years |
| Models | linear regression | linear, ridge, shallow random forests | the signal may not be a straight line |
| Costs and sizing | none; the report's sizing is missing from the code | 1 bp a side, and the sizing as the report describes it | a daily rule pays costs every day |
| Robustness | none | yearly walk-forward; a check of Gao et al. (2018) on QQQ | one split is one draw |

## Results

Y and the five features on 17 February 2026:

| Variable | Inputs on 17 February 2026 | Value |
|---|---|---|
| Y | P(10:00) = 596.95, close = 601.20 | 0.712% |
| X1 | P(8:30) = 598.40, P(10:00) = 596.95 | -0.242% |
| X2 | sd of 18 five-minute returns | 0.285% |
| X3 | 22.60M shares against a 10-day mean of 22.83M | 0.990 |
| X4 | mean gain 0.597, mean loss 0.701, RS = 0.851 | 46.0 |
| X5 | VIX open 21.74, 20-day mean 17.86, sd 1.84 | 2.11 |
| Y-hat, linear | first version's model fitted on 2,507 earlier days | 0.069% |
| Y-hat, forest_d4 | the chosen model fitted on the same days | 0.146% |

![QQQ on 17 February 2026](docs/figures/fig2_example_day.png)

The first version's 14 days, and random positions on them:

![First version](docs/figures/fig1_first_window.png)

Every candidate on the validation years 2023-2024 (R-squared out of sample, against a zero forecast and the training
mean):

| Model | R2 vs zero | R2 vs training mean | Right direction |
|---|---|---|---|
| zero | 0.00% | -0.38% |  |
| training mean | 0.38% | 0.00% | 57.6% |
| linear (first version) | -0.02% | -0.41% | 55.0% |
| ridge_0.1 | -0.02% | -0.41% | 55.0% |
| ridge_1 | -0.02% | -0.41% | 55.0% |
| ridge_10 | -0.01% | -0.40% | 55.2% |
| ridge_100 | 0.06% | -0.33% | 53.8% |
| ridge_1000 | 0.27% | -0.11% | 58.2% |
| forest_d2 | 1.18% | 0.80% | 58.8% |
| forest_d3 | 1.41% | 1.04% | 59.6% |
| forest_d4 | 1.61% | 1.24% | 60.2% |

![Validation](docs/figures/fig4_validation.png)

The same, refitted on 2016-2024 and scored once on 2025-2026:

| Model | R2 vs zero | R2 vs training mean | Right direction |
|---|---|---|---|
| zero | 0.00% | 0.00% |  |
| training mean | 0.00% | 0.00% | 55.9% |
| linear (first version) | 0.45% | 0.46% | 55.1% |
| ridge_0.1 | 0.45% | 0.46% | 55.1% |
| ridge_1 | 0.45% | 0.46% | 55.1% |
| ridge_10 | 0.45% | 0.46% | 55.1% |
| ridge_100 | 0.43% | 0.43% | 54.9% |
| ridge_1000 | 0.28% | 0.29% | 55.7% |
| forest_d2 | 1.14% | 1.15% | 55.7% |
| forest_d3 | 1.16% | 1.16% | 54.3% |
| forest_d4 | 1.14% | 1.14% | 55.1% |

Strategies on 2025-2026, after costs unless marked:

| Strategy | Total | Sharpe (a year) | Worst drawdown |
|---|---|---|---|
| forest_d4, threshold 0.00% | 8.8% | 0.36 | -17.2% |
| the same, sized down on turbulent mornings | -3.7% | -0.18 | -12.7% |
| linear, +-0.15% (first version's rule) | 0.3% | 0.19 | -0.5% |
| always long | -5.2% | -0.11 | -18.8% |
| forest_d4, no costs | 20.2% | 0.71 | -15.9% |
| always long, no costs | 4.8% | 0.23 | -16.8% |

![Test years](docs/figures/fig5_test_equity.png)

Each year, refitted every January:

| Year | Linear R2 | Forest R2 | Linear rule | Forest rule | Always long |
|---|---|---|---|---|---|
| 2019 | -1.04% | -0.11% | -0.1% | -2.9% | 0.0% |
| 2020 | -1.54% | -0.06% | -3.7% | 9.4% | 2.8% |
| 2021 | -0.33% | -4.27% | -0.9% | -6.7% | 1.4% |
| 2022 | -0.87% | -2.80% | 0.0% | -9.1% | -10.5% |
| 2023 | 0.67% | 2.00% | 0.0% | 30.2% | 27.0% |
| 2024 | -0.72% | 1.05% | 0.4% | 11.3% | -0.2% |
| 2025 | 0.60% | 1.22% | -0.5% | 7.1% | 3.0% |
| 2026 | 0.14% | 0.89% | 0.5% | 8.9% | -7.9% |

![Walk-forward](docs/figures/fig6_walk_forward.png)

Data checks:

| Check | Result |
|---|---|
| First version refitted on its saved table | Y-hat gap 2e-16, 0 position differences |
| Alpaca against Yahoo, 10:00 price | largest gap 0.022% over 37 days |
| Alpaca against Yahoo, closing price | largest gap 0.022% |
| Alpaca against Yahoo, X1 to X4 | X1 0.995, X2 0.998, X3 0.986, X4 1.000 |
| Exact X5 against the daily-open stand-in | correlation 0.72 |

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind" column says whether my first version
had already shown me the answer. 5 of 9 hold, 3 of
the 7 blind ones.

| Claim | What I expected | Blind | Holds |
|---|---|---|---|
| c1 | refitting the first version's model on its saved feature table reproduces its test-window result (+1.73% against -0.70% for always long) to the fourth decimal | no | yes |
| c2 | the volatility sizing overlay in the first report is not in the first version's code | no | yes |
| c3 | Alpaca and Yahoo 10:00 AM prices agree within 0.05% on every day of the 60-day overlap | yes | yes |
| c4 | in the 60-day Yahoo window the exact X5 and the daily-open stand-in have a correlation above 0.8 | yes | no |
| c5 | the first version's fitted model, applied unchanged to the fresh Yahoo window, has an out-of-sample R-squared at or below zero | yes | yes |
| c6 | random positions with the first version's number of trades beat its +1.73% in more than 10% of draws | yes | yes |
| c7 | on 2025-2026 the model chosen on validation has an out-of-sample R-squared against zero below 0.5% | yes | no |
| c8 | on 2025-2026 the chosen strategy after costs earns less than holding QQQ long from 10:00 AM to the close every day | yes | no |
| c9 | on QQQ 2016-2026 the first half-hour return predicts the last half hour with a positive slope and a HAC t-statistic above 2 | yes | no |

## Splits

Train 2016-01-19 to 2022-12-30 (1,725 days), validation
2023-01-03 to 2024-12-31 (502), test
2025-01-02 to 2026-12-29 (499). Features use only bars before
10:00 and earlier days; X5 uses the VIX's opening level. The model and the threshold were fixed on validation, then
refitted on train and validation together and scored once on the test years.

## What is in this repo

| Path | What it is |
|---|---|
| `notebooks/QQQ_10AM_Model.ipynb` | the write-up, executed, every feature, model and backtest run live |
| `src/tenam/` | data download, features, models and scores, the trading rule, figures, `run_all` |
| `config.yaml` | the brief's inputs, the first version's choices, the extension settings, the pre-registered claims |
| `paper/targets.json` | outside numbers: the first version's report and Gao et al. (2018) |
| `reports/results.json` | every number in this README, the notebook and the project page |
| `reports/*.csv` | the feature table (features and Y only, no prices), the profile, the model scores, the walk-forward |
| `docs/figures/` | the seven figures |
| `original_python/` | my first version, its outputs and its report |
| `docs/proposal.md`, `HISTORY.md` | the plan written before the extension, and the research log |
| `tools/` | renders this README and the docs page, writes the notebook and the portfolio card |
| `tests/` | my features against the first version's own functions, edge cases, the first-version refit, results and document sync |

## Reproducing it

```bash
pip install -r requirements.txt
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...   # a free Alpaca account
cd src && python -m tenam.run_all     # downloads into data/ on the first run (about ten minutes), seconds after that
cd .. && python tools/render.py && python tools/make_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/QQQ_10AM_Model.ipynb
python -m pytest -q
```

Bars come from Alpaca's market data API and the VIX from Yahoo Finance. Both are downloaded by code into `data/`, which
is not committed. The run used bars retrieved 2026-12-30. Yahoo keeps 5-minute bars for 60 days
only, so the Yahoo check covers 2026-11-05 to 2026-12-29 and will cover
different days if rerun later.

## Method and limits

* Y and X1 to X4 exactly as the first version defines them; a unit test checks my code against its functions. X5 in
  the long sample uses the VIX's daily open, which correlates 0.72 with the
  10:00 value on the days where both exist.
* Out-of-sample R-squared as in Campbell and Thompson (2008). Features are z-scored with the training mean and
  standard deviation.
* Fills at the 10:00 open and the last bar's close; 1 bp a side, no market impact
  or borrowing cost.
* Two test years with one very large day; the forest's edge appears only from 2023 in the walk-forward.

## References

* Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? Review of Financial Studies 21(4), 1509-1531.
* Gao, L., Han, Y., Li, S. Z. and Zhou, G. (2018). Market intraday momentum. Journal of Financial Economics 129(2), 394-414.
* Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703-708.
* Shah, C. (2023). A Hands-On Introduction to Machine Learning. Cambridge University Press. Chapters 4, 5 and 12.
* Wilder, J. W. (1978). New Concepts in Technical Trading Systems. Trend Research.
