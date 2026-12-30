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

1. The first version's {{results.first_version.strategy_total:+.2%}} in {{results.first_version.n_test}} test days
   (always long {{results.first_version.long_total:+.2%}}) reproduces exactly, and random positions do as well
   {{results.first_version.random.share_at_least:.0%}} of the time. Frozen and run on {{results.yahoo_window.n_days}}
   later days, its model scores {{results.yahoo_window.r2_zero:.0%}} against a zero forecast.
2. On 17 February 2026, Y was {{results.example.Y:+.3%}}: QQQ went from ${{results.example.p18:.2f}} at 10:00 to
   ${{results.example.close:.2f}} at the close.
3. On {{results.data.table.n_days:,}} days from {{results.data.table.first_day}}, the linear model scores
   {{results.model.val_ols.r2_zero:.2%}} against zero on 2023-2024 and {{results.model.test_ols.r2_zero:.2%}} on 2025-2026. A
   shallow random forest scores {{results.model.val.r2_zero:.2%}} on 2023-2024 and {{results.model.test.r2_zero:.2%}}
   on 2025-2026, mostly through the opening range return.
4. After {{config.extension.cost_bps_per_side}} bp a side, its daily long or short rule makes
   {{results.strategy.chosen.total:+.1%}} over 2025-2026 against {{results.strategy.always_long.total:+.1%}} for
   always long. Without 9 April 2025 it makes {{results.strategy.chosen_without_big_day:+.1%}}, and shuffled positions
   match it {{results.strategy.shuffled.share_at_least:.0%}} of the time.
5. Refitted every January, the forest beats zero in {{results.walk_forward_forest.n_beat_zero}} of
   {{results.walk_forward_forest.n_years}} years, all from 2023 on.

In plain terms: the features carry a small, recent signal, too small for two years of trading to tell it from luck.

## What I changed from my first version

| | First version (`original_python/`) | This version | Why |
|---|---|---|---|
| 17 February 2026 | formulas only | the formulas with that day's real inputs | the brief asks for them |
| Sample | {{results.first_version.n_days}} days from Yahoo | {{results.data.table.n_days:,}} days from Alpaca | 14 test days cannot separate skill from luck |
| Baselines | none | zero forecast, training mean, always long, random positions | an R-squared or a return needs a comparison |
| Split | 65/35 of 39 days | train 2016-2022, validation 2023-2024, test 2025-2026 | the model and threshold are chosen before the test years |
| Models | linear regression | linear, ridge, shallow random forests | the signal may not be a straight line |
| Costs and sizing | none; the report's sizing is missing from the code | {{config.extension.cost_bps_per_side}} bp a side, and the sizing as the report describes it | a daily rule pays costs every day |
| Robustness | none | yearly walk-forward; a check of Gao et al. (2018) on QQQ | one split is one draw |

## Results

Y and the five features on 17 February 2026:

{{table:example}}

![QQQ on 17 February 2026](docs/figures/fig2_example_day.png)

The first version's 14 days, and random positions on them:

![First version](docs/figures/fig1_first_window.png)

Every candidate on the validation years 2023-2024 (R-squared out of sample, against a zero forecast and the training
mean):

{{table:validation}}

![Validation](docs/figures/fig4_validation.png)

The same, refitted on 2016-2024 and scored once on 2025-2026:

{{table:test}}

Strategies on 2025-2026, after costs unless marked:

{{table:strategies}}

![Test years](docs/figures/fig5_test_equity.png)

Each year, refitted every January:

{{table:walk_forward}}

![Walk-forward](docs/figures/fig6_walk_forward.png)

Data checks:

{{table:checks}}

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind" column says whether my first version
had already shown me the answer. {{results.n_claims_hold}} of {{results.n_claims}} hold, {{results.n_blind_hold}} of
the {{results.n_blind}} blind ones.

{{table:claims}}

## Splits

Train {{results.split.train.first}} to {{results.split.train.last}} ({{results.split.train.n:,}} days), validation
{{results.split.validation.first}} to {{results.split.validation.last}} ({{results.split.validation.n}}), test
{{results.split.test.first}} to {{results.split.test.last}} ({{results.split.test.n}}). Features use only bars before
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
is not committed. The run used bars retrieved {{results.data.alpaca.retrieved}}. Yahoo keeps 5-minute bars for 60 days
only, so the Yahoo check covers {{results.yahoo_window.first_day}} to {{results.yahoo_window.last_day}} and will cover
different days if rerun later.

## Method and limits

* Y and X1 to X4 exactly as the first version defines them; a unit test checks my code against its functions. X5 in
  the long sample uses the VIX's daily open, which correlates {{results.yahoo_window.x5_proxy_corr:.2f}} with the
  10:00 value on the days where both exist.
* Out-of-sample R-squared as in Campbell and Thompson (2008). Features are z-scored with the training mean and
  standard deviation.
* Fills at the 10:00 open and the last bar's close; {{config.extension.cost_bps_per_side}} bp a side, no market impact
  or borrowing cost.
* Two test years with one very large day; the forest's edge appears only from 2023 in the walk-forward.

## References

* Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? Review of Financial Studies 21(4), 1509-1531.
* Gao, L., Han, Y., Li, S. Z. and Zhou, G. (2018). Market intraday momentum. Journal of Financial Economics 129(2), 394-414.
* Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703-708.
* Shah, C. (2023). A Hands-On Introduction to Machine Learning. Cambridge University Press. Chapters 4, 5 and 12.
* Wilder, J. W. (1978). New Concepts in Technical Trading Systems. Trend Research.
