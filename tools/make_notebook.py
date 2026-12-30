"""Write notebooks/QQQ_10AM_Model.ipynb (executed afterwards with nbconvert).

Every feature, model and backtest runs live from the cached data in data/. Numbers in the prose are {{tokens}} filled
from reports/results.json, paper/targets.json and config.yaml by tools/render.py, so no result is typed by hand; check
cells confirm the live numbers equal the stored ones.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "QQQ_10AM_Model.ipynb"

CELLS = [
("md", """# Can five features known at 10:00 AM CST predict QQQ's return from 10:00 AM to the close?

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for an algorithmic trading model that decides at
10:00 AM CST from 5-minute data. The report has to define the target Y, five features and the forecast Y-hat in plain
English, give each formula as of 17 February 2026, and turn the forecast into a trading strategy. My first version
did this on the 39 days of 5-minute bars that Yahoo Finance still served in August 2026, and left the 17 February
formulas without numbers because that day was outside Yahoo's 60-day window. This notebook keeps its five features,
fills in the real numbers for 17 February 2026, and tests the model on ten years of bars instead of 14 days.

Short version. The first version's 14-day win does not survive. Random positions do as well in
{{results.first_version.random.share_at_least:.0%}} of draws, and its fitted model, frozen and applied to
{{results.yahoo_window.n_days}} later days that Yahoo still serves, does worse than forecasting zero. On 2016-2026 the linear model
finds almost nothing. A shallow random forest on the same five features does beat a zero forecast on the validation
years and again on the test years 2025-2026, mostly through the opening range return, but its trading rule's margin
over always long is within what luck produces.

Main results.

* On 17 February 2026 QQQ was ${{results.example.p18:.2f}} at 10:00 and closed at ${{results.example.close:.2f}}, so
  Y was {{results.example.Y:+.3%}}. The five features were X1 {{results.example.X1:+.3%}}, X2
  {{results.example.X2:.3%}}, X3 {{results.example.X3:.3f}}, X4 {{results.example.X4:.1f}} and X5
  {{results.example.X5:.2f}}.
* Out-of-sample R-squared against a zero forecast on 2025-2026: {{results.model.test.r2_zero:.2%}} for the chosen
  {{results.model.chosen}}, {{results.model.test_ols.r2_zero:.2%}} for the first version's linear model.
* After {{config.extension.cost_bps_per_side}} basis point each way, the forest's daily long or short rule makes
  {{results.strategy.chosen.total:+.1%}} over the test years against {{results.strategy.always_long.total:+.1%}} for
  always long. Without the single day of 9 April 2025 it makes {{results.strategy.chosen_without_big_day:+.1%}}, and
  shuffling its positions across days does as well {{results.strategy.shuffled.share_at_least:.0%}} of the time.
* Refitted every January from 2019, the forest beats zero in {{results.walk_forward_forest.n_beat_zero}} of
  {{results.walk_forward_forest.n_years}} years, all from 2023 on.
* {{results.n_claims_hold}} of the {{results.n_claims}} claims I wrote down before running the extension hold, and
  {{results.n_blind_hold}} of the {{results.n_blind}} blind ones."""),

("md", """## 0. Setup

The code is in `src/tenam/`. This cell loads `config.yaml`, the stored results in `reports/results.json` (written by
`python -m tenam.run_all`) and three helpers: one shows a stored table, one a stored figure, and one checks that a
number computed here equals the stored one."""),

("code", """import json, sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from tenam import data, features as F, models as M
from tenam.config import load_config
from tenam.run_all import first_version_check, yahoo_window, split, gao_check

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
targets = json.loads((ROOT / "paper" / "targets.json").read_text(encoding="utf-8"))
HW, FV, EXT = cfg["homework"], cfg["first_version"], cfg["extension"]
COST = EXT["cost_bps_per_side"]
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / res["figures"][name])))

def same(a, b, tol=1e-9):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)"""),

("md", """## 1. The assignment, and where I left off

The brief, in my words:

1. design a model that decides on a trade at 10:00 AM CST using 5-minute data;
2. define Y and five features in plain English, and give each formula as of 17 February 2026;
3. at least one feature must use the 8:30 to 10:00 AM prices; the features should make sense, have predictive power,
   each take a different approach, and be innovative;
4. define Y-hat in plain English and build a trading strategy on it.

The class example used the open-to-close return as Y, the last five days' mean open-to-close return and the slope of
the last ten closes as features, and bought when Y-hat was above 1%.

My first version (August 2026, unchanged in `original_python/`) set Y to the return from the 10:00 AM price to the
3:00 PM close. Its features were the opening range return (X1), the volatility of the eighteen 5-minute returns
before 10:00 (X2), the morning's volume against its 10-day mean (X3), a 14-period RSI on those 5-minute changes (X4)
and the 10:00 AM VIX as a z-score against its last 20 days (X5). A linear regression fitted on
{{results.first_version.n_train}} days traded the next {{results.first_version.n_test}} with a
{{config.first_version.threshold:.2%}} threshold and made {{targets.first_version_report.strategy_total:+.2%}} against
{{targets.first_version_report.long_total:+.2%}} for always long. This is what I changed and why:"""),

("md", """| | First version | This version | Why |
|---|---|---|---|
| 17 February 2026 | formulas only | the formulas with that day's real inputs and outputs | the brief asks for them; Alpaca keeps 5-minute bars back to 2016 |
| Sample | {{results.first_version.n_days}} days from Yahoo | {{results.data.table.n_days:,}} days from Alpaca, {{results.data.table.first_day}} to {{results.data.table.last_day}} | {{results.first_version.n_test}} test days cannot separate skill from luck |
| Baselines | none | a zero forecast, the training mean, always long, and random positions | an R-squared or a return means little without one |
| Split | 65/35 of 39 days | train 2016-2022, validation 2023-2024, test 2025-2026, the test used once | the model and the threshold are chosen on data the test never sees |
| Models | linear regression | the same, ridge, and a shallow random forest | Shah (2023), chapters 4 and 5; the features may matter in a non-linear way |
| Costs and sizing | none; the report's volatility sizing is missing from the code | {{config.extension.cost_bps_per_side}} bp each way, and the sizing as written in the report | a daily strategy pays costs every day |
| Robustness | none | a yearly walk-forward refit and a check of Gao et al. (2018) on QQQ | one split is one draw |
| Cross-check | none | its own model refitted on its saved table; its code on fresh Yahoo bars, against Alpaca | the same answer from two sources |"""),

("md", """## 2. The data

`data.alpaca_bars` downloads Alpaca's consolidated (SIP) 5-minute bars for QQQ, raw prices, and keeps the bars
inside each day's session from Alpaca's trading calendar, so the {{results.data.alpaca.n_early_close}} early closes end
at noon. The API keys come from environment variables and never enter the repo. `data.vix_daily` downloads the daily
VIX from Yahoo. Neither vendor allows the files to be passed on, so they live in `data/`, outside git. Every bar is
labelled by its start in Central time, so the open of the 10:00 bar is the price at 10:00."""),

("code", """bars, meta = data.alpaca_bars(cfg)
vix, _ = data.vix_daily(cfg)
print("bars retrieved", meta["retrieved_utc"])
prof = data.profile_bars(bars)
assert all(prof[k] == res["data"]["alpaca"][k] for k in prof)
pd.Series(prof)"""),

("md", """The sample has {{results.data.alpaca.n_bars:,}} regular-session bars over {{results.data.alpaca.n_days:,}}
trading days, {{results.data.alpaca.first_day}} to {{results.data.alpaca.last_day}}. {{results.data.alpaca.n_full_days:,}}
days have all 78 bars. Of the {{results.data.alpaca.n_short_days}} shorter ones, {{results.data.alpaca.n_early_close}}
are early closes and {{results.data.alpaca.n_missing_bar_days}} are missing one or more bars. No bar has zero volume
and none has a high below its open or close. Five random bars:"""),

("code", """bars.sample(5, random_state=7).sort_index()[["open", "high", "low", "close", "volume"]]"""),

("md", """Two checks before using these bars. First, my first version's own model, refitted on the feature table it
saved, should give back its predictions and its result. Second, Yahoo's last 60 days of bars, run through the first
version's own code, should agree with Alpaca on the same days."""),

("code", """fvr, fv_model, fv_test = first_version_check(cfg)
same(fvr["strategy_total"], res["first_version"]["strategy_total"])
qf = F.qqq_features(bars, HW, FV)
yw, ytab, both = yahoo_window(cfg, fv_model, qf)
same(yw["r2_zero"], res["yahoo_window"]["r2_zero"])
tab("checks")"""),

("md", """The refit gives back every prediction to {{results.first_version.yhat_gap:.0e}} and every position, so the
first version's {{results.first_version.strategy_total:+.2%}} and {{results.first_version.long_total:+.2%}} are
exactly reproduced. On the {{results.yahoo_window.overlap_days}} days that both sources cover, the 10:00 and closing
prices differ by at most {{results.yahoo_window.entry_gap_max:.3%}}, and X1 to X4 computed from each source correlate
at {{results.yahoo_window.feature_corr_min:.3f}} or more. X3 agrees least closely because the two sources count volume
differently: Yahoo's morning volume is a median {{results.yahoo_window.volume_ratio_median:.2f}} times Alpaca's, between
{{results.yahoo_window.volume_ratio_min:.2f}} and {{results.yahoo_window.volume_ratio_max:.2f}} on single days. A ratio
against the same source's own 10-day mean cancels most of that. The bars are good enough to stand in for the ones my first version used."""),

("md", """## 3. Design

Every setting below comes from `config.yaml`."""),

("md", """| Choice | Setting | Why |
|---|---|---|
| Decision | 10:00 AM CST, the open of the 10:00 bar | the brief |
| Y | the last regular bar's close over the 10:00 price, minus 1 | what a position opened at 10:00 and closed at the close earns |
| Features | the first version's five, unchanged | the rebuild tests that design instead of replacing it |
| X5 in the long sample | the VIX's daily open against its prior {{config.first_version.vix_lookback}} openings | no free source keeps the VIX at 10:00 beyond 60 days; the open is known before 10:00 |
| Split | train {{results.split.train.first}} to {{results.split.train.last}}, validation to {{results.split.validation.last}}, test to {{results.split.test.last}} | in time order, so nothing is fitted on the future |
| Score | out-of-sample R-squared against a zero forecast (Campbell and Thompson, 2008) | a forecast that cannot beat zero is no help to a trader |
| Candidates | linear, ridge (alpha {{config.extension.models.ridge.alphas}}), random forest (depth {{config.extension.models.forest.max_depth}}, {{config.extension.models.forest.min_samples_leaf}} days a leaf) | shrinkage and shallow trees for a target that is mostly noise |
| Choice | best validation R-squared, then the threshold with the best validation return after costs | the test years are used once |
| Costs | {{config.extension.cost_bps_per_side}} bp a side | for the spread and some slippage on each fill |"""),

("md", """## 4. Y and the five features, on 17 February 2026

`features.qqq_features` computes Y and X1 to X4 for every day at once; a unit test checks it against the first
version's own per-day functions. P(t) is the open of the bar that starts at t, so P(10:00) is the entry price. The
five features each take a different view of the morning: how far the price moved (X1), how rough the path was (X2),
how busy trading was (X3), whether the morning looks stretched (X4), and how fearful the wider market is (X5). The
formulas, written for 17 February 2026:

* Y = Close(14:55 bar) / P(10:00) - 1, the return from the 10:00 price to the close.
* X1 = P(10:00) / P(8:30) - 1, the opening range return.
* X2 = the sample standard deviation of r(i) = P(i) / P(i - 1) - 1 over the eighteen 5-minute steps from 8:30 to
  10:00.
* X3 = the volume of the eighteen bars from 8:30 to 9:55 on 17 February, over its mean on the ten trading days from
  {{results.example.vol_prior_first}} to {{results.example.vol_prior_last}}.
* X4 = 100 - 100 / (1 + RS), with RS the mean gain over the mean loss of the last 14 five-minute price changes
  before 10:00.
* X5 = (VIX today - mean of the prior 20 days) / their standard deviation. My first version used the VIX at 10:00;
  for 17 February I use the day's opening VIX against the 20 openings from {{results.example.vix_prior_first}}, as
  in the long sample.

The inputs and the values that day:"""),

("code", """ex = res["example"]
day = bars.loc[bars["date"] == date.fromisoformat(ex["date"])]
p = F.morning_arrays(day, HW)[0].iloc[0].to_numpy()
same(p[-1] / p[0] - 1, ex["X1"])
same(day["close"].iloc[-1] / p[-1] - 1, ex["Y"])
tab("example")"""),

("code", """fig("example_day")"""),

("md", """17 February 2026 was a {{results.example.weekday}}. QQQ opened at ${{results.example.p0:.2f}}, fell, and recovered
part of the way to ${{results.example.p18:.2f}} by 10:00, so X1 was {{results.example.X1:+.3%}}. The morning was rough: X2 of
{{results.example.X2:.3%}} is higher than on {{results.example.x2_share_below:.0%}} of the days in the sample. Volume was
normal (X3 {{results.example.X3:.3f}}) and the RSI was close to neutral at {{results.example.X4:.1f}}. The VIX opened at
{{results.example.vix_open:.2f}}, {{results.example.X5:.2f}} standard deviations above its last 20 openings, so the
market was more fearful than usual. From 10:00 QQQ rose to ${{results.example.close:.2f}}, a Y of
{{results.example.Y:+.3%}}.

Y-hat is the model's forecast, made at 10:00, of that day's Y. The first version's linear model, fitted on every
earlier day from 2016, forecast {{results.example.yhat:+.3%}}. That is inside the {{config.first_version.threshold:.2%}}
band, so its rule would have stayed flat. The forest chosen in section 7, fitted on the same days, forecast
{{results.example.yhat_chosen:+.3%}} and would have bought."""),

("md", """## 5. What the features look like

The table below has {{results.data.table.n_days:,}} days, {{results.data.table.first_day}} to
{{results.data.table.last_day}}. Days start once X3's 10-day and X5's 20-day look-backs are complete, and
{{results.data.table.n_incomplete_morning}} days with a missing morning bar are dropped."""),

("code", """table = F.full_table(qf, F.vix_open_proxy(vix, FV["vix_lookback"]))
assert len(table) == res["data"]["table"]["n_days"]
pd.read_csv(ROOT / "reports" / "profile.csv", index_col=0).round(5)"""),

("code", """pd.read_csv(ROOT / "reports" / "corr.csv", index_col=0).round(3)"""),

("md", """Y averages {{results.data.table.y_mean_bp:.1f}} basis points a day with a standard deviation of
{{results.data.table.y_sd:.2%}}, so one day's noise is about {{results.data.table.sd_over_mean:.0f}} times the mean. QQQ rose from 10:00 to the close
on {{results.data.table.share_y_positive:.0%}} of days. The largest move was {{results.data.table.y_max:+.1%}} on
{{results.data.table.y_max_day}}, the day the US paused its new tariffs; the day before, {{results.data.table.y_min_day}},
was the worst at {{results.data.table.y_min:+.1%}}. No feature correlates with Y by more than
{{results.data.corr_with_y.X1:.3f}} (X1). The features overlap less than I feared: the largest correlation between two
of them is {{results.data.max_feature_corr:.2f}}, for {{results.data.max_feature_corr_pair}}, which is expected since
both are built from the same eighteen price changes."""),

("code", """fig("feature_bins")"""),

("md", """On the training years, mean Y by quintile rises or falls steadily for {{results.quintiles.n_monotonic}} of the five
features. X1 comes closest: its lowest quintile has the worst average afternoon
({{results.quintiles.x1_q1:+.3%}}) and its highest the best ({{results.quintiles.x1_q5:+.3%}}), with the middle mixed. A straight line
through these bars explains very little, which is the first hint that a linear model will struggle."""),

("md", """## 6. The first version's 14 days

The first version traded {{results.first_version.n_trades}} of its {{results.first_version.n_test}} test days
({{results.first_version.n_long}} long, {{results.first_version.n_short}} short) and was right on
{{results.first_version.n_trades_right}} of them. Its R-squared of {{targets.first_version_report.test_r2:.3f}} was
measured against the test days' own mean, which the model could not know in advance. Against a zero forecast it is
{{results.first_version.test_r2_zero:.3f}}. To ask whether {{results.first_version.strategy_total:+.2%}} in 14 days is
skill, I place the same number of trades on random days with random sides, {{config.extension.permutation.draws:,}}
times."""),

("code", """rnd = M.random_position_test(fv_test["Y"], fvr["n_trades"], fvr["strategy_total"],
                             EXT["permutation"]["draws"], EXT["permutation"]["seed"])
same(rnd["share_at_least"], res["first_version"]["random"]["share_at_least"])
fig("first_window")"""),

("md", """{{results.first_version.random.share_at_least:.1%}} of random position sets do at least as well, and the middle
90% runs from {{results.first_version.random.p05:+.1%}} to {{results.first_version.random.p95:+.1%}}. Fourteen days
cannot tell this model from a coin.

The forward test is harder on it. I froze the first version's fitted model and ran its own code on the bars Yahoo
serves today. The VIX bars start on {{results.yahoo_window.vix_first_day}}, so after the 20-day look-back there are
{{results.yahoo_window.n_days}} days, {{results.yahoo_window.first_day}} to {{results.yahoo_window.last_day}}. The
model's out-of-sample R-squared against zero is {{results.yahoo_window.r2_zero:.1%}}, it gets the direction right on
{{results.yahoo_window.hit_rate:.0%}} of days, and its rule makes {{results.yahoo_window.strategy_total:+.1%}} on
{{results.yahoo_window.n_trades}} trades while always long makes {{results.yahoo_window.long_total:+.1%}}. Six
coefficients fitted on 25 days mostly learned those 25 days.

One more finding from the first version's code: its report says positions are cut on turbulent mornings, but the
code's return line is `{{results.first_version.strategy_line}}` and never uses X2. Section 8 tests the overlay as the
report describes it."""),

("md", """## 7. Choosing a model on 2023-2024

Each candidate is fitted on the {{results.split.train.n:,}} training days, with features z-scored by the training mean
and standard deviation, and scored on the {{results.split.validation.n}} validation days."""),

("code", """S = split(table, EXT)
val = {}
for name, mdl in M.candidates(EXT).items():
    mdl.fit(S["train"], S["train"]["Y"])
    val[name] = M.scores(S["validation"]["Y"], mdl.predict(S["validation"]), S["train"]["Y"].mean())
val = pd.DataFrame(val).T
chosen = val.drop(index=["zero", "mean"])["r2_zero"].idxmax()
assert chosen == res["model"]["chosen"]
same(val.loc[chosen, "r2_zero"], res["model"]["val"]["r2_zero"])
tab("validation")"""),

("code", """fig("validation")"""),

("md", """The linear model and light ridge score {{results.model.val_ols.r2_zero:.2%}}, a little worse than forecasting
zero. Heavy shrinkage (ridge with alpha 1000) pulls the forecast toward the training mean and scores closer to it. The three
forests do better than everything else, and the deepest, {{results.model.chosen}}, scores
{{results.model.val.r2_zero:.2%}}. Part of any model's edge in these two years comes from the upward drift: the training
mean alone scores {{results.model.val_mean.r2_zero:.2%}}. With the training mean as the benchmark instead of zero, the
forest's R-squared is still {{results.model.val.r2_mean:.2%}}, so it learned something beyond the drift.

Which feature does the forest use? I shuffle one feature at a time across the validation days and measure how much
R-squared falls."""),

("code", """pd.Series(res["model"]["importance_val"], name="fall in R-squared").round(4)"""),

("md", """Shuffling X1 lowers the R-squared by {{results.model.importance_val.X1:.2%}}, X2 and X3 by about
{{results.model.importance_val.X2:.1%}} each, and shuffling X4 or X5 changes nothing or helps slightly. The opening range return does most of the work,
which fits the quintile chart. The threshold is chosen on the same validation days, by return after costs:"""),

("code", """pd.read_csv(ROOT / "reports" / "thresholds.csv", index_col=0).round(4)"""),

("md", """A threshold of {{results.model.threshold:.2%}} does best on validation: trade every day, long when Y-hat is
positive and short when it is negative. Wider thresholds trade less and earn less. That rule and that model are fixed
before the test years are opened."""),

("md", """## 8. The test years, 2025-2026

Every candidate is refitted on train and validation together and scored once on the {{results.split.test.n}} test
days."""),

("code", """tv = pd.concat([S["train"], S["validation"]])
test = S["test"]
pred = {}
for name, mdl in M.candidates(EXT).items():
    mdl.fit(tv, tv["Y"])
    pred[name] = mdl.predict(test)
same(M.r2_os(test["Y"], pred[chosen], np.zeros(len(test))), res["model"]["test"]["r2_zero"])
tab("test")"""),

("md", """The chosen forest's R-squared against zero is {{results.model.test.r2_zero:.2%}} on the test years, a little
below its validation score, and it calls the direction right on {{results.model.test.hit_rate:.1%}} of days
(binomial p = {{results.model.test.hit_p:.3f}}). Five other seeds for the forest give
{{results.model.seed_r2_min:.2%}} to {{results.model.seed_r2_max:.2%}}. The linear model reaches
{{results.model.test_ols.r2_zero:.2%}} here after failing on validation, and this time all
{{results.model.n_learned_beat_zero_test}} learned models beat zero. These are small numbers: an R-squared of about 1%
is the size Gao et al. (2018) report for the last half hour of the S&P 500. The question for a trader is whether
it pays after costs."""),

("code", """yt = test["Y"].to_numpy()
pos = M.positions(pred[chosen], res["model"]["threshold"])
r = M.strategy(yt, pos, COST)
same(np.prod(1 + r) - 1, res["strategy"]["chosen"]["total"])
tab("strategies")"""),

("code", """fig("test_equity")"""),

("md", """After costs the forest's rule makes {{results.strategy.chosen.total:+.1%}} over two years, against
{{results.strategy.always_long.total:+.1%}} for holding QQQ from 10:00 to the close every day, which pays the same
costs. It is long on {{results.strategy.n_long_chosen}} days and short on {{results.strategy.n_short_chosen}}; QQQ returned
{{results.strategy.short_days_qqq:+.1%}} over the short days, so both sides added to the result. Before costs the gap is
wider, {{results.strategy.chosen_no_cost.total:+.1%}} against {{results.strategy.always_long_no_cost.total:+.1%}}, and
the {{config.extension.cost_bps_per_side}} bp each way takes {{results.strategy.cost_drag_total:.1%}} over the two years from a rule
that trades every day.
The first version's own rule, refitted on 2016-2024, trades on {{results.strategy.n_trades_fv_rule}} test days: its
linear forecasts almost never leave the {{config.first_version.threshold:.2%}} band. The volatility sizing from the
first report turns the forest's {{results.strategy.chosen.total:+.1%}} into
{{results.strategy.chosen_sized.total:+.1%}}. Rough mornings include the best day: on 9 April 2025 X2 was higher than
on {{results.strategy.big_day_x2_share_below:.1%}} of earlier days, and the overlay cut that position to
{{results.strategy.big_day_size:.0%}} of full size.

Three checks of the forest's margin over always long:"""),

("code", """keep = np.arange(len(yt)) != np.argmax(np.abs(yt))
same(np.prod(1 + r[keep]) - 1, res["strategy"]["chosen_without_big_day"])
sh = M.shuffled_position_test(yt, pos, COST, EXT["permutation"]["draws"], EXT["permutation"]["seed"])
same(sh["share_at_least"], res["strategy"]["shuffled"]["share_at_least"])
pd.Series({"t of the daily gap to always long": res["strategy"]["t_diff"],
           "without the biggest day": res["strategy"]["chosen_without_big_day"],
           "always long without it": res["strategy"]["long_without_big_day"],
           "shuffled positions at least as good": sh["share_at_least"]}).round(3)"""),

("md", """* The daily gap to always long averages {{results.strategy.mean_diff_bp:.1f}} basis points with a t-statistic
  of {{results.strategy.t_diff:.2f}}, far from the 2 that would make it hard to explain as noise.
* One day carries much of it. On {{results.strategy.big_day}} QQQ rose {{results.strategy.big_day_y:.1%}} after 10:00
  and the forest was long. Without that day the rule makes {{results.strategy.chosen_without_big_day:+.1%}} and always
  long {{results.strategy.long_without_big_day:+.1%}}: the margin stays, the profit does not.
* Putting the forest's own long, short and flat days in random order beats it in
  {{results.strategy.shuffled.share_at_least:.0%}} of {{config.extension.permutation.draws:,}} shuffles. Two years of
  daily trades are too few for an R-squared of about 1% to show up clearly in profit."""),

("md", """## 9. A yearly walk-forward

One split is one draw. Here each model is refitted every January on all earlier years and tested on the year ahead,
from {{results.walk_forward.first_year}} to {{results.walk_forward.last_year}}. The linear model trades with the first
version's {{config.first_version.threshold:.2%}} band and the forest with the chosen {{results.model.threshold:.2%}}."""),

("code", """wf = {}
for yr in range(EXT["walk_forward"]["first_test_year"], test.index.max().year + 1):
    tr = table.loc[table.index < date(yr, 1, 1)]
    te = table.loc[(table.index >= date(yr, 1, 1)) & (table.index < date(yr + 1, 1, 1))]
    yh = M.Model("ols").fit(tr, tr["Y"]).predict(te)
    wf[yr] = M.r2_os(te["Y"], yh, np.zeros(len(te)))
assert sum(v > 0 for v in wf.values()) == res["walk_forward"]["n_beat_zero"]
tab("walk_forward")"""),

("code", """fig("walk_forward")"""),

("md", """The linear model beats zero in {{results.walk_forward.n_beat_zero}} of {{results.walk_forward.n_years}} years.
The forest beats zero in {{results.walk_forward_forest.n_beat_zero}}, and they are the last four: it lost to zero in
2019 to 2022, worst in {{results.walk_forward_forest.worst_year}} at {{results.walk_forward_forest.worst_r2:.1%}}, and
won in every year from 2023. Its rule beats always long in {{results.walk_forward_forest.n_strategy_beats_long}} of the
{{results.walk_forward_forest.n_years}} years. So the forest's edge shows up in recent years and not before them.
I chose it on 2023-2024 and it held in 2025-2026, but a model chosen in 2022 would have looked like a loser."""),

("md", """## 10. A check against intraday momentum

X1 is close to the predictor in Gao, Han, Li and Zhou (2018): the return from the previous close to the end of the
first half hour predicts the return of the last half hour. On SPY from 1993 to 2013 they report an R-squared of
{{targets.gao_2018.r2_last_half_hour:.1%}}. I run the same regression on QQQ, with Newey-West standard errors
({{config.extension.gao_check.hac_lags}} lags), on full-length sessions."""),

("code", """g, gdf = gao_check(bars, EXT)
same(g["t"], res["gao"]["t"])
pd.DataFrame({"all": {k: g[k] for k in ("slope", "t", "r2", "n")},
              **{k: v for k, v in g["by_half"].items()}}).round(4)"""),

("code", """fig("gao")"""),

("md", """Over {{results.gao.first_day}} to {{results.gao.last_day}} the slope is {{results.gao.slope:.3f}} with a
t-statistic of {{results.gao.t:.2f}} and an R-squared of {{results.gao.r2:.2%}}. Split in two, 2016-2020 has a positive
slope (t = {{results.gao.by_half.2016_2020.t:.2f}}, R-squared {{results.gao.by_half.2016_2020.r2:.1%}}) and 2021-2026 a
negative one (t = {{results.gao.by_half.2021_2026.t:.2f}}). The sign rule makes {{results.gao.timing_total:+.1%}} over
the whole sample before costs. Last half-hour momentum does not hold on QQQ in this decade, so the forest's use of X1
is not that effect under another name. It forecasts the whole afternoon from 10:00, not the last 30 minutes."""),

("md", """## 11. Y-hat and the trading strategy

Y-hat is the model's forecast, made at 10:00 AM CST from X1 to X5, of the return QQQ will earn from 10:00 to the
close that day. The model is the one chosen on the validation years, a random forest of
{{config.extension.models.forest.n_estimators}} trees, each at most {{results.model.chosen_depth}} levels deep with at least
{{config.extension.models.forest.min_samples_leaf}} days in every leaf, refitted on all earlier days.

The strategy, each trading day:

1. at 10:00 AM CST, compute X1 to X5 from that morning's bars and the VIX open;
2. compute Y-hat;
3. if Y-hat is above {{results.model.threshold:.2%}}, buy QQQ at 10:00; if below, sell it short;
4. close the position at the close.

On 17 February 2026 that meant buying at ${{results.example.p18:.2f}} and selling at ${{results.example.close:.2f}}.
On the test years it beat always long by {{results.strategy.mean_diff_bp:.1f}} basis points a day, which section 8
showed is not distinguishable from luck."""),

("md", """## 12. The claims

I wrote these claims into `config.yaml` and committed them before running any of the extension. The blind column says
whether my first version had already shown me the answer."""),

("code", """tab("claims")"""),

("md", """{{results.n_claims_hold}} of {{results.n_claims}} claims hold, and {{results.n_blind_hold}} of the
{{results.n_blind}} blind ones. c1 and c2 were not blind. Of the blind ones, I was right that the frozen model would
fail forward (c5), that the 14-day result is within luck (c6) and that the two price sources agree (c3). I was wrong
four times: the daily-open X5 tracks the exact one less closely than I expected (c4), the chosen model's test
R-squared is above the 0.5% I expected (c7), its rule beats always long (c8), and the Gao effect does not show on QQQ
(c9)."""),

("md", """## 13. Re-evaluation

This section reads the results against the brief, my first version and my proposal.

### What holds

The first version's design meets the brief: Y and the five features are all known at 10:00, three of them use the
8:30 to 10:00 prices, and each takes a different approach. Its code computes them correctly; Alpaca's bars give the
same values. Its caveat that 39 days is a small sample was right.

### What does not

Its result. The {{results.first_version.strategy_total:+.2%}} in 14 days is within the random range, and the fitted
model fails on {{results.yahoo_window.n_days}} later days. Its R-squared of {{targets.first_version_report.test_r2:.3f}}
was measured against a benchmark the model could not have known. The volatility sizing in its report is not in its
code. And the formulas for 17 February 2026 can be filled in after all.

### Why, in order

1. Y is mostly noise: its daily standard deviation is about {{results.data.table.sd_over_mean:.0f}} times its mean, and no feature correlates with it
   by more than {{results.data.corr_with_y.X1:.3f}}. Any honest R-squared will be near zero.
2. With 25 days for six coefficients, the first version's fit could only learn those days.
3. What signal there is, mostly in X1, is not a straight line, so linear and ridge models miss it and shallow trees
   find some of it.
4. That signal shows up only from 2023 on, so a single test window can flatter or bury it.
5. A rule that trades every day pays {{results.strategy.cost_per_year:.1%}} a year in costs at
   {{config.extension.cost_bps_per_side}} bp a side, which takes most of a small edge.

### What I got wrong

In the first version: the R-squared's benchmark, the missing sizing overlay, and reading 14 days as evidence. In this
rebuild, four blind predictions missed. I expected the chosen model to stay below 0.5% on the test years and its rule to
trail always long; the forest did neither, though its margin is not convincing. I expected the daily-open VIX to track the 10:00 VIX more closely.
I expected Gao et al.'s result to carry over to QQQ.

### Against my proposal"""),

("md", """| What I proposed or expected | What happened |
|---|---|
| The first version reproduces from its saved table (c1) | held: Y-hat gap {{results.first_version.yhat_gap:.0e}} |
| The sizing overlay is missing from its code (c2) | held |
| Alpaca and Yahoo prices agree within {{config.extension.price_check_tolerance:.2%}} (c3) | held: at most {{results.yahoo_window.entry_gap_max:.3%}} |
| The daily-open X5 tracks the exact X5 above 0.8 (c4) | failed: {{results.yahoo_window.x5_proxy_corr:.2f}} on {{results.yahoo_window.x5_proxy_n}} days |
| The frozen model fails on fresh days (c5) | held: R-squared {{results.yahoo_window.r2_zero:.1%}} |
| Random positions beat the first window more than 10% of the time (c6) | held: {{results.first_version.random.share_at_least:.1%}} |
| Test R-squared below 0.5% (c7) | failed: {{results.model.test.r2_zero:.2%}} |
| The strategy trails always long on the test years (c8) | failed: {{results.strategy.chosen.total:+.1%}} against {{results.strategy.always_long.total:+.1%}} |
| Gao et al.'s slope positive with t above 2 on QQQ (c9) | failed: t = {{results.gao.t:.2f}} |
| Ridge and a forest next to the linear model | done; the forest won validation and held on test |
| A yearly walk-forward | done; the forest beats zero only from 2023 |

### Changes after pre-registration

* Details the config left open: the threshold is the one with the best validation return after costs; the test
  models are refitted on train and validation together; a zero forecast gets no hit rate; the Gao check is also split
  at 2021.
* Extras, run after seeing the first results: the forest's permutation importance, five other forest seeds, the long
  and short legs, the result without the biggest day, the t-statistic of the daily gap, the shuffled-position test,
  the forest's own walk-forward, and the chosen model's Y-hat for 17 February 2026. No method or pass mark changed.

### Limitations

* X5 in the long sample is the daily-open VIX, a stand-in that correlates {{results.yahoo_window.x5_proxy_corr:.2f}}
  with the 10:00 value. Shuffling X5 does not lower the forest's validation score, so this matters little here.
* Fills at the exact 10:00 open and at the closing bar's close are optimistic. The cost is a flat
  {{config.extension.cost_bps_per_side}} bp a side, with no market impact or borrowing cost for the short side.
* Two test years and one large day: the result could move a lot with a third year.
* The validation years include 2023, when always long made {{results.walk_forward.long_2023:+.1%}} from 10:00 to the close,
  so a model chosen on them may favour long forecasts.

### If I took this further

* Forecast the sign with a classifier and size by the forecast's confidence, so quiet days are not traded.
* Replace X4, which adds nothing beyond X1, with a feature from outside QQQ, such as the futures basis or sector
  breadth at 10:00.
* Buy 5-minute VIX history so X5 can be tested as designed.
* Repeat the walk-forward with the threshold chosen inside each training window."""),

("md", """## 14. Wrap up

Can five features known at 10:00 AM CST predict QQQ's return from 10:00 to the close? A little, and only recently. On
17 February 2026 the inputs were real and the formulas work, and the first version's features are sound. Its result was
not: 14 days of profit is within luck, and its model failed on later weeks. Over ten years, a shallow forest on the
same features forecasts the afternoon slightly better than zero in 2023-2026, mostly from the opening range return.
After costs, its trading rule beat always long on the test years, but by a margin that random timing matches
{{results.strategy.shuffled.share_at_least:.0%}} of the time."""),

("md", """## References

* Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? Review of Financial Studies 21(4), 1509-1531.
* Gao, L., Han, Y., Li, S. Z. and Zhou, G. (2018). Market intraday momentum. Journal of Financial Economics 129(2), 394-414.
* Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703-708.
* Shah, C. (2023). A Hands-On Introduction to Machine Learning. Cambridge University Press. Chapters 4 (regression), 5 (decision trees and random forests) and 12 (designing and evaluating ML systems).
* Wilder, J. W. (1978). New Concepts in Technical Trading Systems. Trend Research.
* Data: Alpaca market data API (SIP 5-minute bars); Yahoo Finance (VIX daily and 5-minute bars, QQQ 5-minute bars)."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
