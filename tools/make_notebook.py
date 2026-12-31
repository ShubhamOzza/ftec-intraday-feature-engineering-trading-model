"""Write notebooks/SPY_10AM_Model.ipynb (executed afterwards with nbconvert).

Every feature, model and backtest runs live from the cached bars in data/. Numbers in the prose are {{tokens}} filled
from reports/results.json, paper/targets.json and config.yaml by tools/render.py, so no result is typed by hand; check
cells confirm the live numbers equal the stored ones.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "SPY_10AM_Model.ipynb"

CELLS = [
("md", """# Can five features known at 10:00 AM CST tell whether SPY rises over the next 30 minutes?

Assignment 3 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for an algorithmic trading model that decides at
10:00 AM CST from 5-minute data: a target Y, five features and a forecast Y-hat, each in plain English with its formula
as of 17 February 2026, and a trading strategy built on the forecast. I submitted a SPY model on 23 February 2026. Its
report and the script I ran are unchanged in `original_python/`. This notebook rebuilds that model from the report's
own formulas on {{results.data.table.n_days:,}} days of consolidated 5-minute bars, checks the script against the
report, and tests the model the way the class notes test any classifier: a training sample, an in-time validation
sample and an out-of-time test sample.

The answer is no. The script and the report describe two different models, and neither one finds anything. On
2025-2026 the report's model ranks up days below a coin toss (AUC {{results.model.report_test.auc:.3f}}), its Y-hat
almost never leaves the band between 0.40 and 0.60, and the trades it does make lose money after costs.

Main results.

* On 17 February 2026 SPY was ${{results.example.entry:.2f}} at 10:00 and ${{results.example.exit:.2f}} at 10:30, so Y
  was {{results.example.Y:+.3%}}. The submitted script said SHORT with a Y-hat of {{targets.submitted.y_hat:.3f}}; the
  short's 0.20% stop was hit, so the trade returned {{results.example.short_return:.2%}}.
* The script does not compute the report's F5. Its F5 is the overnight gap, and its Y runs to 10:35, not 10:30.
* The report's F5, sold as the new idea, is Chaikin Money Flow over the 18 morning bars (correlation
  {{results.code.f5_cmf_corr:.6f}}).
* Out-of-time AUC on 2025-2026: {{results.model.report_test.auc:.3f}} for the report's features,
  {{results.model.code_test.auc:.3f}} for the script's. Refitted every January from 2019, the report's model has an
  AUC above 0.5 in {{results.walk_forward.n_auc_above_half}} of {{results.walk_forward.n_years}} years.
* The report's 0.60 / 0.40 thresholds traded {{results.strategy.report_thresholds.n_trades}} of
  {{results.split.test.n}} test days. With {{results.strategy.used_hi:.2f}} / {{results.strategy.used_lo:.2f}} instead,
  the strategy made {{results.strategy.main.n_trades}} trades averaging {{results.strategy.main.mean_bp:+.1f}} bp each
  after {{config.extension.cost_bps_per_side}} bp a side; random placements of the same trades did at least as well
  {{results.strategy.shuffle.share_at_least:.0%}} of the time.
* {{results.n_claims_hold}} of the {{results.n_claims}} claims I wrote down before running anything hold, and
  {{results.n_blind_hold}} of the {{results.n_blind}} blind ones."""),

("md", """## 0. Setup

The code is in `src/tenam/`. This cell loads `config.yaml`, the stored results in `reports/results.json` (written by
`python -m tenam.run_all`), the numbers on the submitted dashboard in `paper/targets.json`, and three helpers: one
shows a stored table, one a stored figure, and one checks that a number computed here equals the stored one."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from tenam import data, features as F, models as M
from tenam.config import load_config
from tenam.run_all import code_facts, split, strat

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
targets = json.loads((ROOT / "paper" / "targets.json").read_text(encoding="utf-8"))
HW, SUB, EXT = cfg["homework"], cfg["submitted_code"], cfg["extension"]
REP = HW["report"]
COST = EXT["cost_bps_per_side"]
FEATS = F.FEATURES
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
   each take a different approach, and include something new;
4. define Y-hat in plain English and build a trading strategy on it.

My report (`original_python/report.md`) chose SPY and these definitions, where C(t) is the price at time t, taken as
the close of the 5-minute bar that ends at t:

| | Report definition | Plain English |
|---|---|---|
| Y | C(10:30) / C(10:00) - 1 | the 30-minute return after the decision |
| F1 | (C(10:00) - morning low) / (morning high - morning low) | where 10:00 sits in the 8:30-10:00 range |
| F2 | EMA(5) / EMA(20) - 1 on 5-minute closes | short trend against a longer one |
| F3 | volume of the last 3 bars / average volume of the 15 before | is volume picking up into 10:00 |
| F4 | last 10-minute return minus the 10 minutes before | is momentum speeding up |
| F5 | sum of (2 bp - 1) x volume / sum of volume, bp = where each bar closed in its range | did buyers win the bars, weighted by volume |
| Y-hat | logistic regression P(Y > 0) | the chance SPY rises by 10:30 |
| Strategy | long above 0.60, short below 0.40, exit at 10:30, stop at 0.20% | trade only clear leans |

The script (`original_python/spy_trading_model.py`) downloaded the last 58 days of Yahoo 5-minute bars, fitted the
logistic regression on {{targets.submitted.n_train_days}} days, and printed SHORT for 17 February with a Y-hat of
{{targets.submitted.y_hat:.4f}}. Its saved dashboard shows a cross-validated accuracy of
{{targets.submitted.cv_mean:.3f}} and an in-sample backtest. Reading it again now, I see three problems. 31 days is
far too few to fit and test anything. Accuracy below 0.5 already said the model had no skill. And the backtest
traded the same days the model was fitted on, with no stop and no costs.

What I change, and why:

| Step | Submitted | This rebuild | Why |
|---|---|---|---|
| Data | 58 days of Yahoo bars | {{results.data.table.n_days:,}} days of Alpaca SIP bars, 2016-2026 | enough days to fit, choose and test |
| Features | the script's code | the report's formulas, and the script's set as a comparison | the report is what I submitted as the design |
| Split | 5-fold time-series CV inside 31 days | train 2016-2022, validation 2023-2024, test 2025-2026 | an out-of-time test sample, as in Chapter 15 of the class notes |
| Model choice | C = 1 fixed | C chosen on validation log loss | cross entropy is the loss logistic regression minimises (Chapter 7) |
| Scores | accuracy | AUC, log loss, Brier, accuracy, against constant forecasts | accuracy depends on a threshold, AUC does not (Chapter 10) |
| Backtest | in-sample, no stop, no cost | test years only, the report's stop, 1 bp a side, random-day placebo | the strategy as specified, on days the model never saw |"""),

("md", """## 2. The data

The cell below loads the cached Alpaca bars (the download code is `data.alpaca_bars`; it needs the two key variables
named in `config.yaml` only when `data/` is empty) and builds one row per day with `features.day_table`. A day is
kept only if it has all eighteen bars from 8:30 to 9:55, the six bars from 10:00 to 10:25 and two bars of the prior
session, which EMA(20) needs."""),

("code", """bars, meta = data.alpaca_bars(cfg)
prof = data.profile_bars(bars)
t = F.day_table(bars, REP["bp_epsilon"])
print(meta["source"], "| retrieved", meta["retrieved_utc"][:10])
print({k: prof[k] for k in ("n_days", "first_day", "last_day", "n_short_days", "n_zero_volume", "n_bad_hilo")})
print("days with features:", len(t), "| share of days with Y > 0:", round(t["up"].mean(), 4))
print("Y in basis points:", (t["Y"].describe()[["mean", "std", "min", "50%", "max"]] * 1e4).round(2).to_dict())
same(len(t), res["data"]["table"]["n_days"])
same(t["up"].mean(), res["data"]["table"]["share_up"])"""),

("md", """There are {{results.data.bars.n_days:,}} sessions from {{results.data.bars.first_day}} to
{{results.data.bars.last_day}}, {{results.data.bars.n_early_close}} of them early closes, with no zero-volume bars and
no bar whose high is below its open or close. {{results.data.table.n_dropped}} days drop out:
{{results.data.table.dropped.0}}, which has no prior session; {{results.data.table.dropped.1}}, which misses a bar
after 10:00; and {{results.data.table.dropped.2}}, {{results.data.table.dropped.3}} and
{{results.data.table.dropped.4}}, which each miss two morning bars, the days in March 2020 when the market-wide circuit
breaker halted trading soon after the open. That leaves {{results.data.table.n_days:,}} days.

Y is small. Its standard deviation is {{results.data.table.y_sd_bp:.1f}} basis points and its median size is
{{results.data.table.y_abs_median_bp:.1f}} bp, against a cost of {{config.extension.cost_bps_per_side}} bp each way.
SPY rose over the half hour on {{results.data.table.share_up:.1%}} of days, so a model has to beat that base rate, not
50%."""),

("md", """## 3. Reading the script against the report

Before running anything I compared the two files line by line. The cell below reads the script's own source for its
F5 and Y blocks, then measures on all {{results.data.table.n_days:,}} days how far the script's versions are from the
report's."""),

("code", """src = (ROOT / "original_python" / "spy_trading_model.py").read_text(encoding="utf-8")
facts = code_facts(src)
print(facts)
print(src[src.index("# ── F5"):src.index("# ── Y")].strip())
both = t.dropna(subset=["Y_1035"])
print("corr(Y to 10:30, Y to 10:35):", round(np.corrcoef(both["Y"], both["Y_1035"])[0, 1], 4),
      "| same sign:", round((np.sign(both["Y"]) == np.sign(both["Y_1035"])).mean(), 4))
print("corr(report F5, script F5 = gap):", round(np.corrcoef(t["F5"], t["gap"])[0, 1], 4))
same(np.corrcoef(both["Y"], both["Y_1035"])[0, 1], res["code"]["y_vs_y1035_corr"])"""),

("md", """Four differences, two of which change the model.

1. The script's F5 is the overnight gap, the 8:30 open against the prior close. The report's volume-weighted price
   pressure is never computed. The two have a correlation of {{results.code.f5_gap_corr:+.3f}}, so they are unrelated.
2. The script's Y takes the close of the bar stamped 10:30, which closes at 10:35. The two targets agree in sign on
   {{results.code.y_sign_agree:.0%}} of days, so the script trained on a different label for the rest.
3. Only eighteen bars exist from 8:30 to 9:55, so the script's EMA(20) is an 18-bar EMA. The report says the 20 most
   recent closes, which reach two bars into the previous afternoon; I follow the report. The report's bar ranges for
   the EMAs (9:15 to 9:55, 8:35 to 9:55) count 9 and 17 bars, so they were wrong as written.
4. The report's F3 formula, three bars' volume over the average bar, is about 3 on an ordinary morning, while its text
   says 1.0 is average. The script divides by 3, which matches the text. A logistic regression on standardised
   features gives the same forecasts either way, so I keep the report's formula and note the scale."""),

("md", """## 4. Rerunning the submitted script on Alpaca bars

The Yahoo download the script made on 23 February is gone, and Yahoo no longer serves 5-minute bars from that far
back. So I import the script unchanged, give its functions the Alpaca bars for the window its download would have
covered (it clamps the start to 58 days before the run date in UTC), and compare with the saved dashboard."""),

("code", """rerun = M.submitted_run(bars, SUB, str(HW["example_date"]))
print(rerun["window_start"], "to", rerun["window_end_excl"], "| training days", rerun["n_train_days"],
      rerun["first_day"], "to", rerun["last_day"])
same(rerun["example"]["Y_hat"], res["rerun"]["example"]["Y_hat"])
tab("rerun")"""),

("md", """The rerun lands on the same 10:00 price, ${{results.rerun.example.C_1000:.2f}}, and on F1, F2 and F4 within
{{results.rerun.rel_gap.F4:.1%}}. F3 is {{results.rerun.rel_gap.F3:.1%}} away, which fits a volume ratio taken from
two different feeds. The script saw {{targets.submitted.n_train_days}} training days on Yahoo and
{{results.rerun.n_train_days}} on Alpaca; two days were missing or incomplete in Yahoo's pull, and I can no longer tell
which. The rerun still says SHORT, with a Y-hat of {{results.rerun.example.Y_hat:.3f}} against the submitted
{{targets.submitted.y_hat:.3f}}, and its cross-validated accuracy is again {{results.rerun.cv_mean:.3f}}, from
different folds ({{results.rerun.cv_folds.0:.1f}}, {{results.rerun.cv_folds.1:.1f}}, {{results.rerun.cv_folds.2:.1f}},
{{results.rerun.cv_folds.3:.1f}}, {{results.rerun.cv_folds.4:.1f}}). Each fold scores five days, so one day moves a
fold by 0.2. The submission is reproduced; the next sections show it had nothing to find."""),

("md", """## 5. 17 February 2026, by the report's formulas

This is the part of the brief my submission answered with formulas only. The cell computes every input for that day
from the bars, the way the report defines them."""),

("code", """ex = t.loc[pd.Timestamp(str(HW["example_date"])).date()]
print(ex[FEATS + ["gap", "entry", "exit", "Y", "high_after"]].round(6).to_dict())
for k in FEATS + ["Y"]:
    same(ex[k], res["example"][k])
tab("example")"""),

("code", """fig("example")"""),

("md", """At 10:00 SPY was ${{results.example.entry:.2f}}, {{results.example.F1:.0%}} of the way up the morning's range.
The short EMA sat below the long one (F2 {{results.example.F2:+.5f}}), the last three bars traded about two-thirds of
an average bar each (F3 {{results.example.F3:.2f}} on the report's scale, where 3 is average), the last ten minutes had
slowed against the ten before (F4 {{results.example.F4:+.5f}}), and the morning's bars closed slightly toward their
lows on volume (F5 {{results.example.F5:+.3f}}). The four price features all leaned down, and the script shorted.

SPY then rose. It was ${{results.example.exit:.2f}} at 10:30, so Y was {{results.example.Y:+.3%}}. The short's stop at
${{results.example.stop_short:.2f}} was touched within ten minutes (the high after 10:00 was
${{results.example.high_after:.2f}}), so under the report's rules the trade returned {{results.example.short_return:.2%}}
instead of {{results.example.short_return_no_stop:.2%}}. The dashboard's "+0.461%" is the script's Y to 10:35."""),

("md", """## 6. Is F5 new? A check against Chaikin Money Flow

The report says few features combine price and volume bar by bar and calls F5 the innovative feature. Chaikin Money
Flow, a standard indicator, takes each bar's close location ((C - L) - (H - C)) / (H - L), which is exactly 2 bp - 1,
weights it by volume and divides by total volume. Over the same eighteen bars the two can differ only through the
0.0001 the report adds to the denominator."""),

("code", """gap = (t["F5"] - t["cmf"]).abs()
print("corr:", round(np.corrcoef(t["F5"], t["cmf"])[0, 1], 7), "| median gap", round(gap.median(), 6),
      "| max gap", round(gap.max(), 6), "on", gap.idxmax(), "| share of days above 0.001", round((gap > 0.001).mean(), 4))
same(gap.max(), res["code"]["f5_cmf_max_gap"])"""),

("md", """F5 is Chaikin Money Flow: the correlation is {{results.code.f5_cmf_corr:.6f}} and the median gap
{{results.code.f5_cmf_median_gap:.5f}}. My claim c3 still {{results.claims.c3_f5_is_chaikin?holds|fails}}, because I
set its pass mark at a largest gap below 0.001 and the largest is {{results.code.f5_cmf_max_gap:.4f}}, on
{{results.code.f5_cmf_max_day}}, a quiet half day when the bars spanned a few cents and the 0.0001 mattered. Only
{{results.code.share_days_gap_over_001:.1%}} of days pass 0.001, and the largest gap is
{{results.code.max_gap_in_f5_sd:.1%}} of F5's standard deviation. There are {{results.code.n_zero_range_bars}}
zero-range bars, so the case where the 0.0001 would turn a flat bar into full selling never arises. The pass mark was
too tight; the feature is not new."""),

("md", """## 7. Profiling the features on the training years

Everything in this section uses 2016-2022 only, so nothing about the later years leaks into the choices. For each
feature, the share of up days in each fifth of its range, and its AUC used alone as a score (0.5 is no
information)."""),

("code", """S = split(t, EXT)
tr, va, te = S["train"], S["validation"], S["test"]
print({k: (len(v), str(v.index.min()), str(v.index.max()), round(v["up"].mean(), 4)) for k, v in S.items()})
print(tr[FEATS + ["gap"]].corr().round(2))
tab("profile")"""),

("code", """fig("bins")"""),

("md", """No feature sorts the days. Used alone, the six scores have AUCs between
{{results.univariate_auc.F4:.3f}} and {{results.univariate_auc.F3:.3f}}, and the quintile bars move up and down without
a pattern, inside a few points of the {{results.split.train.share_up:.1%}} base rate. F1, F2 and F5 also overlap:
F1 correlates {{results.corr.f1_f2:.2f}} with F2 and {{results.corr.f1_f5:.2f}} with F5, because all three measure
whether the morning went up. The report's rule that each feature takes a different approach is met in the formulas
but not in the data."""),

("md", """## 8. Fitting the logistic regression and choosing C on validation

The model is the submitted one: standardised features, a logistic regression with balanced class weights. The only
choice is the regularisation strength C, picked by log loss on 2023-2024 from {{config.extension.model.C_grid}}. I fit
three feature sets: the report's five, the script's five (with the gap as F5), and F1 to F4 alone."""),

("code", """chosen = {}
for name, cols in EXT["feature_sets"].items():
    ll = {C: M.scores(va["up"], M.logit(C, EXT).fit(tr[cols], tr["up"]).predict_proba(va[cols])[:, 1])["log_loss"]
          for C in EXT["model"]["C_grid"]}
    chosen[name] = min(ll, key=ll.get)
print(chosen)
assert chosen == res["chosen_C"]
tab("val_grid")"""),

("md", """The validation picks the strongest shrinkage for the report's features (C = {{results.chosen_C.report}}) and for F1 to
F4 (C = {{results.chosen_C.four}}), which is what a model does when the features carry no signal: it pulls every
coefficient toward zero. All twelve log losses sit within 0.002 of each other, near 0.693, the log loss of a coin."""),

("md", """## 9. Scores on validation and test

Each model against two constant forecasts: the training share of up days ({{results.model.base_rate:.3f}}), which I
pre-registered, and 0.5, which I added after the first run for the reason given below."""),

("code", """m_rep = M.logit(chosen["report"], EXT).fit(tr[FEATS], tr["up"])
p_te = m_rep.predict_proba(te[FEATS])[:, 1]
sc = M.scores(te["up"], p_te)
print({k: round(v, 4) for k, v in sc.items()})
same(sc["auc"], res["model"]["report_test"]["auc"])
tab("models")"""),

("code", """fig("calibration")"""),

("md", """On the test years the report's model has an AUC of {{results.model.report_test.auc:.3f}}, a z-score of
{{results.model.report_test_auc_z:.1f}} against 0.5 with Hanley and McNeil's standard error
({{results.model.report_test_auc_se:.3f}}). That is weak evidence that the features point the wrong way. The script's set scores {{results.model.code_test.auc:.3f}} and F1 to F4 alone
{{results.model.four_test.auc:.3f}}.

The report's model beats the pre-registered constant on test by
{{results.model.report_test_ll_gain:.4f}}, but only because balanced class weights centre Y-hat on 0.5 (its mean on test
is {{results.model.report_test_mean_p:.3f}}) and 2025-2026 had fewer up days ({{results.split.test.share_up:.1%}})
than 2016-2022 ({{results.split.train.share_up:.1%}}). Against a constant 0.5 the saving is
{{results.model.report_test_ll_vs_half:+.4f}}, so the model does worse than not forecasting at all. The left panel shows the other problem: Y-hat ranges
only from {{results.model.report_test.p_min:.3f}} to {{results.model.report_test.p_max:.3f}}, with a standard deviation
of {{results.model.report_test.p_sd:.3f}}. The right panel shows that within that band a higher Y-hat does not mean
more up days.

F5 does not help either. Adding it to F1 to F4 changes the validation AUC by {{results.model.f5_adds_val_auc:+.3f}}."""),

("md", """## 10. The report's strategy

Long above 0.60, short below 0.40, exit at 10:30 or at the 0.20% stop, 1 bp a side. On validation, first, for a range
of threshold pairs; I did not choose a pair from this table, it is there to show how often each one trades."""),

("code", """tab("thresholds_val")"""),

("md", """The report's 0.60 / 0.40 pair traded on {{results.strategy.val_trades.t60}} validation days and the 0.55 / 0.45 pair on
{{results.strategy.val_trades.t55}}. My pre-registered rule says that if the report's pair trades fewer than
{{config.extension.min_test_trades}} test days, the strategy test uses the first wider pair that reaches that count."""),

("code", """hi, lo = res["strategy"]["used_hi"], res["strategy"]["used_lo"]
main = strat(te, p_te, hi, lo, REP["stop"], COST)
nostop = strat(te, p_te, hi, lo, None, COST)
print("report pair trades:", strat(te, p_te, REP["long_above"], REP["short_below"], REP["stop"], COST)["n_trades"],
      "| used", hi, lo, "| trades", main["n_trades"], "| mean bp", round(main["mean_bp"], 2),
      "| without stop", round(nostop["mean_bp"], 2))
same(main["mean_bp"], res["strategy"]["main"]["mean_bp"])
tab("strategy_test")"""),

("code", """fig("test")"""),

("md", """The report's thresholds traded on {{results.strategy.report_thresholds.n_trades}} of {{results.split.test.n}} test
days, so the rule moved to {{results.strategy.used_hi:.2f}} / {{results.strategy.used_lo:.2f}}. That made
{{results.strategy.main.n_trades}} trades ({{results.strategy.main.n_long}} long, {{results.strategy.main.n_short}}
short), won {{results.strategy.main.hit:.0%}} of them and averaged {{results.strategy.main.mean_bp:+.2f}} bp after
costs, for {{results.strategy.main.total:+.1%}} over the two years. Placing the same longs and shorts on random test
days does at least as well {{results.strategy.shuffle.share_at_least:.0%}} of the time.

Two things went the other way from what I expected. Always long lost {{results.strategy.always_long.total:.1%}} over
the test years, a mean of {{results.strategy.always_long_gross_bp:+.2f}} bp a day before costs, so the 10:00 to 10:30
window in 2025-2026 drifted down slightly and 2 bp of round-trip cost turned that into a steady loss. And the stop
helped. Without it the same trades average {{results.strategy.no_stop.mean_bp:+.2f}} bp, so the stop added
{{results.strategy.stop_effect_bp:+.1f}} bp a trade, and my claim c10 that it would hurt
{{results.claims.c10_stop_hurts?holds|fails}}. A 0.20% move inside half an hour is common for SPY: a long's stop was
touched on {{results.strategy.stop_touch_long:.0%}} of test days and a short's on
{{results.strategy.stop_touch_short:.0%}}. With trades that are right about a third of the time, cutting the losers
early saved more than it cost on the winners, but with {{results.strategy.main.n_trades}} trades this is not a finding
I would build on."""),

("md", """## 11. Walk-forward, 2019-2026

One test window can be unlucky, so I refit the report's model every January on all earlier days (C fixed at the
validated {{results.chosen_C.report}}) and score the next year. The years 2023-2024 helped choose C, so they are not
fully clean."""),

("code", """tab("walk_forward")"""),

("code", """fig("walk_forward")"""),

("md", """The AUC is above 0.5 in {{results.walk_forward.n_auc_above_half}} of {{results.walk_forward.n_years}} years and
ranges from {{results.walk_forward.auc_min:.3f}} to {{results.walk_forward.auc_max:.3f}}. Pooling all
{{results.walk_forward.pooled_n:,}} out-of-sample days gives {{results.walk_forward.pooled_auc:.3f}}, a z-score of
{{results.walk_forward.pooled_z:.1f}} against 0.5. Each refit learns small coefficients from the past that do not carry
into the next year; if anything they tend to flip."""),

("md", """## 12. Y-hat for 17 February 2026 from the long sample

The brief asks for Y-hat as of 17 February. Fitted on all {{results.example.n_days_asof:,}} earlier days with the
report's features, the model gives the number below."""),

("code", """a = t.loc[t.index < pd.Timestamp(str(HW["example_date"])).date()]
p = M.logit(res["chosen_C"]["report"], EXT).fit(a[FEATS], a["up"]).predict_proba(t.loc[[ex.name], FEATS])[:, 1][0]
print(round(p, 4))
same(p, res["example"]["p_asof"])"""),

("md", """Y-hat is {{results.example.p_asof:.3f}}, so the strategy would have stayed out ({{results.example.signal_asof}}).
With ten years of data the same features that pushed a 31-day fit to {{targets.submitted.y_hat:.2f}} say almost
nothing. The submitted short came from fitting six coefficients to 31 days."""),

("md", """## 13. The claims

Written into `config.yaml` and committed before any of this ran. "Blind" means the submitted files had not already
shown me the answer."""),

("code", """tab("claims")"""),

("md", """## 14. Re-evaluation

### What holds

The submitted run reproduces on a second data feed, and the reading of the script is confirmed by its own source: its
F5 is the gap and its Y ends at 10:35 (c1, c2, c4, c5). Under the report's rules the 17 February short lost (c6). On
2025-2026 the report's model has an AUC below 0.53 (c7), its thresholds almost never trade (c8), the trades it makes
lose after costs (c9), and F5 adds nothing to F1 to F4 (c11).

### What does not, and why, in order of importance

1. There is no signal. Five features built from one morning of SPY bars do not tell whether the next half hour goes
   up, in any year from 2019 to 2026. That decides everything else.
2. With no signal, a regularised logistic regression returns probabilities near the base rate, so thresholds of 0.60
   and 0.40 are almost never reached. The strategy as specified does not trade.
3. c10 fails. The 0.20% stop helped the losing trades in the test years, against my expectation that stops in a short
   window cut winners more than losers.
4. c3 fails on its pass mark only. F5 is Chaikin Money Flow; the 0.0001 in the denominator moves it by at most
   {{results.code.f5_cmf_max_gap:.4f}}.

### What I got wrong in the submission

* The code did not implement the report. Two of the six definitions (F5 and Y) differ, and nothing in the script or
  the report checks one against the other.
* I called F5 new without checking. It is a known indicator.
* The report's own formulas for the EMAs and F3 do not match its descriptions.
* I read a 31-day fit with a cross-validated accuracy of 0.48 as a model, and a backtest on the training days as a
  result.

### Against my proposal

The proposal expected weak results and planned for them: the out-of-time test, the constant baselines, the shuffle and
the walk-forward all ran as written. I did not expect the threshold problem to be this complete, and I did not plan a
constant 0.5 baseline.

### Changes after pre-registration

* A constant 0.5 forecast, added to the scores because the pre-registered constant is beaten on test only by the
  shift in the up share.
* Hanley and McNeil standard errors for the test AUC and a pooled walk-forward AUC, to say how far below 0.5 the AUCs
  are.
* Diagnostics for c3 (the day with the largest gap, the share of days above 0.001, the count of zero-range bars),
  added after the claim failed.
* None of these changes a claim's pass mark or result.

### The ML life cycle, checked

| Stage | Where |
|---|---|
| Problem and target | Section 1; Y and the trade follow the report |
| Data and profiling | Sections 2 and 7, training years only for every choice |
| Features | Sections 3, 5 and 6, the report's formulas with the script's as a comparison |
| Split | train 2016-2022, validation 2023-2024, test 2025-2026, and a walk-forward |
| Model and tuning | Section 8, C on validation log loss |
| Evaluation | Sections 9 to 11, against constant forecasts and random placements, with costs and the stop |
| Deployment check | Section 12, the 17 February decision from the long sample |

### If I took this further

* Change the target. A 30-minute direction is close to a coin, while the size of the move is far more predictable
  from the morning, and a strategy could size positions with it.
* Add information that is not in SPY's own bars, such as overnight futures, the VIX at 10:00 or scheduled news.
* Drop class balancing, or calibrate the probabilities, before using fixed thresholds like 0.60 and 0.40."""),

("md", """## 15. Wrap up

Can five features known at 10:00 AM CST tell whether SPY rises over the next 30 minutes? Not these five. On 17
February 2026 the four price features leaned down and SPY rose {{results.example.Y:+.2%}} by 10:30. Over
{{results.data.table.n_days:,}} days the five features rank up days no better than chance, the report's thresholds are
almost never reached, and the trades a looser rule makes lose after costs. The submission's SHORT call came from 31
days of fitting, and its code did not match its report."""),

("md", """## References

* Machine Learning for Business, FTEC 6V96 class notes, UT Dallas, Spring 2026. Chapter 7 (logistic regression and cross entropy), Chapter 10 (performance metrics, AUC), Chapter 15 (train, validation and out-of-time test samples; regularisation).
* Hanley, J. A. and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143(1), 29-36.
* Data: Alpaca market data API v2, consolidated (SIP) 5-minute bars for SPY, 2016-2026."""),
]


CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs)
    are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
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
