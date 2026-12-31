# Research log

One entry per commit, mistakes included.

## 1. First Python version (August 2026, commit 50d760a)

I wrote the homework up in Python with yfinance. Y was the return from the 10:00 AM CST price to the close, and the
five features were the opening range return, the volatility of the eighteen 5-minute returns before 10:00, the
morning's volume against its 10-day mean, a 14-period RSI on those 5-minute changes, and the 10:00 VIX as a z-score
against its last 20 days. Yahoo served 5-minute bars for the last 60 days only, so the script first showed that
17 February 2026 was unavailable, then built 39 days of features (23 June to 17 August 2026), fitted a linear
regression on 25 and traded the other 14 with a 0.15% threshold. It made +1.73% against -0.70% for always long, with a
test R-squared of 0.159.

What I did not see then. The R-squared was measured against the test days' own mean, which no forecaster has in
advance. Fourteen days with seven trades cannot separate a model from chance. The report described cutting position
size on turbulent mornings, and the code never did it. The RSI was called Wilder's but used simple averages. This
version is kept in `original_python/`.

## 2. Inputs recorded, extension pre-registered (30 December 2026, commit 3a71583)

Before running anything new I put the homework's inputs and the first version's choices in `config.yaml`, labelled as
recorded after submission. A test request showed that Alpaca's consolidated 5-minute bars cover 17 February 2026 and
go back to 2016, so the plan uses them for the long sample and keeps Yahoo for a check of the last 60 days. The VIX at
10:00 is not kept that long by any free source, so the long sample's X5 uses the VIX's daily open. Then I wrote nine
claims with a pass mark each; two (c1, c2) were not blind. `docs/proposal.md` lists the plan: the first version
reproduced and tested forward, a 2016-2022 / 2023-2024 / 2025-2026 split, zero and mean baselines with Campbell and
Thompson's out-of-sample R-squared, ridge and random forests, costs, the report's sizing overlay, a walk-forward and a
check of Gao et al. (2018). In the same commit the first version moved to `original_python/`.

## 3. Rebuild, long sample, models and checks (30 December 2026)

Data. 494,377 Alpaca bars, 214,669 of them inside the regular session over 2,763 days; 23 early closes and 6 days with
a missing bar. scikit-learn was not installed in my environment, so I added it (1.9.1).

Cross-checks. Refitting the first version's model on its saved feature table gives back its predictions to 2e-16 and
its +1.73% exactly. A unit test runs its own per-day feature functions and my vectorised ones on made-up bars and
gets the same values. Its code on today's Yahoo bars and my code on Alpaca agree on the 10:00 and closing prices within
0.022%, and on X1 to X4 with correlations of 0.986 or more. X3 agrees least because Yahoo's morning volume is a median
1.17 times Alpaca's.

Results. Random positions beat the first version's 14 days 12.8% of the time, and its frozen model scores -24% against
zero on 37 later days. On the long sample the linear model does not beat zero on validation; the depth-4 forest scores
1.61% on validation and 1.14% on test. After 1 bp a side its daily rule makes +8.8% on 2025-2026 against -5.2% for
always long, but the daily gap has t = 0.94 and shuffled positions match it 15.5% of the time. The Gao regression on
QQQ has t = 0.85. Five of nine claims hold, three of the seven blind ones.

Mistakes on the way, caught before publishing:

* My first draft said the 1 bp cost takes about ten points a year. Two basis points a day over 252 days is about 5%; the
  ten points is over the two test years. Both are now stored and rendered.
* I wrote that smaller positions on rough mornings "also shrink the days that paid" before checking. The stored check
  shows it for the one day that matters: on 9 April 2025 X2 was higher than on 99.5% of earlier days and the overlay cut
  the position to 26%.
* A draft said the frozen model was tested on "the next 37 days". They are November and December 2026, months after
  the first version's window, so the text says later days.
* A zero forecast had a "hit rate" of 0.2%, because sign(0) never matches. It now shows no hit rate.
* I added checks after seeing the forest win: the result without its biggest day, the shuffled-position test, five
  more seeds, the forest's own walk-forward and permutation importance. They are listed as extras in the notebook. The
  walk-forward is the important one: the forest beats zero only from 2023.

## 4. Wrong starting point, rebuilt from the submitted SPY version (31 December 2026)

Entries 1 to 3 started from the wrong file. The homework I submitted on 23 February 2026 was a SPY model, not the
QQQ script of entry 1: Y is the 10:00 to 10:30 AM return, the five features are the opening range position, an EMA
ratio, a volume surge, price acceleration and a volume-weighted close-location score, and Y-hat comes from a
logistic regression. I found the SPY report and script while sweeping my drives for coursework and confirmed that
this is what I handed in.

So I started over from the submission. `original_python/` now holds the submitted report (converted from Word, text
unchanged), the script and the dashboard it saved; the QQQ files stay in the history of commits 50d760a to 842f0e3.
Before running anything I rewrote `config.yaml`: the report's model and the script's settings are recorded after
submission, and the rebuild has eleven claims with pass marks, four of them not blind because the submitted files
already showed the answer (the script's F5 is the overnight gap, its Y ends at 10:35, the report's F5 is Chaikin
Money Flow, and SPY rose on 17 February while the script said short). `docs/proposal.md` and
`paper/targets.json` (the numbers on the submitted dashboard) were rewritten in the same commit.

## 5. Rebuild on 2016-2026 SPY bars (31 December 2026)

Data. 509,647 Alpaca SPY bars over all hours, 214,755 inside the regular session over 2,764 days, 23 of them early
closes. Five days drop out, leaving 2,759: the first has no prior session, 2 February 2016 misses a bar after 10:00, and 9,
12 and 16 March 2020 each miss two morning bars, the circuit-breaker halts.

The submitted run. I imported the script unchanged and gave it the Alpaca bars for the window its Yahoo download
covered on 23 February. It lands on the same 10:00 price for 17 February ($678.61), F1, F2 and F4 within 1.2%, F3
within 7% and the same SHORT call (Y-hat 0.267 against 0.279). It finds 33 training days where the Yahoo run had 31.

Results. On 2025-2026 the report's model has an AUC of 0.454, and refitted every January it beats 0.5 in one year of
eight. Y-hat never left 0.38 to 0.57 on the test years, so the report's thresholds traded once in 500 days; the rule I
wrote down in advance moved the test to 0.52 / 0.48, where 50 trades averaged -3.7 bp after costs. Nine of eleven
claims hold, six of the seven blind ones. c3 (F5 is Chaikin Money Flow within 0.001) fails on its pass mark: the
largest gap is 0.0018 on 24 November 2017, from the 0.0001 in the report's denominator. c10 fails because the 0.20%
stop helped the losing trades, by 8 bp a trade.

Added after the first run, and labelled as such in the notebook: a constant 0.5 forecast, because the pre-registered
constant (the training up share, 0.553) is beaten on test only because 2025-2026 had fewer up days; Hanley and McNeil
standard errors for the AUCs; and the diagnostics that explain c3. None changes a claim.

Mistakes on the way, caught before publishing:

* My first draft of the notebook said the 17 February short "lost -0.20%", a double negative; it now says returned.
* I wrote that all twelve validation log losses sit within 0.001 of each other. The spread is 0.0012, so the text says
  0.002.
* The first figure of the feature bins had overlapping panel titles and 2.5-point ticks labelled to whole percents,
  which made two ticks read the same. Both fixed.
* I wrote "every feature leaned down" on 17 February. F3 is a volume ratio with no direction, so the text says the four
  price features.

## 6. Dollar amounts no longer read as math (31 December 2026)

Jupyter and GitHub's notebook viewer read two dollar amounts in the same paragraph as the two ends of a formula,
so the words between them came out in math italics with the spaces gone. `tools/make_notebook.py` now writes each
amount with an escaped sign (`\$`), leaving code and any paragraph with real math alone. Only the markdown text
changed; the code cells and their outputs are the ones already executed, and `--check` still passes.
