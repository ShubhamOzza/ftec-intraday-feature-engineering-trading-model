"""Run every step and write reports/results.json, the tables and the figures.

    cd src && python -m tenam.run_all
"""
from __future__ import annotations

import importlib.util
import inspect
import json
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import data, features as F, figures, models as M
from .config import ROOT, load_config, path
from .features import FEATURES


def _first_version_module():
    """Import my first version's script as a module (its main() only runs when executed directly)."""
    p = ROOT / "original_python" / "Cross_Asset_Regime_Features_for_a_10AM_QQQ_Trading_Model.py"
    spec = importlib.util.spec_from_file_location("first_version", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FV_COLS = {"X1_opening_range_return": "X1", "X2_opening_window_volatility": "X2", "X3_relative_morning_volume": "X3",
           "X4_rsi_14": "X4", "X5_vix_regime_zscore": "X5"}


def first_version_check(cfg: dict) -> dict:
    """Refit the first version's model on its saved feature table and compare with its saved outputs."""
    fv = cfg["first_version"]
    t = data.first_version_tables()
    table = t["feature_table"].rename(columns=FV_COLS)
    n = len(table)
    n_train = max(int(n * fv["train_fraction"]), 5)
    train, test = table.iloc[:n_train], table.iloc[n_train:].copy()
    model = M.Model("ols").fit(train, train["Y"])
    yhat = model.predict(table)
    saved = t["predictions_table"]["Y_hat"].to_numpy()
    test["Y_hat"] = yhat[n_train:]
    test["position"] = M.positions(test["Y_hat"], fv["threshold"])
    strat = M.strategy(test["Y"], test["position"])
    bt = t["strategy_backtest"]
    out = {
        "n_days": n, "n_train": n_train, "n_test": n - n_train,
        "first_day": str(table["date"].iloc[0]), "last_day": str(table["date"].iloc[-1]),
        "test_first_day": str(test["date"].iloc[0]),
        "yhat_gap": float(np.max(np.abs(yhat - saved))),
        "position_mismatches": int(np.sum(test["position"].to_numpy() != bt["position"].to_numpy())),
        "strategy_total": float(np.prod(1 + strat) - 1), "long_total": float(np.prod(1 + test["Y"]) - 1),
        "saved_strategy_total": float(bt["strategy_equity"].iloc[-1] - 1),
        "saved_long_total": float(bt["buy_hold_equity"].iloc[-1] - 1),
        "n_trades": int(np.sum(test["position"] != 0)),
        "n_long": int(np.sum(test["position"] > 0)), "n_short": int(np.sum(test["position"] < 0)),
        "n_trades_right": int(np.sum((test["position"] != 0) & (np.sign(test["position"]) == np.sign(test["Y"])))),
        "test_r2_in_sample_form": float(1 - np.sum((test["Y"] - test["Y_hat"]) ** 2) /
                                        np.sum((test["Y"] - test["Y"].mean()) ** 2)),
        "test_r2_zero": M.r2_os(test["Y"], test["Y_hat"], np.zeros(len(test))),
        "test_r2_train_mean": M.r2_os(test["Y"], test["Y_hat"], np.full(len(test), train["Y"].mean())),
        "test_mae": float(np.mean(np.abs(test["Y"] - test["Y_hat"]))),
        "coefs": model.coefs,
    }
    out["total_gap"] = abs(out["strategy_total"] - out["saved_strategy_total"])
    # the report's sizing overlay: is X2 used anywhere in the code that turns Y-hat into a return?
    src = inspect.getsource(_first_version_module().fit_model_and_backtest)
    trade_part = src[src.index("def position"):]
    out["overlay_in_code"] = "X2" in trade_part
    out["strategy_line"] = 'test["strategy_return"] = test["position"] * test["Y"]'
    out["strategy_line_present"] = out["strategy_line"] in src
    return out, model, test


def yahoo_window(cfg: dict, fv_model, alp_feats: pd.DataFrame) -> dict:
    """The first version's own code on Yahoo's last 60 days, its model frozen; and Yahoo against Alpaca."""
    fvm = _first_version_module()
    q, _ = data.yahoo_5m(cfg, "QQQ")
    v, vmeta = data.yahoo_5m(cfg, "^VIX")

    def frames(df):
        d = df.rename(columns={"open": "Open", "close": "Close", "volume": "Volume"})
        return fvm.build_day_frames(d)

    table = fvm.build_feature_table(frames(q), frames(v)).rename(columns=FV_COLS)
    table = table.set_index("date")
    yhat = fv_model.predict(table)
    pos = M.positions(yhat, cfg["first_version"]["threshold"])
    strat = M.strategy(table["Y"], pos)
    out = {"n_days": int(len(table)), "first_day": str(table.index.min()), "last_day": str(table.index.max()),
           "qqq_bar_days": int(q["date"].nunique()), "vix_bar_days": int(v["date"].nunique()),
           "vix_first_day": str(min(v["date"])), "retrieved": vmeta["retrieved_utc"][:10],
           "r2_zero": M.r2_os(table["Y"], yhat, np.zeros(len(table))),
           "r2_fv_train_mean": M.r2_os(table["Y"], yhat, np.full(len(table), fv_model.mean_)),
           "hit_rate": float(np.mean(np.sign(yhat) == np.sign(table["Y"]))),
           "n_trades": int(np.sum(pos != 0)), "strategy_total": float(np.prod(1 + strat) - 1),
           "long_total": float(np.prod(1 + table["Y"]) - 1)}
    # Yahoo against Alpaca on the same days: prices at 10:00 and at the close, and each feature
    both = table.join(alp_feats[["X1", "X2", "X3", "X4", "Y", "entry", "exit"]], rsuffix="_alp", how="inner")
    t10 = pd.Timestamp("2000-01-01 10:00").time()
    y_entry = q.loc[q["time"] == t10].groupby("date")["open"].first().reindex(both.index)
    y_exit = q.groupby("date")["close"].last().reindex(both.index)
    out["overlap_days"] = int(len(both))
    out["entry_gap_max"] = float(np.max(np.abs(y_entry / both["entry"] - 1)))
    out["exit_gap_max"] = float(np.max(np.abs(y_exit / both["exit"] - 1)))
    out["n_entry_gap_over_tol"] = int(np.sum(np.abs(y_entry / both["entry"] - 1) > cfg["extension"]["price_check_tolerance"]))
    out["feature_corr"] = {f: float(np.corrcoef(both[f], both[f + "_alp"])[0, 1]) for f in ["X1", "X2", "X3", "X4", "Y"]}
    return out, table, both




def example_day(cfg: dict, bars: pd.DataFrame, qf: pd.DataFrame, vix: pd.DataFrame, table: pd.DataFrame) -> dict:
    """Every input of the five formulas on the brief's date, and Y-hat from the linear model fitted on earlier days."""
    hw, fv, ext = cfg["homework"], cfg["first_version"], cfg["extension"]
    d = date.fromisoformat(str(hw["example_date"]))
    opens, vols = F.morning_arrays(bars, hw)
    p = opens.loc[d].to_numpy()
    days = list(opens.index)
    i = days.index(d)
    vol_today = float(vols.loc[d].sum())
    vol_prior = [float(vols.loc[x].sum()) for x in days[i - fv["volume_lookback"]:i]]
    vdays = list(vix.index)
    j = vdays.index(d)
    vix_prior = vix["open"].iloc[j - fv["vix_lookback"]:j].to_numpy()
    changes = np.diff(p)[-fv["rsi_periods"]:]
    gains, losses = np.where(changes > 0, changes, 0.0), np.where(changes < 0, -changes, 0.0)
    earlier = table.loc[table.index < d]
    model = M.Model("ols").fit(earlier, earlier["Y"])
    row = table.loc[[d]]
    yhat = float(model.predict(row)[0])
    out = {
        "date": str(d), "weekday": d.strftime("%A"), "p0": float(p[0]), "p18": float(p[-1]),
        "close": float(qf.loc[d, "exit"]),
        "last_bar": str(bars.loc[bars["date"] == d, "time"].iloc[-1])[:5],
        "vol_today": vol_today, "vol_prior_mean": float(np.mean(vol_prior)),
        "vol_prior_first": str(days[i - fv["volume_lookback"]]), "vol_prior_last": str(days[i - 1]),
        "avg_gain": float(gains.mean()), "avg_loss": float(losses.mean()), "rs": float(gains.mean() / losses.mean()),
        "vix_open": float(vix.loc[d, "open"]), "vix_prior_mean": float(vix_prior.mean()),
        "vix_prior_sd": float(vix_prior.std(ddof=1)), "vix_prior_first": str(vdays[j - fv["vix_lookback"]]),
        **{f: float(row[f].iloc[0]) for f in F.FEATURES}, "Y": float(row["Y"].iloc[0]), "yhat": yhat,
        "position": int(M.positions([yhat], fv["threshold"])[0]), "n_fit_days": int(len(earlier)),
        "fit_first": str(earlier.index.min()), "fit_last": str(earlier.index.max()),
        "x2_returns_n": int(len(p) - 1),
    }
    out["position_word"] = {1: "buy", -1: "sell short", 0: "stay flat"}[out["position"]]
    out["trade_return"] = out["position"] * out["Y"]
    return out


def split(table: pd.DataFrame, ext: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for k, v in ext["split"].items():
        a, b = date.fromisoformat(str(v["start"])), date.fromisoformat(str(v["end"]))
        out[k] = table.loc[(table.index >= a) & (table.index <= b)]
    return out


def best_threshold(y, yhat, thresholds, cost) -> tuple[float, pd.DataFrame]:
    rows = []
    for t in thresholds:
        pos = M.positions(yhat, t)
        r = M.strategy(y, pos, cost)
        rows.append({"threshold": t, "total": float(np.prod(1 + r) - 1), "n_trades": int(np.sum(pos != 0)),
                     "sharpe": M.summary(r)["sharpe_annual"]})
    df = pd.DataFrame(rows).set_index("threshold")
    return float(df["total"].idxmax()), df


def gao_check(bars: pd.DataFrame, ext: dict) -> tuple[dict, pd.DataFrame]:
    """r_first: prior close to 9:00 CST; r_last: 14:30 to the close; full-length sessions only."""
    full = bars.loc[bars["session_close"].astype(str).str.startswith("15:00")]
    closes = bars.groupby("date")["close"].last()
    prev_close = closes.shift(1)
    t855, t1430 = pd.Timestamp("2000-01-01 08:55").time(), pd.Timestamp("2000-01-01 14:30").time()
    p900 = full.loc[full["time"] == t855].groupby("date")["close"].first()
    p1430 = full.loc[full["time"] == t1430].groupby("date")["open"].first()
    last = full.groupby("date")["close"].last()
    g = pd.DataFrame({"r_first": p900 / prev_close.reindex(p900.index) - 1,
                      "r_last": last.reindex(p900.index) / p1430.reindex(p900.index) - 1}).dropna()
    res = M.hac_slope(g["r_last"], g["r_first"], ext["gao_check"]["hac_lags"])
    sign = np.sign(g["r_first"]) * g["r_last"]
    res.update({"first_day": str(g.index.min()), "last_day": str(g.index.max()),
                "timing_total": float(np.prod(1 + sign) - 1), "timing_mean_bp": float(sign.mean() * 1e4),
                "long_last_mean_bp": float(g["r_last"].mean() * 1e4)})
    by_half = {}
    for name, part in (("2016_2020", g.loc[g.index < date(2021, 1, 1)]), ("2021_2026", g.loc[g.index >= date(2021, 1, 1)])):
        by_half[name] = M.hac_slope(part["r_last"], part["r_first"], ext["gao_check"]["hac_lags"])
    res["by_half"] = by_half
    return res, g


def _tbl(columns: list[str], rows: list[list]) -> dict:
    return {"columns": columns, "rows": [dict(zip(columns, map(str, r))) for r in rows]}


def display_tables(R: dict, tables: dict, cfg: dict) -> dict:
    """The formatted tables the README, the docs page and the notebook show."""
    def pct(x, d=2):
        t = f"{x:.{d}%}"
        return t[1:] if t.startswith("-") and float(t[1:-1]) == 0 else t
    ex = R["example"]
    out = {}
    out["example"] = _tbl(["Variable", "Inputs on 17 February 2026", "Value"], [
        ["Y", f"P(10:00) = {ex['p18']:.2f}, close = {ex['close']:.2f}", pct(ex["Y"], 3)],
        ["X1", f"P(8:30) = {ex['p0']:.2f}, P(10:00) = {ex['p18']:.2f}", pct(ex["X1"], 3)],
        ["X2", f"sd of {ex['x2_returns_n']} five-minute returns", pct(ex["X2"], 3)],
        ["X3", f"{ex['vol_today'] / 1e6:.2f}M shares against a 10-day mean of {ex['vol_prior_mean'] / 1e6:.2f}M",
         f"{ex['X3']:.3f}"],
        ["X4", f"mean gain {ex['avg_gain']:.3f}, mean loss {ex['avg_loss']:.3f}, RS = {ex['rs']:.3f}",
         f"{ex['X4']:.1f}"],
        ["X5", f"VIX open {ex['vix_open']:.2f}, 20-day mean {ex['vix_prior_mean']:.2f}, sd {ex['vix_prior_sd']:.2f}",
         f"{ex['X5']:.2f}"],
        ["Y-hat, linear", f"first version's model fitted on {ex['n_fit_days']:,} earlier days", pct(ex["yhat"], 3)],
        [f"Y-hat, {R['model']['chosen']}", "the chosen model fitted on the same days", pct(ex["yhat_chosen"], 3)],
    ])
    names = {"zero": "zero", "mean": "training mean", "ols": "linear (first version)"}
    def model_rows(t):
        return [[names.get(n, n), pct(r["r2_zero"]), pct(r["r2_mean"]),
                 "" if np.isnan(r["hit_rate"]) else pct(r["hit_rate"], 1)] for n, r in t.iterrows()]
    cols = ["Model", "R2 vs zero", "R2 vs training mean", "Right direction"]
    out["validation"] = _tbl(cols, model_rows(tables["validation"]))
    out["test"] = _tbl(cols, model_rows(tables["test"]))
    st = R["strategy"]
    lab = {"chosen": f"{R['model']['chosen']}, threshold {R['model']['threshold']:.2%}",
           "chosen_sized": "the same, sized down on turbulent mornings",
           "first_version_rule": "linear, +-0.15% (first version's rule)", "always_long": "always long",
           "chosen_no_cost": f"{R['model']['chosen']}, no costs", "always_long_no_cost": "always long, no costs"}
    out["strategies"] = _tbl(["Strategy", "Total", "Sharpe (a year)", "Worst drawdown"], [
        [lab[k], pct(st[k]["total"], 1), f"{st[k]['sharpe_annual']:.2f}", pct(st[k]["max_drawdown"], 1)]
        for k in ("chosen", "chosen_sized", "first_version_rule", "always_long", "chosen_no_cost", "always_long_no_cost")])
    wf, wff = tables["walk_forward"], tables["walk_forward_forest"]
    out["walk_forward"] = _tbl(["Year", "Linear R2", "Forest R2", "Linear rule", "Forest rule", "Always long"], [
        [int(y), pct(wf.loc[y, "r2_zero"]), pct(wff.loc[y, "r2_zero"]), pct(wf.loc[y, "strategy"], 1),
         pct(wff.loc[y, "strategy"], 1), pct(wf.loc[y, "long"], 1)] for y in wf.index])
    c = tables["claims"]
    out["claims"] = _tbl(["Claim", "What I expected", "Blind", "Holds"],
                         [[k, r["text"], r["blind"], r["holds"]] for k, r in c.iterrows()])
    yw = R["yahoo_window"]
    out["checks"] = _tbl(["Check", "Result"], [
        ["First version refitted on its saved table", f"Y-hat gap {R['first_version']['yhat_gap']:.0e}, "
                                                      f"{R['first_version']['position_mismatches']} position differences"],
        ["Alpaca against Yahoo, 10:00 price", f"largest gap {yw['entry_gap_max']:.3%} over {yw['overlap_days']} days"],
        ["Alpaca against Yahoo, closing price", f"largest gap {yw['exit_gap_max']:.3%}"],
        ["Alpaca against Yahoo, X1 to X4", ", ".join(f"{f} {yw['feature_corr'][f]:.3f}" for f in ["X1", "X2", "X3", "X4"])],
        ["Exact X5 against the daily-open stand-in", f"correlation {yw['x5_proxy_corr']:.2f}"],
    ])
    return out


def run() -> dict:
    cfg = load_config()
    hw, fv, ext = cfg["homework"], cfg["first_version"], cfg["extension"]
    cost = ext["cost_bps_per_side"]
    figures.setup()
    R: dict = {}
    tables: dict[str, pd.DataFrame] = {}
    figs: dict[str, str] = {}

    # ---- 1. the first version, reproduced ----
    fvr, fv_model, fv_test = first_version_check(cfg)
    perm = M.random_position_test(fv_test["Y"], fvr["n_trades"], fvr["strategy_total"],
                                  ext["permutation"]["draws"], ext["permutation"]["seed"])
    fvr["random"] = perm
    rng = np.random.default_rng(ext["permutation"]["seed"])      # the same draws again, for the histogram
    y14 = fv_test["Y"].to_numpy()
    totals = []
    for _ in range(ext["permutation"]["draws"]):
        pos = np.zeros(len(y14))
        dd = rng.choice(len(y14), fvr["n_trades"], replace=False)
        pos[dd] = rng.choice([-1.0, 1.0], fvr["n_trades"])
        totals.append(np.prod(1 + pos * y14) - 1)
    figs["first_window"] = figures.first_window(fv_test, M.strategy(fv_test["Y"], fv_test["position"]),
                                                np.array(totals), fvr["strategy_total"])
    R["first_version"] = fvr

    # ---- 2. data ----
    bars, bmeta = data.alpaca_bars(cfg)
    vix, vmeta = data.vix_daily(cfg)
    qf = F.qqq_features(bars, hw, fv)
    x5 = F.vix_open_proxy(vix, fv["vix_lookback"])
    table = F.full_table(qf, x5)
    prof = data.profile_bars(bars)
    R["data"] = {
        "alpaca": {**prof, "retrieved": bmeta["retrieved_utc"][:10], "n_bars_all_hours": bmeta["n_bars_all_hours"],
                   "n_missing_bar_days": int(prof["n_short_days"] - (bars.groupby("date")["session_close"].first()
                                                                    .astype(str) != "15:00:00").sum()),
                   "n_early_close": int((bars.groupby("date")["session_close"].first().astype(str) != "15:00:00").sum())},
        "vix_daily": {"n_days": int(len(vix)), "first_day": str(vix.index.min()), "last_day": str(vix.index.max()),
                      "share_open_eq_prev_close": float(np.mean(vix["open"].values[1:] == vix["close"].values[:-1]))},
        "table": {"n_days": int(len(table)), "first_day": str(table.index.min()), "last_day": str(table.index.max()),
                  "n_incomplete_morning": int(qf["X1"].isna().sum()),
                  "y_max": float(table["Y"].max()), "y_max_day": str(table["Y"].idxmax()),
                  "y_min": float(table["Y"].min()), "y_min_day": str(table["Y"].idxmin()),
                  "y_mean_bp": float(table["Y"].mean() * 1e4), "y_sd": float(table["Y"].std()),
                  "share_y_positive": float((table["Y"] > 0).mean())},
    }
    desc = table[F.FEATURES + ["Y"]].describe().T[["mean", "std", "min", "50%", "max"]]
    desc.columns = ["mean", "sd", "min", "median", "max"]
    tables["profile"] = desc
    corr = table[F.FEATURES + ["Y"]].corr()
    tables["corr"] = corr
    R["data"]["max_feature_corr"] = float(corr.loc[F.FEATURES, F.FEATURES].where(~np.eye(5, dtype=bool)).abs().max().max())
    pair = corr.loc[F.FEATURES, F.FEATURES].where(~np.eye(5, dtype=bool)).abs().stack().idxmax()
    R["data"]["max_feature_corr_pair"] = f"{pair[0]} and {pair[1]}"
    R["data"]["table"]["sd_over_mean"] = float(table["Y"].std() / table["Y"].mean())
    R["data"]["corr_with_y"] = {f: float(corr.loc[f, "Y"]) for f in F.FEATURES}

    # ---- 3. Yahoo window: the first version's code and frozen model on fresh data ----
    yw, ytab, both = yahoo_window(cfg, fv_model, qf)
    proxy = x5.reindex(ytab.index)
    ok = proxy.notna()
    yw["x5_proxy_corr"] = float(np.corrcoef(ytab.loc[ok, "X5"], proxy[ok])[0, 1])
    yw["x5_proxy_n"] = int(ok.sum())
    yw["feature_corr_min"] = float(min(yw["feature_corr"][f] for f in ["X1", "X2", "X3", "X4"]))
    qy, _ = data.yahoo_5m(cfg, "QQQ")
    vy = F.morning_arrays(qy, hw)[1].sum(axis=1)
    va = F.morning_arrays(bars, hw)[1].sum(axis=1)
    ratio = (vy / va).reindex(both.index)
    yw["volume_ratio_median"] = float(ratio.median())
    yw["volume_ratio_min"], yw["volume_ratio_max"] = float(ratio.min()), float(ratio.max())
    R["yahoo_window"] = yw

    # ---- 4. the brief's date ----
    R["example"] = example_day(cfg, bars, qf, vix, table)
    R["example"]["x2_share_below"] = float((table["X2"] < R["example"]["X2"]).mean())
    figs["example_day"] = figures.example_day(bars.loc[bars["date"] == date.fromisoformat(str(hw["example_date"]))], hw,
                                              date.fromisoformat(str(hw["example_date"])).strftime("%d %B %Y").lstrip("0"))

    # ---- 5. train, validation, test ----
    S = split(table, ext)
    R["split"] = {k: {"n": int(len(v)), "first": str(v.index.min()), "last": str(v.index.max())} for k, v in S.items()}
    figs["feature_bins"] = figures.feature_bins(S["train"])
    qmeans = {}
    for f in F.FEATURES:
        q = pd.qcut(S["train"][f].rank(method="first"), 5, labels=False)
        qmeans[f] = S["train"].groupby(q)["Y"].mean().to_numpy()
    mono = sum(bool(np.all(np.diff(m) > 0) or np.all(np.diff(m) < 0)) for m in qmeans.values())
    R["quintiles"] = {"n_monotonic": int(mono), "x1_q1": float(qmeans["X1"][0]), "x1_q5": float(qmeans["X1"][4]),
                      "x1_q1_is_min": bool(np.argmin(qmeans["X1"]) == 0), "x1_q5_is_max": bool(np.argmax(qmeans["X1"]) == 4)}
    cands = M.candidates(ext)
    val_rows, val_pred = {}, {}
    for name, mdl in cands.items():
        mdl.fit(S["train"], S["train"]["Y"])
        yh = mdl.predict(S["validation"])
        val_pred[name] = yh
        val_rows[name] = M.scores(S["validation"]["Y"], yh, S["train"]["Y"].mean())
    val = pd.DataFrame(val_rows).T
    learned = val.drop(index=["zero", "mean"])
    chosen = str(learned["r2_zero"].idxmax())
    tables["validation"] = val
    thr, thr_table = best_threshold(S["validation"]["Y"], val_pred[chosen], ext["thresholds"], cost)
    tables["thresholds"] = thr_table
    train_coefs = cands["ols"].coefs
    R["model"] = {"chosen": chosen, "threshold": thr, "chosen_depth": cands[chosen].kw.get("max_depth"), "val": val.loc[chosen].to_dict(),
                  "val_ols": val.loc["ols"].to_dict(), "val_mean": val.loc["mean"].to_dict(),
                  "n_learned_beat_zero_val": int((learned["r2_zero"] > 0).sum()), "n_learned": int(len(learned)),
                  "train_ols_coefs": train_coefs, "fv_coefs_sign_agree": int(sum(
                      np.sign(train_coefs[f]) == np.sign(fvr["coefs"][f]) for f in F.FEATURES))}

    d_ex = date.fromisoformat(str(hw["example_date"]))
    earlier = table.loc[table.index < d_ex]
    m_ex = M.candidates(ext)[chosen].fit(earlier, earlier["Y"])
    R["example"]["yhat_chosen"] = float(m_ex.predict(table.loc[[d_ex]])[0])
    R["example"]["position_chosen"] = int(M.positions([R["example"]["yhat_chosen"]], thr)[0])
    R["example"]["position_chosen_word"] = {1: "buy", -1: "sell short", 0: "stay flat"}[R["example"]["position_chosen"]]

    # refit every candidate on train + validation, then the test years once
    tv = pd.concat([S["train"], S["validation"]])
    test = S["test"]
    test_rows, test_pred = {}, {}
    for name, mdl in M.candidates(ext).items():
        mdl.fit(tv, tv["Y"])
        test_pred[name] = mdl.predict(test)
        test_rows[name] = M.scores(test["Y"], test_pred[name], tv["Y"].mean())
        if name == "ols":
            tv_ols = mdl
    tst = pd.DataFrame(test_rows).T
    tables["test"] = tst
    R["model"]["test"] = tst.loc[chosen].to_dict()
    R["model"]["test_ols"] = tst.loc["ols"].to_dict()
    R["model"]["n_learned_beat_zero_test"] = int((tst.drop(index=["zero", "mean"])["r2_zero"] > 0).sum())
    R["model"]["tv_ols_coefs"] = tv_ols.coefs

    # strategies on the test years, all after costs
    yt = test["Y"].to_numpy()
    med_x2 = float(tv["X2"].median())
    strat = {
        "chosen": M.strategy(yt, M.positions(test_pred[chosen], thr), cost),
        "chosen_sized": M.strategy(yt, M.positions(test_pred[chosen], thr), cost, M.vol_size(test["X2"], med_x2)),
        "first_version_rule": M.strategy(yt, M.positions(test_pred["ols"], fv["threshold"]), cost),
        "always_long": M.strategy(yt, np.ones(len(yt)), cost),
        "always_long_no_cost": M.strategy(yt, np.ones(len(yt)), 0.0),
        "chosen_no_cost": M.strategy(yt, M.positions(test_pred[chosen], thr), 0.0),
    }
    R["strategy"] = {k: M.summary(v) for k, v in strat.items()}
    R["strategy"]["n_trades_chosen"] = int(np.sum(M.positions(test_pred[chosen], thr) != 0))
    R["strategy"]["n_trades_fv_rule"] = int(np.sum(M.positions(test_pred["ols"], fv["threshold"]) != 0))
    R["strategy"]["n_long_fv_rule"] = int(np.sum(M.positions(test_pred["ols"], fv["threshold"]) > 0))
    R["strategy"]["cost_bps"] = cost
    # what the chosen model does on the test years, and whether that could be luck
    pos_c = M.positions(test_pred[chosen], thr)
    r_c = strat["chosen"]
    R["strategy"]["n_long_chosen"] = int(np.sum(pos_c > 0))
    R["strategy"]["n_short_chosen"] = int(np.sum(pos_c < 0))
    R["strategy"]["long_leg"] = float(np.prod(1 + r_c[pos_c > 0]) - 1)
    R["strategy"]["short_leg"] = float(np.prod(1 + r_c[pos_c < 0]) - 1)
    R["strategy"]["short_days_qqq"] = float(np.prod(1 + yt[pos_c < 0]) - 1)
    R["strategy"]["long_only_chosen"] = M.summary(M.strategy(yt, np.where(pos_c > 0, 1.0, 0.0), cost))
    diff = r_c - strat["always_long"]
    R["strategy"]["mean_diff_bp"] = float(diff.mean() * 1e4)
    R["strategy"]["t_diff"] = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
    R["strategy"]["t_chosen"] = float(r_c.mean() / (r_c.std(ddof=1) / np.sqrt(len(r_c))))
    R["strategy"]["shuffled"] = M.shuffled_position_test(yt, pos_c, cost, ext["permutation"]["draws"],
                                                         ext["permutation"]["seed"])
    big = int(np.argmax(np.abs(yt)))                     # the largest move of the test years
    keep = np.arange(len(yt)) != big
    R["strategy"]["big_day"] = str(test.index[big])
    R["strategy"]["big_day_y"] = float(yt[big])
    R["strategy"]["big_day_position"] = int(pos_c[big])
    R["strategy"]["big_day_return"] = float(r_c[big])
    R["strategy"]["big_day_size"] = float(M.vol_size(test["X2"], med_x2)[big])
    R["strategy"]["big_day_x2_share_below"] = float((tv["X2"] < test["X2"].iloc[big]).mean())
    R["strategy"]["cost_drag_total"] = float(len(yt) * 2 * cost / 1e4)
    R["strategy"]["cost_per_year"] = float(252 * 2 * cost / 1e4)
    R["strategy"]["chosen_without_big_day"] = float(np.prod(1 + r_c[keep]) - 1)
    R["strategy"]["long_without_big_day"] = float(np.prod(1 + strat["always_long"][keep]) - 1)
    imp_model = M.candidates(ext)[chosen].fit(S["train"], S["train"]["Y"])
    R["model"]["importance_val"] = M.permutation_importance(imp_model, S["validation"], S["validation"]["Y"],
                                                           ext["permutation"]["seed"])
    top = max(R["model"]["importance_val"], key=R["model"]["importance_val"].get)
    R["model"]["top_feature"] = top
    R["model"]["top_feature_name"] = F.NAMES[top]
    seeds = []
    for k in range(5):
        kw = dict(M.candidates(ext)[chosen].kw)
        kw["seed"] = kw["seed"] + k + 1
        mm = M.Model("forest", **kw).fit(tv, tv["Y"])
        seeds.append(M.r2_os(yt, mm.predict(test), np.zeros(len(yt))))
    R["model"]["seed_r2_min"], R["model"]["seed_r2_max"] = float(min(seeds)), float(max(seeds))
    figs["validation"] = figures.validation_scores(val.drop(index=["zero"]), chosen)
    figs["test_equity"] = figures.test_equity(test.index, {
        f"{chosen}, threshold {thr:.2%}": strat["chosen"], "first version's rule (linear, 0.15%)": strat["first_version_rule"],
        "always long": strat["always_long"]})

    # ---- 6. walk-forward, yearly refit ----
    wf_rows = {}
    for yr in range(ext["walk_forward"]["first_test_year"], test.index.max().year + 1):
        tr = table.loc[table.index < date(yr, 1, 1)]
        te = table.loc[(table.index >= date(yr, 1, 1)) & (table.index < date(yr + 1, 1, 1))]
        mdl = M.Model("ols").fit(tr, tr["Y"])
        yh = mdl.predict(te)
        sc = M.scores(te["Y"], yh, tr["Y"].mean())
        r = M.strategy(te["Y"], M.positions(yh, fv["threshold"]), cost)
        wf_rows[yr] = {"n": sc["n"], "r2_zero": sc["r2_zero"], "hit_rate": sc["hit_rate"],
                       "strategy": float(np.prod(1 + r) - 1),
                       "long": float(np.prod(1 + M.strategy(te["Y"], np.ones(len(te)), cost)) - 1)}
    wf = pd.DataFrame(wf_rows).T
    tables["walk_forward"] = wf
    R["walk_forward"] = {"n_years": int(len(wf)), "n_beat_zero": int((wf["r2_zero"] > 0).sum()),
                         "n_strategy_beats_long": int((wf["strategy"] > wf["long"]).sum()),
                         "long_2023": float(wf.loc[2023, "long"]),
                         "first_year": int(wf.index.min()), "last_year": int(wf.index.max()),
                         "best_year": int(wf["r2_zero"].idxmax()), "best_r2": float(wf["r2_zero"].max()),
                         "worst_year": int(wf["r2_zero"].idxmin()), "worst_r2": float(wf["r2_zero"].min())}

    # the chosen forest, refitted each January the same way (an extra, not pre-registered)
    wff = {}
    for yr in range(ext["walk_forward"]["first_test_year"], test.index.max().year + 1):
        tr = table.loc[table.index < date(yr, 1, 1)]
        te = table.loc[(table.index >= date(yr, 1, 1)) & (table.index < date(yr + 1, 1, 1))]
        mdl = M.candidates(ext)[chosen].fit(tr, tr["Y"])
        yh = mdl.predict(te)
        r = M.strategy(te["Y"], M.positions(yh, thr), cost)
        wff[yr] = {"r2_zero": M.r2_os(te["Y"], yh, np.zeros(len(te))),
                   "strategy": float(np.prod(1 + r) - 1),
                   "long": float(np.prod(1 + M.strategy(te["Y"], np.ones(len(te)), cost)) - 1)}
    wff = pd.DataFrame(wff).T
    tables["walk_forward_forest"] = wff
    figs["walk_forward"] = figures.walk_forward(wf, wff, chosen)
    R["walk_forward_forest"] = {"n_years": int(len(wff)), "n_beat_zero": int((wff["r2_zero"] > 0).sum()),
                                "n_strategy_beats_long": int((wff["strategy"] > wff["long"]).sum()),
                                "n_strategy_positive": int((wff["strategy"] > 0).sum()),
                                "worst_year": int(wff["r2_zero"].idxmin()), "worst_r2": float(wff["r2_zero"].min())}

    # ---- 7. intraday momentum (Gao, Han, Li and Zhou 2018) ----
    gres, g = gao_check(bars, ext)
    R["gao"] = gres
    figs["gao"] = figures.gao(g)

    # ---- 8. claims ----
    c = {
        "c1_first_version_reproduces": fvr["total_gap"] < 5e-5 and abs(fvr["long_total"] - fvr["saved_long_total"]) < 5e-5,
        "c2_overlay_missing": not fvr["overlay_in_code"],
        "c3_prices_agree": yw["n_entry_gap_over_tol"] == 0,
        "c4_x5_proxy_close": yw["x5_proxy_corr"] > 0.8,
        "c5_frozen_model_fails_forward": yw["r2_zero"] <= 0,
        "c6_first_window_luck": perm["share_at_least"] > 0.10,
        "c7_test_r2_small": R["model"]["test"]["r2_zero"] < 0.005,
        "c8_strategy_trails_long": R["strategy"]["chosen"]["total"] < R["strategy"]["always_long"]["total"],
        "c9_gao_holds_on_qqq": gres["slope"] > 0 and gres["t"] > 2,
    }
    rows = []
    for k, holds in c.items():
        meta = cfg["claims"][k]
        rows.append({"claim": k.split("_", 1)[0], "text": meta["text"], "blind": "yes" if meta["blind"] else "no",
                     "holds": "yes" if holds else "no"})
    claims = pd.DataFrame(rows).set_index("claim")
    tables["claims"] = claims
    R["claims"] = {k: bool(v) for k, v in c.items()}
    R["n_claims"] = len(c)
    R["n_claims_hold"] = int(sum(c.values()))
    R["n_blind"] = int((claims["blind"] == "yes").sum())
    R["n_blind_hold"] = int(((claims["blind"] == "yes") & (claims["holds"] == "yes")).sum())
    R["figures"] = figs
    R["tables"] = display_tables(R, tables, cfg)

    # ---- write ----
    for name, t in tables.items():
        t.to_csv(path(f"reports/{name}.csv"))
    table[F.FEATURES + ["Y"]].to_csv(path("reports/feature_table.csv"))   # derived values only, no prices
    path("reports/results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    return R


if __name__ == "__main__":
    R = run()
    print(json.dumps({k: R[k] for k in ("model", "strategy", "claims")}, indent=1, default=float)[:6000])
