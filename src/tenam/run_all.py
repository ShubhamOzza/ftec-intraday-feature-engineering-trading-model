"""Run every step and write reports/results.json, the tables and the figures.

    cd src && python -m tenam.run_all
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, features as F, figures, models as M
from .config import load_config, load_targets, path
from .features import FEATURES


def _tbl(columns: list[str], rows: list[list]) -> dict:
    return {"columns": columns, "rows": [dict(zip(columns, map(str, r))) for r in rows]}


def _d(s) -> date:
    return pd.Timestamp(str(s)).date()


def split(t: pd.DataFrame, ext: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name, w in ext["split"].items():
        out[name] = t.loc[(t.index >= _d(w["start"])) & (t.index <= _d(w["end"]))]
    return out


def code_facts(sub_src: str) -> dict:
    """What the submitted script computes for F5 and Y, read from its own source."""
    f5 = sub_src[sub_src.index("# ── F5"):sub_src.index("# ── Y")]
    y = sub_src[sub_src.index("# ── Y"):sub_src.index("return {", sub_src.index("# ── Y"))]
    return {"f5_uses_prev_close": "prev_close" in f5 and "open_830" in f5,
            "f5_uses_volume": "Volume" in f5 or "volumes" in f5,
            "y_window": "\"10:25\", \"10:30\"" in y and "iloc[-1]" in y}


def strat(t: pd.DataFrame, p: np.ndarray, hi: float, lo: float, stop, cost: float) -> dict:
    pos = F.positions(p, hi, lo)
    r = F.trade_returns(t, pos, stop, cost)
    tr = r[pos != 0]
    return {"n_days": int(len(t)), "n_trades": int((pos != 0).sum()), "n_long": int((pos > 0).sum()),
            "n_short": int((pos < 0).sum()), "share_traded": float((pos != 0).mean()),
            "mean_bp": float(tr.mean() * 1e4) if len(tr) else float("nan"),
            "hit": float((tr > 0).mean()) if len(tr) else float("nan"),
            "total": float(np.prod(1 + r) - 1), "pos": pos, "r": r}


def run() -> dict:
    cfg = load_config()
    targets = load_targets()
    hw, sub, ext = cfg["homework"], cfg["submitted_code"], cfg["extension"]
    rep = hw["report"]
    cost = ext["cost_bps_per_side"]
    figures.setup()
    R: dict = {}
    tables: dict[str, dict] = {}
    figs: dict[str, str] = {}

    # ---- 1. data ----
    bars, bmeta = data.alpaca_bars(cfg)
    prof = data.profile_bars(bars)
    t = F.day_table(bars, rep["bp_epsilon"])
    close_t = bars.groupby("date")["session_close"].first().astype(str)
    R["data"] = {"bars": {**prof, "retrieved": bmeta["retrieved_utc"][:10], "n_bars_all_hours": bmeta["n_bars_all_hours"],
                          "n_early_close": int((close_t != "15:00:00").sum())},
                 "table": {"n_days": int(len(t)), "first_day": str(t.index.min()), "last_day": str(t.index.max()),
                           "n_dropped": int(prof["n_days"] - len(t)), "share_up": float(t["up"].mean()),
                           "dropped": [str(d) for d in sorted(set(bars["date"]) - set(t.index))],
                           "n_zero_y": int((t["Y"] == 0).sum()),
                           "y_sd_bp": float(t["Y"].std() * 1e4), "y_mean_bp": float(t["Y"].mean() * 1e4),
                           "y_abs_median_bp": float(t["Y"].abs().median() * 1e4),
                           "f1_min": float(t["F1"].min()), "f1_max": float(t["F1"].max()),
                           "f5_min": float(t["F5"].min()), "f5_max": float(t["F5"].max())}}

    # ---- 2. the submitted script, read and rerun ----
    src = path("original_python/spy_trading_model.py").read_text(encoding="utf-8")
    facts = code_facts(src)
    both = t.dropna(subset=["Y_1035"])
    facts.update({"y_vs_y1035_corr": float(np.corrcoef(both["Y"], both["Y_1035"])[0, 1]),
                  "y_sign_agree": float((np.sign(both["Y"]) == np.sign(both["Y_1035"])).mean()),
                  "f5_gap_corr": float(np.corrcoef(t["F5"], t["gap"])[0, 1]),
                  "f5_cmf_max_gap": float((t["F5"] - t["cmf"]).abs().max()),
                  "f5_cmf_median_gap": float((t["F5"] - t["cmf"]).abs().median()),
                  # added after the first run, to explain c3
                  "f5_cmf_corr": float(np.corrcoef(t["F5"], t["cmf"])[0, 1]),
                  "f5_cmf_max_day": str((t["F5"] - t["cmf"]).abs().idxmax()),
                  "share_days_gap_over_001": float(((t["F5"] - t["cmf"]).abs() > 0.001).mean()),
                  "max_gap_in_f5_sd": float((t["F5"] - t["cmf"]).abs().max() / t["F5"].std()),
                  "n_zero_range_bars": int((bars.loc[bars["time"].isin(F.MORNING), "high"]
                                            == bars.loc[bars["time"].isin(F.MORNING), "low"]).sum())})
    R["code"] = facts
    rerun = M.submitted_run(bars, sub, str(hw["example_date"]))
    s = targets["submitted"]
    ex = rerun["example"]
    rel = {k: abs(ex[k] - s[k]) / abs(s[k]) for k in ("F1", "F2", "F3", "F4")}
    rerun["entry_gap"] = abs(ex["C_1000"] / s["entry"] - 1)
    rerun["rel_gap"] = rel
    R["rerun"] = rerun
    tables["rerun"] = _tbl(
        ["Quantity", "Submitted dashboard (Yahoo)", "Script rerun on Alpaca bars"],
        [["Training days", s["n_train_days"], rerun["n_train_days"]],
         ["Cross-validated accuracy, mean of 5 folds", f"{s['cv_mean']:.3f}", f"{rerun['cv_mean']:.3f}"],
         ["Trades in the in-sample backtest", s["n_trades_in_sample"], rerun["n_trades_in_sample"]],
         ["17 Feb entry price (9:55 close)", f"${s['entry']:.2f}", f"${ex['C_1000']:.2f}"],
         ["F1 opening range position", f"{s['F1']:.3f}", f"{ex['F1']:.3f}"],
         ["F2 EMA ratio", f"{s['F2']:+.5f}", f"{ex['F2']:+.5f}"],
         ["F3 volume surge", f"{s['F3']:.3f}", f"{ex['F3']:.3f}"],
         ["F4 acceleration", f"{s['F4']:+.5f}", f"{ex['F4']:+.5f}"],
         ["F5 as coded (overnight gap, %)", "not readable", f"{ex['F5']:+.3f}"],
         ["Y-hat", f"{s['y_hat']:.4f}", f"{ex['Y_hat']:.4f}"],
         ["Signal", s["action"], ex["Action"].split()[0]],
         ["Y as coded (10:00 to 10:35)", f"{s['actual_y_pct']:+.3f}%", f"{ex['Y']:+.3f}%"]])

    # ---- 3. 17 February 2026 under the report's definitions ----
    exd = _d(hw["example_date"])
    e = t.loc[exd]
    short_r = F.trade_returns(t.loc[[exd]], np.array([-1.0]), rep["stop"], 0.0)[0]
    R["example"] = {**{k: float(e[k]) for k in FEATURES + ["gap", "cmf", "entry", "exit", "Y", "Y_1035",
                                                          "low_after", "high_after"]},
                    "stop_short": float(e["entry"] * (1 + rep["stop"])),
                    "stop_hit_short": bool(e["high_after"] >= e["entry"] * (1 + rep["stop"])),
                    "short_return": float(short_r), "short_return_no_stop": float(-e["Y"])}
    eb = bars.loc[bars["date"] == exd]
    figs["example"] = figures.example_day(eb, R["example"], rep)

    # ---- 4. split, profile ----
    S = split(t, ext)
    R["split"] = {k: {"n": int(len(v)), "first": str(v.index.min()), "last": str(v.index.max()),
                      "share_up": float(v["up"].mean()), "y_sd_bp": float(v["Y"].std() * 1e4)} for k, v in S.items()}
    tr, va, te = S["train"], S["validation"], S["test"]
    prof_rows, uni = [], {}
    for f in FEATURES + ["gap"]:
        d = tr[f].describe()
        uni[f] = float(roc_auc_score(tr["up"], tr[f]))
        prof_rows.append([f"{f} {F.NAMES[f]}", f"{d['mean']:.4f}", f"{d['std']:.4f}", f"{d['min']:.4f}",
                          f"{d['50%']:.4f}", f"{d['max']:.4f}", f"{uni[f]:.3f}"])
    R["univariate_auc"] = uni
    tables["profile"] = _tbl(["Feature", "Mean", "SD", "Min", "Median", "Max", "AUC alone"], prof_rows)
    corr = tr[FEATURES + ["gap"]].corr()
    R["corr"] = {"f1_f2": float(corr.loc["F1", "F2"]), "f1_f5": float(corr.loc["F1", "F5"]),
                 "f2_f4": float(corr.loc["F2", "F4"]),
                 "max_abs_offdiag": float((corr.abs() - np.eye(len(corr))).max().max())}
    figs["bins"] = figures.feature_bins(tr, FEATURES + ["gap"], float(tr["up"].mean()))

    # ---- 5. models, C chosen on validation ----
    base = float(tr["up"].mean())
    grid_rows, chosen_C, fitted = [], {}, {}
    for name, cols in ext["feature_sets"].items():
        best = None
        for C in ext["model"]["C_grid"]:
            m = M.logit(C, ext).fit(tr[cols], tr["up"])
            sc = M.scores(va["up"], m.predict_proba(va[cols])[:, 1])
            grid_rows.append([name, C, f"{sc['log_loss']:.5f}", f"{sc['auc']:.4f}"])
            if best is None or sc["log_loss"] < best[1]:
                best = (C, sc["log_loss"])
        chosen_C[name] = best[0]
        fitted[name] = M.logit(best[0], ext).fit(tr[cols], tr["up"])
    tables["val_grid"] = _tbl(["Feature set", "C", "Validation log loss", "Validation AUC"], grid_rows)
    R["chosen_C"] = chosen_C
    model_res, mrows = {}, []
    for part, df in (("train", tr), ("validation", va), ("test", te)):
        b = M.scores(df["up"], np.full(len(df), base))
        model_res[f"baseline_{part}"] = b
        mrows.append(["constant (training up share)", part, f"{b['auc']:.3f}", f"{b['log_loss']:.5f}",
                      f"{b['brier']:.5f}", f"{b['accuracy']:.3f}"])
        h = M.scores(df["up"], np.full(len(df), 0.5))             # added after the first run, see HISTORY
        model_res[f"half_{part}"] = h
        mrows.append(["constant 0.5 (added later)", part, f"{h['auc']:.3f}", f"{h['log_loss']:.5f}",
                      f"{h['brier']:.5f}", "n/a"])
        for name, cols in ext["feature_sets"].items():
            sc = M.scores(df["up"], fitted[name].predict_proba(df[cols])[:, 1])
            model_res[f"{name}_{part}"] = sc
            mrows.append([f"{name} features", part, f"{sc['auc']:.3f}", f"{sc['log_loss']:.5f}", f"{sc['brier']:.5f}",
                          f"{sc['accuracy']:.3f}"])
    R["model"] = model_res
    R["model"]["base_rate"] = base
    R["model"]["f5_adds_val_auc"] = model_res["report_validation"]["auc"] - model_res["four_validation"]["auc"]
    R["model"]["report_test_ll_gain"] = model_res["baseline_test"]["log_loss"] - model_res["report_test"]["log_loss"]
    R["model"]["report_test_ll_vs_half"] = model_res["half_test"]["log_loss"] - model_res["report_test"]["log_loss"]
    R["model"]["report_test_auc_se"] = M.auc_se(model_res["report_test"]["auc"], te["up"])
    R["model"]["report_test_auc_z"] = (model_res["report_test"]["auc"] - 0.5) / R["model"]["report_test_auc_se"]
    R["model"]["report_test_mean_p"] = float(fitted["report"].predict_proba(te[FEATURES])[:, 1].mean())
    tables["models"] = _tbl(["Model", "Sample", "AUC", "Log loss", "Brier", "Accuracy at 0.5"], mrows)
    coefs = fitted["report"][-1].coef_[0]
    R["coef"] = {f: float(c) for f, c in zip(FEATURES, coefs)}
    R["coef"]["intercept"] = float(fitted["report"][-1].intercept_[0])
    p_va = fitted["report"].predict_proba(va[FEATURES])[:, 1]
    p_te = fitted["report"].predict_proba(te[FEATURES])[:, 1]
    figs["calibration"] = figures.calibration(te["up"].to_numpy(), p_te, base, rep["long_above"], rep["short_below"])

    # ---- 6. the report's strategy ----
    thr_rows, val_trades = [], {}
    for h2, l2 in ext["threshold_table"]:
        v = strat(va, p_va, h2, l2, rep["stop"], cost)
        val_trades[f"t{round(h2 * 100)}"] = v["n_trades"]
        thr_rows.append([f"{h2:.2f} / {l2:.2f}", v["n_trades"], f"{v['share_traded']:.1%}",
                         "n/a" if not v["n_trades"] else f"{v['hit']:.1%}",
                         "n/a" if not v["n_trades"] else f"{v['mean_bp']:+.2f}"])
    tables["thresholds_val"] = _tbl(["Long above / short below", "Trades", "Share of days", "Winning trades",
                                     "Mean net per trade (bp)"], thr_rows)
    hi, lo = rep["long_above"], rep["short_below"]
    rep_test = strat(te, p_te, hi, lo, rep["stop"], cost)
    used = (hi, lo)
    if rep_test["n_trades"] < ext["min_test_trades"]:
        for h2, l2 in sorted([x for x in ext["threshold_table"] if x[0] < hi], key=lambda x: -x[0]):
            if strat(te, p_te, h2, l2, rep["stop"], cost)["n_trades"] >= ext["min_test_trades"]:
                used = (h2, l2)
                break
    main = strat(te, p_te, used[0], used[1], rep["stop"], cost)
    nostop = strat(te, p_te, used[0], used[1], None, cost)
    gross = strat(te, p_te, used[0], used[1], rep["stop"], 0.0)
    always = strat(te, np.ones(len(te)), 0.5, 0.5, None, cost)
    always_stop = strat(te, np.ones(len(te)), 0.5, 0.5, rep["stop"], cost)
    r_all = np.column_stack([F.trade_returns(te, np.ones(len(te)), rep["stop"], cost),
                             F.trade_returns(te, -np.ones(len(te)), rep["stop"], cost)])
    sh = M.shuffle_test(r_all, main["pos"], main["mean_bp"] / 1e4, ext["shuffle"]["draws"], ext["shuffle"]["seed"])

    def clean(d):
        return {k: v for k, v in d.items() if k not in ("pos", "r")}

    R["strategy"] = {"report_thresholds": clean(rep_test), "used_hi": used[0], "used_lo": used[1],
                     "fallback": used != (hi, lo), "main": clean(main), "no_stop": clean(nostop),
                     "gross": clean(gross), "always_long": clean(always), "always_long_stop": clean(always_stop),
                     "shuffle": {k: v for k, v in sh.items() if k != "means"},
                     "stop_touch_long": float((te["low_after"] <= te["entry"] * (1 - rep["stop"])).mean()),
                     "stop_touch_short": float((te["high_after"] >= te["entry"] * (1 + rep["stop"])).mean()),
                     "stop_effect_bp": float(main["mean_bp"] - nostop["mean_bp"]),
                     "val_trades": val_trades,
                     "always_long_gross_bp": float(te["Y"].mean() * 1e4)}

    def srow(label, v):
        n = v["n_trades"]
        return [label, n, f"{v['share_traded']:.1%}", "n/a" if not n else f"{v['hit']:.1%}",
                "n/a" if not n else f"{v['mean_bp']:+.2f}", f"{v['total']:+.2%}"]

    srows = [srow(f"Report thresholds {hi:.2f} / {lo:.2f}, stop, 1 bp a side", rep_test)]
    if used != (hi, lo):
        srows.append(srow(f"Wider thresholds {used[0]:.2f} / {used[1]:.2f}, stop, 1 bp a side", main))
    srows += [srow("Same trades, no stop", nostop), srow("Same trades, stop, no cost", gross),
              srow("Always long, no stop, 1 bp a side", always), srow("Always long, stop, 1 bp a side", always_stop)]
    tables["strategy_test"] = _tbl(["Rule (test years)", "Trades", "Share of days", "Winning trades",
                                    "Mean net per trade (bp)", "Total"], srows)
    figs["test"] = figures.test_strategy(te.index, main["r"], always["r"], sh["means"], main["mean_bp"] / 1e4, used)

    # ---- 7. walk-forward ----
    wf, wrows, pooled_y, pooled_p = {}, [], [], []
    for yr in range(ext["walk_forward"]["first_test_year"], te.index.max().year + 1):
        a = t.loc[t.index < date(yr, 1, 1)]
        b = t.loc[(t.index >= date(yr, 1, 1)) & (t.index < date(yr + 1, 1, 1))]
        m = M.logit(chosen_C["report"], ext).fit(a[FEATURES], a["up"])
        pb = m.predict_proba(b[FEATURES])[:, 1]
        pooled_y.append(b["up"].to_numpy())
        pooled_p.append(pb)
        sc = M.scores(b["up"], pb)
        bl = M.scores(b["up"], np.full(len(b), a["up"].mean()))
        wf[yr] = {"n": sc["n"], "auc": sc["auc"], "ll_gain": bl["log_loss"] - sc["log_loss"]}
        wrows.append([yr, sc["n"], f"{sc['auc']:.3f}", f"{(bl['log_loss'] - sc['log_loss']) * 1e3:+.2f}"])
    tables["walk_forward"] = _tbl(["Year", "Days", "AUC", "Log loss saved vs constant (x1000)"], wrows)
    wfd = pd.DataFrame(wf).T
    R["walk_forward"] = {"n_years": int(len(wfd)), "n_auc_above_half": int((wfd["auc"] > 0.5).sum()),
                         "n_ll_gain": int((wfd["ll_gain"] > 0).sum()), "auc_min": float(wfd["auc"].min()),
                         "auc_max": float(wfd["auc"].max()), "auc_mean": float(wfd["auc"].mean())}
    py, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)        # added after the first run
    pa = float(roc_auc_score(py, pp))
    R["walk_forward"].update({"pooled_n": int(len(py)), "pooled_auc": pa, "pooled_se": M.auc_se(pa, py),
                              "pooled_z": (pa - 0.5) / M.auc_se(pa, py)})
    figs["walk_forward"] = figures.walk_forward(wfd)

    # ---- 8. Y-hat for 17 February 2026 from the long sample ----
    a = t.loc[t.index < exd]
    m = M.logit(chosen_C["report"], ext).fit(a[FEATURES], a["up"])
    p_asof = float(m.predict_proba(t.loc[[exd], FEATURES])[:, 1][0])
    p_frozen = float(fitted["report"].predict_proba(t.loc[[exd], FEATURES])[:, 1][0])

    def sig(p):
        return "BUY" if p > hi else ("SHORT" if p < lo else "NO TRADE")

    R["example"].update({"p_asof": p_asof, "p_frozen": p_frozen, "signal_asof": sig(p_asof),
                         "signal_frozen": sig(p_frozen), "n_days_asof": int(len(a))})
    tables["example"] = _tbl(
        ["Quantity", "Inputs on 17 February 2026", "Value"],
        [["C(10:00), the 9:55 close", "entry price", f"${e['entry']:.2f}"],
         ["F1 opening range position", "C(10:00), 18-bar low and high", f"{e['F1']:.3f}"],
         ["F2 EMA trend ratio", "EMA(5) and EMA(20) of closes to 9:55", f"{e['F2']:+.5f}"],
         ["F3 relative volume surge", "volume 9:45-9:55 over the 8:30-9:40 average", f"{e['F3']:.3f}"],
         ["F4 price acceleration", "C(10:00), C(9:50), C(9:40)", f"{e['F4']:+.5f}"],
         ["F5 volume-weighted price pressure", "18 bars' close location and volume", f"{e['F5']:+.4f}"],
         ["Y", "C(10:30) over C(10:00)", f"{e['Y']:+.3%}"],
         ["Y-hat, model fitted on every earlier day", f"{len(a):,} days", f"{p_asof:.3f}"],
         ["Signal", f"long above {hi:.2f}, short below {lo:.2f}", sig(p_asof)]])

    # ---- 9. claims ----
    ok_inputs = (rerun["entry_gap"] < 0.0005 and rel["F1"] < 0.05 and rel["F2"] < 0.05 and rel["F4"] < 0.05
                 and rel["F3"] < 0.15)
    c = {
        "c1_code_f5_is_gap": facts["f5_uses_prev_close"] and not facts["f5_uses_volume"],
        "c2_code_y_ends_1035": facts["y_window"],
        "c3_f5_is_chaikin": facts["f5_cmf_max_gap"] < 0.001,
        "c4_feb17_inputs_reproduce": bool(ok_inputs),
        "c5_feb17_still_short": ex["Y_hat"] < lo,
        "c6_feb17_short_loses": R["example"]["short_return"] < 0,
        "c7_test_auc_small": model_res["report_test"]["auc"] < 0.53,
        "c8_few_trades": rep_test["share_traded"] < 0.20,
        "c9_no_net_edge": bool(main["mean_bp"] <= 0),
        "c10_stop_hurts": bool(main["mean_bp"] < nostop["mean_bp"]),
        "c11_f5_adds_little": R["model"]["f5_adds_val_auc"] < 0.005,
    }
    rows = []
    for k, holds in c.items():
        meta = cfg["claims"][k]
        rows.append([k.split("_", 1)[0], meta["text"], "yes" if meta["blind"] else "no", "yes" if holds else "no"])
    tables["claims"] = _tbl(["Claim", "Text", "Blind", "Holds"], rows)
    R["claims"] = {k: bool(v) for k, v in c.items()}
    R["n_claims"] = len(c)
    R["n_claims_hold"] = int(sum(c.values()))
    R["n_blind"] = int(sum(cfg["claims"][k]["blind"] for k in c))
    R["n_blind_hold"] = int(sum(bool(cfg["claims"][k]["blind"] and v) for k, v in c.items()))
    R["figures"] = figs
    R["tables"] = tables

    # ---- write ----
    t[FEATURES + ["gap", "cmf", "Y", "Y_1035", "up"]].to_csv(path("reports/feature_table.csv"))   # no raw prices
    path("reports/results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    return R


if __name__ == "__main__":
    R = run()
    print(json.dumps({k: R[k] for k in ("rerun", "example", "model", "strategy", "claims")}, indent=1,
                     default=float)[:9000])
