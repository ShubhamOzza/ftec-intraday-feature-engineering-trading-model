"""The logistic model, its scores, the shuffle test and the submitted script's run on Alpaca bars."""
from __future__ import annotations

import contextlib
import importlib.util
import io

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ROOT


def logit(C: float, ext: dict):
    """StandardScaler + logistic regression with balanced class weights, as submitted, at strength C."""
    m = ext["model"]
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=m["class_weight"],
                                                              max_iter=m["max_iter"]))


def scores(y, p) -> dict:
    y, p = np.asarray(y, int), np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, p)) if p.std() > 0 else 0.5,
            "log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "accuracy": float(accuracy_score(y, (p > 0.5).astype(int))), "p_sd": float(p.std()),
            "p_min": float(p.min()), "p_max": float(p.max())}


def auc_se(auc: float, y) -> float:
    """Hanley and McNeil (1982) standard error of an AUC, from the AUC and the numbers of up and down days."""
    y = np.asarray(y, int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)))


def shuffle_test(r_all: np.ndarray, pos: np.ndarray, actual_mean: float, draws: int, seed: int) -> dict:
    """Put the strategy's longs and shorts on random days and record how often the mean per trade matches it.

    r_all holds each day's 10:00-10:30 long return net of the stop for a long and for a short, as two columns.
    """
    rng = np.random.default_rng(seed)
    n_long, n_short, n = int((pos > 0).sum()), int((pos < 0).sum()), len(pos)
    means = np.empty(draws)
    for i in range(draws):
        idx = rng.permutation(n)
        lo, sh = idx[:n_long], idx[n_long:n_long + n_short]
        means[i] = np.concatenate([r_all[lo, 0], r_all[sh, 1]]).mean()
    return {"draws": draws, "share_at_least": float(np.mean(means >= actual_mean - 1e-15)),
            "p05": float(np.quantile(means, 0.05)), "p50": float(np.median(means)), "p95": float(np.quantile(means, 0.95)),
            "means": means}


# ---------------- the submitted script, run unchanged on Alpaca bars ----------------

def submitted_module():
    spec = importlib.util.spec_from_file_location("spy_submitted", ROOT / "original_python" / "spy_trading_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def submitted_run(bars: pd.DataFrame, sub: dict, example: str) -> dict:
    """Feed the script's own functions the Alpaca bars its Yahoo download would have covered on its run date."""
    mod = submitted_module()
    today_utc = pd.Timestamp(str(sub["run_date"])) + pd.Timedelta(days=1)   # 23:33 CST is already the 24th in UTC
    start = max(pd.Timestamp(str(sub["requested_start"])), today_utc - pd.Timedelta(days=sub["lookback_days"]))
    end = pd.Timestamp(example) + pd.Timedelta(days=sub["end_offset_days"])
    day = pd.Series(bars.index.tz_localize(None).normalize(), index=bars.index)
    b = bars.loc[((day >= start) & (day < end)).to_numpy()]
    df = b.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]
    with contextlib.redirect_stdout(io.StringIO()):
        ds = mod.build_dataset(df)
        tr = ds[ds.index < pd.Timestamp(example).date()].copy()
        model, scaler, cv, coef = mod.train_model(tr)
        bt = mod.run_backtest(model, scaler, tr)
        pr = mod.predict_today(model, scaler, df, example)
    traded = bt[bt["Signal"] != 0]
    return {"window_start": str(start.date()), "window_end_excl": str(end.date()), "n_train_days": int(len(tr)),
            "first_day": str(tr.index.min()), "last_day": str(tr.index.max()),
            "cv_folds": [float(x) for x in cv], "cv_mean": float(np.mean(cv)),
            "n_trades_in_sample": int(len(traded)), "in_sample_total": float(bt["Cum_Strategy"].iloc[-1]),
            "in_sample_long_total": float(bt["Cum_BH"].iloc[-1]),
            "example": {k: (float(pr[k]) if isinstance(pr[k], (int, float, np.floating)) else str(pr[k]).strip())
                        for k in ("F1", "F2", "F3", "F4", "F5", "Y", "Y_hat", "C_1000", "C_1030", "Action")},
            "coef": {r["Feature"].split()[0]: float(r["Coefficient"]) for _, r in coef.iterrows()}}
