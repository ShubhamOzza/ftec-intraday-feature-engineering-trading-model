"""Y and the five features, as my submitted report defines them, computed for every day at once.

Bars are labelled by their start time in Central time. C(t) below is the close of the bar that ends at t, so C(10:00)
is the close of the 9:55 bar. Index k = 0 ... 17 runs over the eighteen bars 8:30 ... 9:55.

    Y  = C(10:30) / C(10:00) - 1                       (the 10:25 bar's close over the 9:55 bar's close)
    F1 = (C_17 - min low_k) / (max high_k - min low_k)
    F2 = EMA5 / EMA20 - 1, EMAs of the 5 and the 20 most recent closes ending with C_17 (the 20 reach two bars into
         the prior session), alpha = 2 / (n + 1), each started at the first close of its window
    F3 = (V_15 + V_16 + V_17) / (sum V_0..V_14 / 15)
    F4 = (C_17 / C_15 - 1) - (C_15 / C_13 - 1)
    F5 = sum (2 bp_k - 1) V_k / sum V_k,  bp_k = (C_k - L_k) / (H_k - L_k + 0.0001)

Two more columns come from the submitted script: `gap`, its F5 (the 8:30 open over the prior session's last close,
minus 1, in percent), and `Y_1035`, its Y (the 10:30 bar's close over C_17). `cmf` is Chaikin Money Flow over the
same eighteen bars, to compare with F5.
"""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

FEATURES = ["F1", "F2", "F3", "F4", "F5"]
NAMES = {"F1": "opening range position", "F2": "EMA trend ratio", "F3": "relative volume surge",
         "F4": "price acceleration", "F5": "volume-weighted price pressure", "gap": "overnight gap"}


def _grid(start: str, n: int, minutes: int = 5) -> list[time]:
    t = pd.date_range(f"2000-01-01 {start}", periods=n, freq=f"{minutes}min")
    return [x.time() for x in t]


MORNING = _grid("08:30", 18)          # 8:30 ... 9:55
AFTER = _grid("10:00", 7)             # 10:00 ... 10:30 (the 10:30 bar is only for the script's Y)


def ema_last(x: np.ndarray, span: int) -> np.ndarray:
    """EMA of each row of x (oldest first), started at the row's first value; returns the last value per row."""
    a = 2.0 / (span + 1)
    e = x[:, 0].astype(float).copy()
    for j in range(1, x.shape[1]):
        e = a * x[:, j] + (1 - a) * e
    return e


def _wide(bars: pd.DataFrame, col: str, times: list[time]) -> pd.DataFrame:
    sub = bars.loc[bars["time"].isin(times), ["date", "time", col]]
    return sub.pivot(index="date", columns="time", values=col).reindex(columns=times)


def day_table(bars: pd.DataFrame, eps: float = 1e-4) -> pd.DataFrame:
    """One row per day with every feature, both targets, and the prices the strategy needs."""
    C, H, L, V, O = (_wide(bars, c, MORNING) for c in ("close", "high", "low", "volume", "open"))
    Ca, Ha, La = (_wide(bars, c, AFTER) for c in ("close", "high", "low"))
    last = bars.groupby("date").tail(2).groupby("date")["close"].apply(list)   # the session's last two closes
    days = C.index
    prior = last.shift(1).reindex(days)                                       # previous session's last two
    ok = C.notna().all(axis=1) & H.notna().all(axis=1) & L.notna().all(axis=1) & V.notna().all(axis=1)
    ok &= Ca.iloc[:, :6].notna().all(axis=1) & Ha.iloc[:, :6].notna().all(axis=1) & La.iloc[:, :6].notna().all(axis=1)
    ok &= prior.apply(lambda v: isinstance(v, list) and len(v) == 2)
    days = days[ok.to_numpy()]
    c, h, l, v = (X.loc[days].to_numpy(float) for X in (C, H, L, V))
    p2 = np.array([prior[d] for d in days], float)
    entry = c[:, 17]

    out = pd.DataFrame(index=pd.Index(days, name="date"))
    out["F1"] = (entry - l.min(1)) / (h.max(1) - l.min(1))
    out["F2"] = ema_last(c[:, -5:], 5) / ema_last(np.hstack([p2, c]), 20) - 1
    out["F3"] = v[:, 15:18].sum(1) / (v[:, :15].sum(1) / 15)
    out["F4"] = (c[:, 17] / c[:, 15] - 1) - (c[:, 15] / c[:, 13] - 1)
    bp = (c - l) / (h - l + eps)
    out["F5"] = ((2 * bp - 1) * v).sum(1) / v.sum(1)
    rng = h - l
    clv = np.where(rng > 0, ((c - l) - (h - c)) / np.where(rng > 0, rng, 1), 0.0)
    out["cmf"] = (clv * v).sum(1) / v.sum(1)
    out["gap"] = (O.loc[days].to_numpy(float)[:, 0] / p2[:, 1] - 1) * 100
    out["entry"] = entry
    out["exit"] = Ca.loc[days].to_numpy(float)[:, 5]                  # the 10:25 bar's close = 10:30 price
    out["low_after"] = La.loc[days].to_numpy(float)[:, :6].min(1)     # 10:00 to 10:30
    out["high_after"] = Ha.loc[days].to_numpy(float)[:, :6].max(1)
    out["Y"] = out["exit"] / entry - 1
    c1030 = Ca.loc[days].to_numpy(float)[:, 6]
    out["Y_1035"] = c1030 / entry - 1                                  # NaN when the 10:30 bar is missing
    out["up"] = (out["Y"] > 0).astype(int)
    return out


def trade_returns(t: pd.DataFrame, pos: np.ndarray, stop: float | None, cost_bps: float) -> np.ndarray:
    """Net return of each day's position: exit at 10:30, or at the stop if the 10:00-10:30 bars touch it."""
    pos = np.asarray(pos, float)
    gross = pos * t["Y"].to_numpy()
    if stop is not None:
        hit_long = t["low_after"].to_numpy() <= t["entry"].to_numpy() * (1 - stop)
        hit_short = t["high_after"].to_numpy() >= t["entry"].to_numpy() * (1 + stop)
        gross = np.where((pos > 0) & hit_long, -stop, gross)
        gross = np.where((pos < 0) & hit_short, -stop, gross)
    return gross - (pos != 0) * 2 * cost_bps / 1e4


def positions(p: np.ndarray, hi: float, lo: float) -> np.ndarray:
    return np.where(p > hi, 1.0, np.where(p < lo, -1.0, 0.0))
