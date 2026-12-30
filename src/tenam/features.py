"""Y and the five features, as my first version defines them, computed for every day at once.

All prices come from 5-minute bars labelled by their start time in Central time. P_0 ... P_18 are the opens of the
nineteen bars from 8:30 to 10:00, so P_18 is the price at 10:00 and the entry price.

    Y  = close of the last regular bar / P_18 - 1
    X1 = P_18 / P_0 - 1
    X2 = sample sd (ddof 1) of the eighteen returns P_i / P_(i-1) - 1
    X3 = volume of the eighteen bars 8:30-9:55 / mean of the same on the prior 10 trading days
    X4 = 100 - 100 / (1 + RS), RS = mean gain / mean loss over the last 14 changes P_i - P_(i-1)
    X5 = (VIX now - mean of the prior 20 days) / sd of the prior 20 days

A day without all nineteen bars from 8:30 to 10:00 gets no features, as in the first version. X3 and X5 also need
their look-back days to be complete.
"""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

FEATURES = ["X1", "X2", "X3", "X4", "X5"]
NAMES = {"X1": "opening range return", "X2": "opening-window volatility", "X3": "relative morning volume",
         "X4": "RSI-14 at 10:00", "X5": "VIX regime z-score"}


def _grid(start: str, end: str, minutes: int) -> list[time]:
    t = pd.date_range(f"2000-01-01 {start}", f"2000-01-01 {end}", freq=f"{minutes}min")
    return [x.time() for x in t]


def morning_arrays(bars: pd.DataFrame, hw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Opens of the 8:30-10:00 bars and volumes of the 8:30-9:55 bars, one row per day (NaN where a bar is missing)."""
    m = hw["bar_minutes"]
    t_open, t_dec = hw["session_open"], hw["decision_time"]
    price_times = _grid(t_open, t_dec, m)                      # 19 times
    vol_times = price_times[:-1]                               # 18 times, before the decision bar
    o = bars.pivot_table(index="date", columns="time", values="open", aggfunc="first")
    v = bars.pivot_table(index="date", columns="time", values="volume", aggfunc="first")
    return o.reindex(columns=price_times), v.reindex(columns=vol_times)


def rsi_simple(changes: np.ndarray, periods: int) -> np.ndarray:
    """RSI on the last `periods` changes of each row with simple averages, as the first version computes it."""
    last = changes[:, -periods:]
    gain = np.where(last > 0, last, 0.0).mean(axis=1)
    loss = np.where(last < 0, -last, 0.0).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100.0 - 100.0 / (1.0 + gain / loss)
    rsi = np.where(loss == 0, 100.0, rsi)
    rsi = np.where((gain == 0) & (loss > 0), 0.0, rsi)
    return rsi


def trailing_ratio(x: pd.Series, lookback: int) -> pd.Series:
    """x over the mean of its previous `lookback` values; NaN unless all of them exist."""
    prev = x.shift(1).rolling(lookback, min_periods=lookback).mean()
    return x / prev


def trailing_z(x: pd.Series, lookback: int) -> pd.Series:
    """(x - mean of the previous `lookback` values) / their sample sd; NaN unless all of them exist."""
    prev = x.shift(1).rolling(lookback, min_periods=lookback)
    return (x - prev.mean()) / prev.std(ddof=1)


def qqq_features(bars: pd.DataFrame, hw: dict, fv: dict) -> pd.DataFrame:
    """X1 to X4 and Y for every day in `bars` (X5 is added separately)."""
    opens, vols = morning_arrays(bars, hw)
    p = opens.to_numpy()
    complete = ~np.isnan(p).any(axis=1)
    rets = p[:, 1:] / p[:, :-1] - 1
    out = pd.DataFrame(index=opens.index)
    out["X1"] = p[:, -1] / p[:, 0] - 1
    out["X2"] = np.std(rets, axis=1, ddof=1)
    out["X4"] = rsi_simple(np.diff(p, axis=1), fv["rsi_periods"])
    vol = vols.sum(axis=1, min_count=vols.shape[1]).where(vols.notna().all(axis=1))
    out["X3"] = trailing_ratio(vol, fv["volume_lookback"])
    last_close = bars.groupby("date")["close"].last()
    out["entry"] = p[:, -1]
    out["exit"] = last_close.reindex(out.index)
    out["Y"] = out["exit"] / out["entry"] - 1
    out.loc[~complete, ["X1", "X2", "X4", "Y"]] = np.nan
    return out[["X1", "X2", "X3", "X4", "Y", "entry", "exit"]]


def vix_exact(vix_bars: pd.DataFrame, hw: dict, lookback: int) -> pd.Series:
    """X5 as designed: the VIX at the 10:00 bar's open against the prior `lookback` days' 10:00 values."""
    t = pd.Timestamp(f"2000-01-01 {hw['decision_time']}").time()
    at10 = vix_bars.loc[vix_bars["time"] == t].groupby("date")["open"].first()
    at10 = at10.reindex(sorted(set(vix_bars["date"])))   # a VIX day without a 10:00 bar breaks the look-back
    return trailing_z(at10, lookback).rename("X5")


def vix_open_proxy(vix_daily: pd.DataFrame, lookback: int) -> pd.Series:
    """X5 for the long sample: the day's VIX opening level against the prior `lookback` openings."""
    return trailing_z(vix_daily["open"], lookback).rename("X5")


def full_table(qqq: pd.DataFrame, x5: pd.Series) -> pd.DataFrame:
    """Features and Y on the days where all five features and Y exist."""
    t = qqq.join(x5, how="left")
    return t.dropna(subset=FEATURES + ["Y"])[FEATURES + ["Y", "entry", "exit"]]
