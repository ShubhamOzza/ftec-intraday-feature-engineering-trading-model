"""Downloads, caching and data profiles.

Three sources, all cached in data/ (not in git, since neither vendor allows redistribution) with the retrieval time,
so a rerun uses the same numbers.

* Alpaca's consolidated (SIP) 5-minute bars for QQQ from 2016 to 2026, raw prices, with Alpaca's trading calendar
  for the early closes. The keys are read from the environment variables named in config.yaml.
* Yahoo Finance 5-minute bars for QQQ and the VIX, which Yahoo keeps for the last 60 days only. These are the bars my
  first version used.
* Yahoo Finance daily bars for the VIX, for the long-sample X5.

Every bar is labelled by its start time in US Central time, so the 10:00 bar runs from 10:00 to 10:05 and its open is
the price at 10:00.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import ROOT

DATA = ROOT / "data"
TZ = "America/Chicago"
COLS = ["open", "high", "low", "close", "volume"]


def _stamp(meta_path, info: dict) -> None:
    meta_path.write_text(json.dumps({**info, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                    indent=1), encoding="utf-8")


def _meta(meta_path) -> dict:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _alpaca_headers(cfg: dict) -> dict:
    kid, sec = cfg["data"]["key_env"]
    if not os.environ.get(kid) or not os.environ.get(sec):
        raise RuntimeError(f"Set {kid} and {sec} to download Alpaca bars (or copy a cached data/ folder).")
    return {"APCA-API-KEY-ID": os.environ[kid], "APCA-API-SECRET-KEY": os.environ[sec]}


def alpaca_calendar(cfg: dict) -> pd.DataFrame:
    """One row per trading day: date, open and close in Central time (the API gives Eastern)."""
    path, meta_path = DATA / "alpaca_calendar.csv", DATA / "alpaca_calendar.json"
    d = cfg["data"]
    if d.get("refresh") or not path.exists():
        import requests
        r = requests.get("https://paper-api.alpaca.markets/v2/calendar", headers=_alpaca_headers(cfg),
                         params={"start": str(d["start"]), "end": str(d["end"])}, timeout=60)
        r.raise_for_status()
        DATA.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r.json())[["date", "open", "close"]].to_csv(path, index=False)
        _stamp(meta_path, {"source": "Alpaca trading calendar, /v2/calendar"})
    cal = pd.read_csv(path)
    out = pd.DataFrame({"date": pd.to_datetime(cal["date"]).dt.date})
    for col in ("open", "close"):        # Eastern to Central is one hour on every day of the year
        t = pd.to_datetime(cal[col], format="%H:%M") - pd.Timedelta(hours=1)
        out[col] = t.dt.time
    return out


def alpaca_bars(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Regular-session 5-minute bars of QQQ, indexed by bar start in Central time."""
    d = cfg["data"]
    path, meta_path = DATA / "alpaca_qqq_5m.parquet", DATA / "alpaca_qqq_5m.json"
    if d.get("refresh") or not path.exists():
        import requests
        headers, rows = _alpaca_headers(cfg), []
        start = pd.Timestamp(str(d["start"]))
        stop = pd.Timestamp(str(d["end"])) + pd.Timedelta(days=1)
        while start < stop:                  # one month per request chain keeps the pages small
            end = min(start + pd.DateOffset(months=1), stop)
            params = {"timeframe": "5Min", "start": start.strftime("%Y-%m-%dT00:00:00Z"),
                      "end": end.strftime("%Y-%m-%dT00:00:00Z"), "feed": d["bars_feed"],
                      "adjustment": d["bars_adjustment"], "limit": 10000}
            while True:
                r = requests.get(d["bars_url"].format(symbol=d["ticker"]), headers=headers, params=params, timeout=60)
                r.raise_for_status()
                js = r.json()
                rows.extend(js.get("bars") or [])
                if not js.get("next_page_token"):
                    break
                params["page_token"] = js["next_page_token"]
            start = end
        raw = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        raw["t"] = pd.to_datetime(raw["t"], utc=True)
        raw = raw.drop_duplicates("t").set_index("t").sort_index()[COLS]
        DATA.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path)
        _stamp(meta_path, {"source": d["bars_source"], "n_bars_all_hours": int(len(raw))})
    raw = pd.read_parquet(path)
    raw.index = raw.index.tz_convert(TZ)
    return regular_session(raw, alpaca_calendar(cfg)), _meta(meta_path)


def regular_session(bars: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Keep bars that start at or after the open and before the close of that day's session (early closes included)."""
    b = bars.copy()
    b["date"], b["time"] = b.index.date, b.index.time
    sess = cal.rename(columns={"open": "session_open", "close": "session_close"})
    b = b.merge(sess, on="date", how="inner")
    keep = (b["time"] >= b["session_open"]) & (b["time"] < b["session_close"])
    out = b.loc[keep].copy()
    out.index = pd.to_datetime([datetime.combine(dd, tt) for dd, tt in zip(out["date"], out["time"])]).tz_localize(TZ)
    return out[COLS + ["date", "time", "session_close"]]


def yahoo_5m(cfg: dict, ticker: str) -> tuple[pd.DataFrame, dict]:
    """Yahoo's last 60 days of 5-minute bars, as my first version downloaded them (auto_adjust=False)."""
    safe = ticker.replace("^", "")
    path, meta_path = DATA / f"yahoo_{safe}_5m.parquet", DATA / f"yahoo_{safe}_5m.json"
    if cfg["data"].get("refresh") or not path.exists():
        import yfinance as yf
        df = yf.download(ticker, period=cfg["data"]["yahoo_5m_period"], interval="5m", progress=False,
                         auto_adjust=False)
        df.columns = [c[0].lower() for c in df.columns]
        DATA.mkdir(parents=True, exist_ok=True)
        df[COLS].to_parquet(path)
        _stamp(meta_path, {"source": f"Yahoo Finance {ticker} 5-minute bars via yfinance, period 60d"})
    df = pd.read_parquet(path)
    df.index = df.index.tz_convert(TZ)
    df["date"], df["time"] = df.index.date, df.index.time
    return df, _meta(meta_path)


def vix_daily(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Daily VIX open and close from Yahoo, from two months before the bar sample (for the 20-day warm-up)."""
    path, meta_path = DATA / "yahoo_VIX_daily.csv", DATA / "yahoo_VIX_daily.json"
    if cfg["data"].get("refresh") or not path.exists():
        import yfinance as yf
        start = (pd.Timestamp(str(cfg["data"]["start"])) - pd.Timedelta(days=60)).date()
        end = (pd.Timestamp(str(cfg["data"]["end"])) + pd.Timedelta(days=1)).date()
        df = yf.download("^VIX", start=str(start), end=str(end), interval="1d", progress=False, auto_adjust=False)
        df.columns = [c[0].lower() for c in df.columns]
        DATA.mkdir(parents=True, exist_ok=True)
        df[["open", "high", "low", "close"]].to_csv(path)
        _stamp(meta_path, {"source": cfg["data"]["vix_daily"]})
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = df.index.date
    return df, _meta(meta_path)


def first_version_tables(root=ROOT) -> dict[str, pd.DataFrame]:
    """The feature, prediction and backtest tables my first version saved."""
    out = {}
    for name in ("feature_table", "predictions_table", "strategy_backtest"):
        t = pd.read_csv(root / "original_python" / "outputs" / f"{name}.csv", parse_dates=["date"])
        t["date"] = t["date"].dt.date
        out[name] = t
    return out


def profile_bars(b: pd.DataFrame) -> dict:
    """Sessions, bars per session, gaps and zero-volume bars."""
    per_day = b.groupby("date").size()
    full = per_day[per_day == 78]
    return {"n_bars": int(len(b)), "n_days": int(per_day.size), "first_day": str(per_day.index.min()),
            "last_day": str(per_day.index.max()), "n_full_days": int(full.size),
            "n_short_days": int((per_day < 78).sum()), "min_bars": int(per_day.min()), "max_bars": int(per_day.max()),
            "n_zero_volume": int((b["volume"] == 0).sum()),
            "n_bad_hilo": int(((b["high"] < b[["open", "close"]].max(axis=1)) |
                               (b["low"] > b[["open", "close"]].min(axis=1))).sum())}
