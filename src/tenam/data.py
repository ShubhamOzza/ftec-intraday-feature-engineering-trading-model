"""Downloads, caching and data profiles.

One source: Alpaca's consolidated (SIP) 5-minute bars for SPY from 2016 to 2026, raw prices, with Alpaca's trading
calendar for the early closes. Both are cached in data/ (not in git, since the vendor does not allow redistribution)
with the retrieval time, so a rerun uses the same numbers. The keys are read from the environment variables named in
config.yaml.

Every bar is labelled by its start time in US Central time, so the 9:55 bar runs from 9:55 to 10:00 and its close is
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
    """Regular-session 5-minute bars of the ticker, indexed by bar start in Central time."""
    d = cfg["data"]
    name = f"alpaca_{d['ticker'].lower()}_5m"
    path, meta_path = DATA / f"{name}.parquet", DATA / f"{name}.json"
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
