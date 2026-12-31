"""Tests that run without a network or the cached data in data/."""
import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tenam import features as F, models as M  # noqa: E402
from tenam.config import load_config  # noqa: E402
from tenam.run_all import code_facts  # noqa: E402

CFG = load_config()
TZ = "America/Chicago"


def synthetic_bars(n_days=6, seed=0) -> pd.DataFrame:
    """Random-walk 5-minute bars, 8:30 to 14:55 Central, on consecutive weekdays, in data.regular_session's layout."""
    rng = np.random.default_rng(seed)
    rows, d, price = [], date(2026, 1, 5), 500.0
    while len(rows) < n_days * 78:
        if d.weekday() < 5:
            for k in range(78):
                t = (datetime(2000, 1, 1, 8, 30) + timedelta(minutes=5 * k)).time()
                o = price
                c = o * (1 + rng.normal(0, 0.001))
                h, lo = max(o, c) * (1 + abs(rng.normal(0, 4e-4))), min(o, c) * (1 - abs(rng.normal(0, 4e-4)))
                rows.append((datetime.combine(d, t), o, h, lo, c, float(rng.integers(1e5, 1e6)), d, t))
                price = c
        d += timedelta(days=1)
    b = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "date", "time"])
    b["session_close"] = datetime(2000, 1, 1, 15, 0).time()
    return b.set_index(pd.DatetimeIndex(b.pop("ts")).tz_localize(TZ))


def test_f5_equals_chaikin_money_flow():
    t = F.day_table(synthetic_bars())
    assert (t["F5"] - t["cmf"]).abs().max() < 1e-3
    assert t["F1"].between(0, 1).all() and t["F5"].between(-1, 1).all()


def test_features_by_hand():
    b = synthetic_bars()
    t = F.day_table(b)
    d = t.index[2]
    day = b.loc[b["date"] == d].set_index("time")
    m = day.iloc[:18]
    c = m["close"].to_numpy()
    assert np.isclose(t.loc[d, "F1"], (c[-1] - m["low"].min()) / (m["high"].max() - m["low"].min()))
    assert np.isclose(t.loc[d, "F3"], m["volume"].iloc[15:].sum() / m["volume"].iloc[:15].mean())
    assert np.isclose(t.loc[d, "F4"], (c[17] / c[15] - 1) - (c[15] / c[13] - 1))
    assert np.isclose(t.loc[d, "Y"], day["close"].iloc[23] / c[17] - 1)         # the 10:25 bar's close
    assert np.isclose(t.loc[d, "Y_1035"], day["close"].iloc[24] / c[17] - 1)    # the 10:30 bar's close
    prev = b.loc[b["date"] == t.index[1], "close"].to_numpy()[-2:]
    assert np.isclose(t.loc[d, "F2"], F.ema_last(c[None, -5:], 5)[0] / F.ema_last(np.r_[prev, c][None, :], 20)[0] - 1)
    assert t.index[0] != b["date"].min()                                         # the first day has no prior session


def test_matches_submitted_script_where_they_agree():
    """The script's F1, F4 and its Y (to 10:35) equal mine; its F5 is my gap; its F3 is the report's over 3."""
    b = synthetic_bars()
    t = F.day_table(b)
    mod = M.submitted_module()
    df = b.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]
    d = t.index[3]
    prev_close = b.loc[b["date"] == t.index[2], "close"].iloc[-1]
    row = mod.build_features_for_day(df, d, prev_close)
    for a, k in (("F1", "F1"), ("F4", "F4"), ("F5", "gap")):
        assert np.isclose(row[a], t.loc[d, k]), a
    assert np.isclose(row["F3"] * 3, t.loc[d, "F3"])
    assert np.isclose(row["Y"] / 100, t.loc[d, "Y_1035"])


def test_code_facts():
    src = (ROOT / "original_python" / "spy_trading_model.py").read_text(encoding="utf-8")
    f = code_facts(src)
    assert f["f5_uses_prev_close"] and not f["f5_uses_volume"] and f["y_window"]


def test_stop_and_costs():
    t = pd.DataFrame({"Y": [0.003, -0.003, 0.001, 0.001], "entry": [100.0] * 4,
                      "low_after": [99.9, 99.7, 99.9, 99.9], "high_after": [100.4, 100.1, 100.25, 100.1]})
    pos = np.array([1.0, 1.0, -1.0, 0.0])
    r = F.trade_returns(t, pos, 0.002, 1.0)
    assert np.allclose(r, [0.003 - 2e-4, -0.002 - 2e-4, -0.002 - 2e-4, 0.0])
    r0 = F.trade_returns(t, pos, None, 0.0)
    assert np.allclose(r0, [0.003, -0.003, -0.001, 0.0])
    assert list(F.positions(np.array([0.61, 0.5, 0.39]), 0.6, 0.4)) == [1, 0, -1]


def test_results_consistent():
    p = ROOT / "reports" / "results.json"
    if not p.exists():
        pytest.skip("run python -m tenam.run_all first")
    R = json.loads(p.read_text(encoding="utf-8"))
    assert R["n_claims"] == len(CFG["claims"])
    assert R["n_claims_hold"] == sum(R["claims"].values())
    assert R["split"]["train"]["last"] < R["split"]["validation"]["first"] < R["split"]["test"]["first"]


@pytest.mark.parametrize("tool", ["tools/render.py", "tools/make_notebook.py"])
def test_text_in_sync(tool):
    r = subprocess.run([sys.executable, str(ROOT / tool), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
