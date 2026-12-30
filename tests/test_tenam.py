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
from tenam.run_all import _first_version_module, first_version_check  # noqa: E402

CFG = load_config()
HW, FV = CFG["homework"], CFG["first_version"]


def synthetic_bars(n_days=30, seed=0) -> pd.DataFrame:
    """Random-walk 5-minute bars, 8:30 to 14:55 Central, on consecutive weekdays."""
    rng = np.random.default_rng(seed)
    rows, d, price = [], date(2026, 1, 5), 500.0
    while len(rows) < n_days * 78:
        if d.weekday() < 5:
            for k in range(78):
                t = (datetime(2000, 1, 1, 8, 30) + timedelta(minutes=5 * k)).time()
                o = price
                price *= 1 + rng.normal(0, 0.001)
                rows.append({"date": d, "time": t, "open": o, "close": price, "high": max(o, price),
                             "low": min(o, price), "volume": float(rng.integers(1e5, 1e6))})
        d += timedelta(days=1)
    b = pd.DataFrame(rows)
    b["session_close"] = pd.Timestamp("2000-01-01 15:00").time()
    return b


def test_features_match_first_version_code():
    """My vectorised features equal the first version's own per-day functions."""
    fvm = _first_version_module()
    b = synthetic_bars()
    frames = {d: g.set_index("time").rename(columns={"open": "Open", "close": "Close", "volume": "Volume"})
              [["Open", "Close", "Volume"]] for d, g in b.groupby("date")}
    dates = sorted(frames)
    mine = F.qqq_features(b, HW, FV)
    for d in dates[FV["volume_lookback"]:]:
        assert np.isclose(mine.loc[d, "X1"], fvm.feature_X1_opening_range_return(frames, d))
        assert np.isclose(mine.loc[d, "X2"], fvm.feature_X2_opening_window_volatility(frames, d))
        assert np.isclose(mine.loc[d, "X3"], fvm.feature_X3_relative_morning_volume(frames, d, dates))
        assert np.isclose(mine.loc[d, "X4"], fvm.feature_X4_rsi_14(frames, d))
        assert np.isclose(mine.loc[d, "Y"], fvm.target_Y(frames, d))


def test_vix_exact_matches_first_version_code():
    fvm = _first_version_module()
    b = synthetic_bars(seed=1)
    frames = {d: g.set_index("time").rename(columns={"open": "Open", "close": "Close", "volume": "Volume"})
              [["Open", "Close", "Volume"]] for d, g in b.groupby("date")}
    dates = sorted(frames)
    mine = F.vix_exact(b, HW, FV["vix_lookback"])
    for d in dates[FV["vix_lookback"]:]:
        assert np.isclose(mine.loc[d], fvm.feature_X5_vix_regime_zscore(frames, d, dates))


def test_missing_morning_bar_drops_the_day():
    b = synthetic_bars()
    d = sorted(set(b["date"]))[15]
    b = b.drop(b.index[(b["date"] == d) & (b["time"] == pd.Timestamp("2000-01-01 09:15").time())])
    out = F.qqq_features(b, HW, FV)
    assert out.loc[d, ["X1", "X2", "X4", "Y"]].isna().all()
    assert out["X3"].iloc[16:26].isna().all()        # the broken day sits in their 10-day look-back


def test_trailing_z_uses_only_earlier_days():
    x = pd.Series(np.arange(30, dtype=float))
    z1 = F.trailing_z(x, 20)
    x2 = x.copy()
    x2.iloc[25] = 1e6
    z2 = F.trailing_z(x2, 20)
    assert np.allclose(z1.iloc[:25].dropna(), z2.iloc[:25].dropna())


def test_rsi_edges():
    up = np.ones((1, 18))
    down = -np.ones((1, 18))
    flat = np.zeros((1, 18))
    assert F.rsi_simple(up, 14)[0] == 100 and F.rsi_simple(down, 14)[0] == 0 and F.rsi_simple(flat, 14)[0] == 100


def test_r2_os():
    y = np.array([0.01, -0.02, 0.005])
    assert M.r2_os(y, y, np.zeros(3)) == 1.0
    assert M.r2_os(y, np.zeros(3), np.zeros(3)) == 0.0


def test_positions_and_costs():
    pos = M.positions([0.002, -0.002, 0.001], 0.0015)
    assert list(pos) == [1, -1, 0]
    r = M.strategy([0.01, 0.01, 0.01], pos, cost_bps=1.0)
    assert np.allclose(r, [0.01 - 2e-4, -0.01 - 2e-4, 0.0])


def test_first_version_reproduces():
    out, _, _ = first_version_check(CFG)
    assert out["yhat_gap"] < 1e-12 and out["total_gap"] < 1e-12 and out["position_mismatches"] == 0
    assert not out["overlay_in_code"] and out["strategy_line_present"]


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
