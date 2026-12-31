"""
==============================================================================
 SPY Algorithmic Trading Model — 10:00 AM CST Decision
 Course Assignment Implementation
==============================================================================
 Features:
   F1 - Opening Range Position         (8:30–10:00 AM price location)
   F2 - EMA Ratio (5-period / 20-period)
   F3 - Relative Volume Surge
   F4 - Price Acceleration (2nd derivative of price)
   F5 - Overnight Gap

 Target (Y): 30-minute forward return from 10:00 → 10:30 AM
 Model:      Logistic Regression → P(Y > 0)
 Strategy:   BUY if Ŷ > 0.60 | SHORT if Ŷ < 0.40 | No trade otherwise
==============================================================================
"""

# ── Dependencies ──────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (accuracy_score, classification_report,
                             roc_auc_score, roc_curve, confusion_matrix)
from datetime import datetime, date
import pytz

# ── Configuration ─────────────────────────────────────────────────────────────
TICKER          = "SPY"
INTERVAL        = "5m"
# Yahoo Finance restricts 5-min data to the last 60 days.
# TRAIN_START is auto-clamped to 58 days before today at runtime.
TRAIN_START     = "2025-10-01"      # Desired start (will be auto-clamped)
PREDICTION_DATE = "2026-02-17"      # The target prediction date
LONG_THRESHOLD  = 0.60              # BUY  signal threshold
SHORT_THRESHOLD = 0.40              # SHORT signal threshold
STOP_LOSS_PCT   = 0.0020            # 0.20% stop-loss
CST             = pytz.timezone("America/Chicago")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — DATA DOWNLOAD & PREPARATION
# ══════════════════════════════════════════════════════════════════════════════

def download_data(ticker: str, start: str, end: str, interval: str = "5m") -> pd.DataFrame:
    """
    Download 5-minute OHLCV data and convert to CST.

    Yahoo Finance hard-limits 5-min data to the last 60 days.
    This function automatically clamps the start date and downloads
    in 7-day chunks to maximise the available history.
    """
    from datetime import timedelta, date as date_type

    # ── Clamp start to 58 days before today (Yahoo's limit is 60 days) ───────
    today        = datetime.now(tz=pytz.UTC).date()
    max_lookback = today - timedelta(days=58)
    req_start    = pd.to_datetime(start).date()
    actual_start = max(req_start, max_lookback)
    actual_end   = pd.to_datetime(end).date()

    if req_start < max_lookback:
        print(f"\n  ⚠️  Yahoo Finance only provides 5-min data for the last 60 days.")
        print(f"     Requested start {req_start} → clamped to {actual_start}.")

    print(f"\n{'='*60}")
    print(f"  Downloading {ticker} {interval} data  [{actual_start} → {actual_end}]")
    print(f"{'='*60}")

    # ── Download in 7-day chunks to avoid Yahoo throttling ───────────────────
    all_chunks = []
    chunk_start = actual_start
    while chunk_start < actual_end:
        chunk_end = min(chunk_start + timedelta(days=7), actual_end)
        try:
            chunk = yf.download(
                ticker,
                start=chunk_start.strftime("%Y-%m-%d"),
                end=chunk_end.strftime("%Y-%m-%d"),
                interval=interval,
                auto_adjust=True,
                progress=False,
            )
            if not chunk.empty:
                all_chunks.append(chunk)
        except Exception as e:
            print(f"  ⚠️  Chunk {chunk_start}→{chunk_end} failed: {e}")
        chunk_start = chunk_end

    if not all_chunks:
        raise ValueError(
            "No data returned from Yahoo Finance.\n"
            "  • 5-min data is limited to the last 60 days.\n"
            f"  • Today is {today}; valid start is {max_lookback} or later.\n"
            "  • Check your internet connection and try again."
        )

    df = pd.concat(all_chunks)
    df = df[~df.index.duplicated(keep="first")]          # remove overlap
    df.sort_index(inplace=True)

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(CST)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)

    print(f"  ✓ Downloaded {len(df):,} bars  |  "
          f"Date range: {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def compute_ema(prices: np.ndarray, span: int) -> float:
    """Compute EMA of a price series; returns the last value."""
    alpha = 2.0 / (span + 1)
    ema = prices[0]
    for p in prices[1:]:
        ema = alpha * p + (1 - alpha) * ema
    return ema


def build_features_for_day(df: pd.DataFrame, day: date,
                            prev_close: float) -> dict | None:
    """
    Given 5-min data and a trading day, compute all 5 features
    using bars from 8:30 AM to 9:55 AM CST (inclusive).

    Returns dict with F1–F5, Y (if 10:30 bar available), and metadata.
    Returns None if insufficient data.
    """
    # ── Filter to this day, 8:30 AM → 10:30 AM ──────────────────────────────
    day_df = df[df.index.date == day].copy()
    session = day_df.between_time("08:30", "10:30")
    if len(session) < 22:           # need ≥22 bars (8:30→10:30 = 19 bars min)
        return None

    pre = session.between_time("08:30", "09:55")   # 18 bars max
    if len(pre) < 20:
        pre = session.between_time("08:30", "09:55")
    if len(pre) < 4:
        return None

    closes   = pre["Close"].values
    highs    = pre["High"].values
    lows     = pre["Low"].values
    volumes  = pre["Volume"].values
    c_now    = closes[-1]                  # 9:55 AM close = 10:00 AM price

    # ── F1: Opening Range Position ───────────────────────────────────────────
    range_high = highs.max()
    range_low  = lows.min()
    denom = range_high - range_low
    f1 = (c_now - range_low) / denom if denom > 0 else 0.5

    # ── F2: EMA Ratio (EMA5 / EMA20 − 1) ────────────────────────────────────
    if len(closes) >= 20:
        ema5  = compute_ema(closes[-5:],  5)
        ema20 = compute_ema(closes[-20:], 20)
    elif len(closes) >= 5:
        ema5  = compute_ema(closes[-5:],  5)
        ema20 = compute_ema(closes,       len(closes))
    else:
        ema5 = ema20 = c_now
    f2 = (ema5 / ema20 - 1) if ema20 > 0 else 0.0

    # ── F3: Relative Volume Surge ────────────────────────────────────────────
    recent_vol = volumes[-3:].sum()                    # last 3 bars (9:45–9:55)
    prior_vol  = volumes[:-3].mean() if len(volumes) > 3 else volumes.mean()
    f3 = recent_vol / (prior_vol * 3) if prior_vol > 0 else 1.0

    # ── F4: Price Acceleration ───────────────────────────────────────────────
    if len(closes) >= 5:
        ret_recent = (closes[-1] - closes[-3]) / closes[-3]   # last 10-min
        ret_prior  = (closes[-3] - closes[-5]) / closes[-5]   # prior 10-min
        f4 = ret_recent - ret_prior
    else:
        f4 = 0.0

    # ── F5: Overnight Gap ────────────────────────────────────────────────────
    open_830 = pre["Open"].iloc[0]
    f5 = (open_830 - prev_close) / prev_close * 100 if prev_close > 0 else 0.0

    # ── Y: 30-minute forward return ──────────────────────────────────────────
    post = session.between_time("10:25", "10:30")
    if post.empty:
        y = np.nan
        y_binary = np.nan
        c_1030 = np.nan
    else:
        c_1030   = post["Close"].iloc[-1]
        y        = (c_1030 - c_now) / c_now * 100
        y_binary = 1 if y > 0 else 0

    return {
        "date"    : day,
        "F1"      : f1,
        "F2"      : f2,
        "F3"      : f3,
        "F4"      : f4,
        "F5"      : f5,
        "Y"       : y,
        "Y_binary": y_binary,
        "C_1000"  : c_now,
        "C_1030"  : c_1030,
    }


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Loop over all trading days and build the feature/label dataset."""
    print("\n  Building feature dataset...")
    trading_days = sorted(set(df.index.date))
    records = []
    prev_close = None

    for i, day in enumerate(trading_days):
        day_df = df[df.index.date == day]

        # Determine previous close (last bar of prior session)
        if i == 0:
            prev_close = day_df["Open"].iloc[0]   # fallback
        else:
            prev_day = df[df.index.date == trading_days[i - 1]]
            if not prev_day.empty:
                prev_close = prev_day["Close"].iloc[-1]

        row = build_features_for_day(df, day, prev_close)
        if row is not None:
            records.append(row)

    dataset = pd.DataFrame(records).set_index("date")
    dataset.dropna(subset=["Y_binary"], inplace=True)
    print(f"  ✓ Built dataset: {len(dataset)} trading days  |  "
          f"Features: F1–F5  |  Target: Y_binary")
    print(f"    Class balance → UP: {dataset['Y_binary'].mean():.1%}  "
          f"DOWN: {1-dataset['Y_binary'].mean():.1%}")
    return dataset


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = ["F1", "F2", "F3", "F4", "F5"]
FEATURE_NAMES = [
    "F1 – Opening Range Position",
    "F2 – EMA Ratio (5/20)",
    "F3 – Relative Volume Surge",
    "F4 – Price Acceleration",
    "F5 – Overnight Gap",
]


def train_model(train_df: pd.DataFrame):
    """
    Trains a Logistic Regression on historical features.
    Returns: model, scaler, cv_scores
    """
    print("\n  Training Logistic Regression model...")
    X = train_df[FEATURE_COLS].values
    y = train_df["Y_binary"].values.astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    # Time-series cross-validation (no look-ahead)
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        model.fit(X_scaled[train_idx], y[train_idx])
        preds = model.predict(X_scaled[val_idx])
        score = accuracy_score(y[val_idx], preds)
        cv_scores.append(score)
        print(f"    Fold {fold+1}: Accuracy = {score:.3f}")

    # Final fit on all training data
    model.fit(X_scaled, y)
    y_pred   = model.predict(X_scaled)
    y_proba  = model.predict_proba(X_scaled)[:, 1]

    print(f"\n  ✓ CV Mean Accuracy: {np.mean(cv_scores):.3f} "
          f"± {np.std(cv_scores):.3f}")
    print(f"  ✓ Train Accuracy  : {accuracy_score(y, y_pred):.3f}")
    print(f"  ✓ Train ROC-AUC   : {roc_auc_score(y, y_proba):.3f}")

    print("\n  Classification Report (Training Set):")
    print(classification_report(y, y_pred, target_names=["DOWN (0)", "UP (1)"]))

    coef_df = pd.DataFrame({
        "Feature"    : FEATURE_NAMES,
        "Coefficient": model.coef_[0],
    }).sort_values("Coefficient", key=abs, ascending=False)
    print("  Model Coefficients:")
    print(coef_df.to_string(index=False))

    return model, scaler, cv_scores, coef_df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — PREDICTION & TRADING SIGNAL
# ══════════════════════════════════════════════════════════════════════════════

def generate_signal(y_hat: float) -> tuple[str, str]:
    """Returns (action, emoji) based on Ŷ."""
    if y_hat > LONG_THRESHOLD:
        return "BUY  (LONG)", "🟢"
    elif y_hat < SHORT_THRESHOLD:
        return "SHORT SELL", "🔴"
    else:
        return "NO TRADE  ", "⚪"


def predict_today(model, scaler, df: pd.DataFrame,
                  pred_date_str: str) -> dict | None:
    """Run prediction for the specified date."""
    pred_date = pd.to_datetime(pred_date_str).date()
    trading_days = sorted(set(df.index.date))

    # Find prior trading day (skip holidays / weekends)
    prior_days = [d for d in trading_days if d < pred_date]
    if not prior_days:
        print(f"  ✗ No prior trading day found before {pred_date}")
        return None
    prev_trading_day = prior_days[-1]
    prev_df  = df[df.index.date == prev_trading_day]
    prev_close = prev_df["Close"].iloc[-1] if not prev_df.empty else None

    print(f"\n  Prior trading day : {prev_trading_day}")
    print(f"  Prior close (SPY) : ${prev_close:.4f}")

    row = build_features_for_day(df, pred_date, prev_close)
    if row is None:
        print(f"  ✗ Insufficient data for {pred_date}. "
              "Market may be closed or data unavailable.")
        return None

    X_pred  = np.array([[row["F1"], row["F2"],
                         row["F3"], row["F4"], row["F5"]]])
    X_scaled = scaler.transform(X_pred)
    y_hat    = model.predict_proba(X_scaled)[0, 1]
    action, emoji = generate_signal(y_hat)

    # Stop-loss levels
    c_entry = row["C_1000"]
    sl_long  = c_entry * (1 - STOP_LOSS_PCT)
    sl_short = c_entry * (1 + STOP_LOSS_PCT)

    result = {**row, "Y_hat": y_hat, "Action": action,
              "Emoji": emoji, "SL_Long": sl_long, "SL_Short": sl_short}
    return result


def print_trade_report(r: dict) -> None:
    """Pretty-print the trading decision report."""
    print("\n" + "═" * 60)
    print("   SPY ALGORITHMIC TRADING DECISION — 10:00 AM CST")
    print(f"   Date: {r['date']}     Instrument: {TICKER}")
    print("═" * 60)

    print("\n  ─── Features ───────────────────────────────────────────")
    print(f"   F1  Opening Range Position   : {r['F1']:.4f}  "
          f"  (0=session low, 1=high)")
    print(f"   F2  EMA Ratio (5/20 − 1)     : {r['F2']:+.6f}")
    print(f"   F3  Relative Volume Surge     : {r['F3']:.4f}x")
    print(f"   F4  Price Acceleration        : {r['F4']:+.6f}")
    print(f"   F5  Overnight Gap             : {r['F5']:+.4f}%")

    print("\n  ─── Model Output ───────────────────────────────────────")
    bar_len  = 40
    filled   = int(r["Y_hat"] * bar_len)
    bar      = "█" * filled + "░" * (bar_len - filled)
    print(f"   Ŷ  P(30-min return > 0)  =  {r['Y_hat']:.4f}")
    print(f"      [{bar}]")
    print(f"      Thresholds: SHORT < {SHORT_THRESHOLD} | "
          f"NO TRADE | BUY > {LONG_THRESHOLD}")

    print("\n  ─── Trading Signal ─────────────────────────────────────")
    print(f"   {r['Emoji']}  ACTION    :  {r['Action']}")
    print(f"   📌  Entry     :  ${r['C_1000']:.4f}  (10:00 AM market order)")
    print(f"   🎯  Target    :  10:30 AM close  (30-min hold)")
    if "BUY" in r["Action"]:
        print(f"   🛑  Stop-Loss :  ${r['SL_Long']:.4f}  (−{STOP_LOSS_PCT*100:.2f}%)")
    elif "SHORT" in r["Action"]:
        print(f"   🛑  Stop-Loss :  ${r['SL_Short']:.4f}  (+{STOP_LOSS_PCT*100:.2f}%)")
    else:
        print(f"   🛑  Stop-Loss :  N/A")

    if not np.isnan(r.get("Y", np.nan)):
        actual_dir = "UP ↑" if r["Y"] > 0 else "DOWN ↓"
        outcome    = "✅ CORRECT" if (
            ("BUY" in r["Action"] and r["Y"] > 0) or
            ("SHORT" in r["Action"] and r["Y"] < 0)) else "❌ WRONG"
        if "NO TRADE" in r["Action"]:
            outcome = "—"
        print(f"\n  ─── Actual Outcome ─────────────────────────────────────")
        print(f"   Actual 30-min Return  : {r['Y']:+.4f}%  ({actual_dir})")
        print(f"   10:30 AM Close        : ${r['C_1030']:.4f}")
        print(f"   Model Verdict         : {outcome}")

    print("═" * 60)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — BACKTESTING
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(model, scaler, dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate the trading strategy on the full dataset.
    Each day: compute Ŷ → signal → PnL.
    """
    X = scaler.transform(dataset[FEATURE_COLS].values)
    probs = model.predict_proba(X)[:, 1]

    bt = dataset.copy()
    bt["Y_hat"]  = probs
    bt["Signal"] = bt["Y_hat"].apply(
        lambda p: 1 if p > LONG_THRESHOLD else (-1 if p < SHORT_THRESHOLD else 0)
    )
    bt["Return_pct"]    = bt["Y"]
    bt["Strategy_pct"]  = bt["Signal"] * bt["Return_pct"]

    # Cumulative PnL
    bt["Cum_BH"]       = (1 + bt["Return_pct"] / 100).cumprod() - 1
    bt["Cum_Strategy"] = (1 + bt["Strategy_pct"] / 100).cumprod() - 1

    trade_days = bt[bt["Signal"] != 0]
    print(f"\n  ─── Backtest Summary ────────────────────────────────")
    print(f"   Total days        : {len(bt)}")
    print(f"   Days traded       : {len(trade_days)}")
    print(f"   Win rate (traded) : "
          f"{(trade_days['Strategy_pct'] > 0).mean():.1%}")
    print(f"   Avg return/trade  : {trade_days['Strategy_pct'].mean():+.4f}%")
    print(f"   Total strategy PnL: {bt['Cum_Strategy'].iloc[-1]:+.2%}")
    print(f"   Total B&H PnL     : {bt['Cum_BH'].iloc[-1]:+.2%}")
    return bt


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(bt: pd.DataFrame, coef_df: pd.DataFrame,
                 pred_result: dict | None, cv_scores: list) -> None:
    """Generate a comprehensive 6-panel analytics dashboard."""

    plt.rcParams.update({
        "font.family": "monospace",
        "axes.facecolor": "#0d1117",
        "figure.facecolor": "#0d1117",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "text.color": "#c9d1d9",
        "grid.color": "#21262d",
        "grid.linewidth": 0.5,
    })

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("SPY Algorithmic Trading Model — Analytics Dashboard",
                 fontsize=16, fontweight="bold", color="#f0f6fc", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.35,
                           top=0.93, bottom=0.07,
                           left=0.07, right=0.97)

    ACCENT  = "#58a6ff"
    GREEN   = "#3fb950"
    RED     = "#f85149"
    ORANGE  = "#d29922"

    # ── Panel 1: Cumulative PnL ──────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    idx = range(len(bt))
    ax1.plot(idx, bt["Cum_Strategy"] * 100, color=GREEN,
             lw=2, label="Strategy (Signal-based)", zorder=3)
    ax1.plot(idx, bt["Cum_BH"] * 100, color=ACCENT,
             lw=1.5, linestyle="--", label="Buy & Hold SPY", alpha=0.8)
    ax1.axhline(0, color="#30363d", lw=0.8)
    ax1.fill_between(idx, bt["Cum_Strategy"] * 100, 0,
                     where=(bt["Cum_Strategy"] >= 0),
                     alpha=0.12, color=GREEN)
    ax1.fill_between(idx, bt["Cum_Strategy"] * 100, 0,
                     where=(bt["Cum_Strategy"] < 0),
                     alpha=0.12, color=RED)
    ax1.set_title("Cumulative PnL: Strategy vs Buy & Hold", color="#f0f6fc")
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Return (%)")
    ax1.legend(framealpha=0.1, edgecolor="#30363d")
    ax1.grid(True)

    # ── Panel 2: Win/Loss per trade ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    traded = bt[bt["Signal"] != 0]["Strategy_pct"]
    colors = [GREEN if v > 0 else RED for v in traded]
    ax2.bar(range(len(traded)), traded.values, color=colors, width=1.0, alpha=0.85)
    ax2.axhline(0, color="#8b949e", lw=0.8)
    ax2.set_title("Per-Trade Return (%)", color="#f0f6fc")
    ax2.set_xlabel("Trade #")
    ax2.set_ylabel("Return (%)")
    ax2.grid(True, axis="y")

    # ── Panel 3: Feature Coefficients ───────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    short_names = ["F1 ORP", "F2 EMA", "F3 Vol", "F4 Acc", "F5 Gap"]
    coefs_ordered = coef_df.set_index("Feature")["Coefficient"]
    name_map = dict(zip(FEATURE_NAMES, short_names))
    labels = [name_map.get(n, n) for n in coef_df["Feature"]]
    bar_colors = [GREEN if c > 0 else RED for c in coef_df["Coefficient"]]
    ax3.barh(labels, coef_df["Coefficient"].values,
             color=bar_colors, alpha=0.85)
    ax3.axvline(0, color="#8b949e", lw=0.8)
    ax3.set_title("Logistic Regression Coefficients", color="#f0f6fc")
    ax3.set_xlabel("Coefficient Value")
    ax3.grid(True, axis="x")

    # ── Panel 4: CV Accuracy ─────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    bar_c = [GREEN if s > 0.5 else RED for s in cv_scores]
    ax4.bar(folds, cv_scores, color=bar_c, alpha=0.85)
    ax4.axhline(0.5, color=ORANGE, lw=1.5, linestyle="--",
                label="Random baseline (0.50)")
    ax4.axhline(np.mean(cv_scores), color=ACCENT, lw=1.5, linestyle="-",
                label=f"Mean = {np.mean(cv_scores):.3f}")
    ax4.set_ylim(0, 1)
    ax4.set_title("Time-Series CV Accuracy per Fold", color="#f0f6fc")
    ax4.set_ylabel("Accuracy")
    ax4.legend(framealpha=0.1, edgecolor="#30363d", fontsize=8)
    ax4.grid(True, axis="y")

    # ── Panel 5: Ŷ Distribution by class ────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    up_probs   = bt.loc[bt["Y_binary"] == 1, "Y_hat"]
    down_probs = bt.loc[bt["Y_binary"] == 0, "Y_hat"]
    ax5.hist(down_probs, bins=20, alpha=0.6, color=RED,
             label="Actual DOWN", density=True)
    ax5.hist(up_probs, bins=20, alpha=0.6, color=GREEN,
             label="Actual UP", density=True)
    ax5.axvline(LONG_THRESHOLD, color=GREEN, lw=1.5,
                linestyle="--", label=f"BUY > {LONG_THRESHOLD}")
    ax5.axvline(SHORT_THRESHOLD, color=RED, lw=1.5,
                linestyle="--", label=f"SHORT < {SHORT_THRESHOLD}")
    ax5.set_title("Ŷ Distribution by True Class", color="#f0f6fc")
    ax5.set_xlabel("Predicted Probability P(UP)")
    ax5.set_ylabel("Density")
    ax5.legend(framealpha=0.1, edgecolor="#30363d", fontsize=8)
    ax5.grid(True)

    # ── Panel 6: Signal heatmap across time ─────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :2])
    signal_colors_map = {1: GREEN, -1: RED, 0: "#21262d"}
    sc = [signal_colors_map[s] for s in bt["Signal"]]
    for i, (sig, ret) in enumerate(zip(bt["Signal"], bt["Strategy_pct"])):
        alpha = min(abs(ret) / 0.5 + 0.3, 1.0) if sig != 0 else 0.3
        ax6.bar(i, 1, color=signal_colors_map[sig], alpha=alpha, width=1.0)
    ax6.set_yticks([])
    ax6.set_title("Trading Signals Over Time  (🟢 BUY | 🔴 SHORT | ⬛ NO TRADE)",
                  color="#f0f6fc")
    ax6.set_xlabel("Trading Days")
    ax6.grid(False)
    long_patch  = mpatches.Patch(color=GREEN, label="BUY")
    short_patch = mpatches.Patch(color=RED,   label="SHORT")
    none_patch  = mpatches.Patch(color="#21262d", label="NO TRADE")
    ax6.legend(handles=[long_patch, short_patch, none_patch],
               framealpha=0.1, edgecolor="#30363d", loc="upper right")

    # ── Panel 7: Prediction Box ──────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis("off")
    if pred_result:
        r = pred_result
        emoji   = r["Emoji"]
        action  = r["Action"].strip()
        y_hat   = r["Y_hat"]

        if "BUY" in action:
            box_color = "#1a3a1a"; text_color = GREEN
        elif "SHORT" in action:
            box_color = "#3a1a1a"; text_color = RED
        else:
            box_color = "#1a1a2e"; text_color = "#8b949e"

        box = FancyBboxPatch((0.05, 0.05), 0.90, 0.90,
                             boxstyle="round,pad=0.02",
                             facecolor=box_color,
                             edgecolor=text_color, linewidth=2,
                             transform=ax7.transAxes)
        ax7.add_patch(box)

        ax7.text(0.5, 0.92, f"Feb 17, 2026 Prediction",
                 ha="center", va="top", transform=ax7.transAxes,
                 fontsize=9, color="#8b949e")
        ax7.text(0.5, 0.78, emoji + "  " + action,
                 ha="center", va="center", transform=ax7.transAxes,
                 fontsize=13, fontweight="bold", color=text_color)
        ax7.text(0.5, 0.62, f"Ŷ = {y_hat:.4f}",
                 ha="center", va="center", transform=ax7.transAxes,
                 fontsize=11, color="#f0f6fc")
        ax7.text(0.5, 0.48, f"Entry: ${r['C_1000']:.2f}",
                 ha="center", va="center", transform=ax7.transAxes,
                 fontsize=9, color="#c9d1d9")

        info_lines = [
            f"F1: {r['F1']:.3f}   F2: {r['F2']:+.5f}",
            f"F3: {r['F3']:.3f}x  F4: {r['F4']:+.5f}",
            f"F5: {r['F5']:+.3f}%",
        ]
        for j, line in enumerate(info_lines):
            ax7.text(0.5, 0.32 - j * 0.11, line,
                     ha="center", va="center", transform=ax7.transAxes,
                     fontsize=8, color="#8b949e", family="monospace")

        if not np.isnan(r.get("Y", np.nan)):
            actual_str = f"Actual: {r['Y']:+.3f}%"
            outcome_color = GREEN if (
                ("BUY" in action and r["Y"] > 0) or
                ("SHORT" in action and r["Y"] < 0)) else RED
            ax7.text(0.5, 0.10, actual_str,
                     ha="center", va="center", transform=ax7.transAxes,
                     fontsize=9, color=outcome_color, fontweight="bold")
    else:
        ax7.text(0.5, 0.5, "Prediction data\nnot available",
                 ha="center", va="center", transform=ax7.transAxes,
                 fontsize=11, color="#8b949e")

    # Save in the same folder as this script (works on Windows, Mac, Linux)
    import os
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "spy_trading_dashboard.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"\n  ✓ Dashboard saved → {output_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "█" * 60)
    print("  SPY ALGORITHMIC TRADING MODEL — COURSE ASSIGNMENT")
    print("█" * 60)

    # 1. Download data
    #    Yahoo Finance allows only the last ~60 days of 5-min data.
    #    download_data() auto-clamps the start date and chunks the requests.
    from datetime import timedelta
    end_date = (pd.to_datetime(PREDICTION_DATE) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    df = download_data(TICKER, TRAIN_START, end_date, INTERVAL)

    # 2. Build feature dataset
    dataset = build_dataset(df)

    # 3. Split into train (everything before prediction date) and predict
    pred_date_obj = pd.to_datetime(PREDICTION_DATE).date()
    train_df = dataset[dataset.index < pred_date_obj].copy()
    print(f"\n  Training set: {len(train_df)} days "
          f"({train_df.index[0]} → {train_df.index[-1]})")

    if len(train_df) < 15:
        print("  ⚠️  Very few training samples. Consider expanding TRAIN_START.")

    # 4. Train model
    model, scaler, cv_scores, coef_df = train_model(train_df)

    # 5. Run backtest on training data
    print("\n  Running backtest on training data...")
    bt = run_backtest(model, scaler, train_df)

    # 6. Predict for February 17, 2026
    print(f"\n{'='*60}")
    print(f"  GENERATING PREDICTION FOR {PREDICTION_DATE}")
    print(f"{'='*60}")
    pred_result = predict_today(model, scaler, df, PREDICTION_DATE)
    if pred_result:
        print_trade_report(pred_result)
    else:
        print(f"\n  ⚠️  Could not generate prediction for {PREDICTION_DATE}.")
        print("  Possible reasons:")
        print("    • Market was closed (verify it's a trading day).")
        print("    • yfinance 5-min data is not yet available for this date.")
        print("    • Expand your download window and retry.")

    # 7. Visualize
    print("\n  Generating analytics dashboard...")
    plot_results(bt, coef_df, pred_result, cv_scores)

    print("\n" + "█" * 60)
    print("  DONE")
    print("█" * 60)


if __name__ == "__main__":
    main()
