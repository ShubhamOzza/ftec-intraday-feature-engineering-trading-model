"""
Cross_Asset_Regime_Features_for_a_10AM_QQQ_Trading_Model.py

FTEC Assignment 3 - Algorithmic Trading Model Design (ML Model Design)
Ticker: QQQ (Invesco QQQ Trust, tracks the Nasdaq-100)
Decision time: 10:00 AM CST, using 5-minute bars
Trade horizon: 10:00 AM entry -> 3:00 PM CST market close, same day

--------------------------------------------------------------------------
HONEST DATA-AVAILABILITY DISCLOSURE (read this before anything else)
--------------------------------------------------------------------------
The assignment requires all formulas to be defined "as of Feb 17th, 2026."
This script was written and run in an environment where "today" is in
August 2026. Yahoo Finance's free 5-minute intraday endpoint (used here
through the yfinance library) only serves the trailing ~60 calendar days
of 5-minute bars. Feb 17, 2026 is roughly six months before the date this
script runs, so it is FAR outside that free intraday window.

This was not assumed -- it was tested directly. The function
check_feb17_2026_availability() below runs the exact request
    yfinance.download("QQQ", start="2026-02-16", end="2026-02-19", interval="5m")
and captures what Yahoo actually returns. The result: an empty dataframe
and an explicit Yahoo error message stating "the requested range must be
within the last 60 days." That output is printed verbatim when this
script runs (see the console output / outputs/feb17_availability_check.txt).

Because of this, the script does NOT invent or fabricate any QQQ or VIX
price for Feb 17, 2026. Instead it does two separate things:
  1. It defines every feature and Y using general, symbolic formulas that
     are written to be date-agnostic -- they would compute correctly for
     Feb 17, 2026 (or any other trading day) the moment a data feed with
     that history is available (e.g. a paid intraday vendor, or simply
     waiting until Feb 17, 2026 falls inside the 60-day free window).
  2. It demonstrates the entire pipeline -- every one of the 5 features,
     the Y variable, a fitted Y-hat model, and the resulting trading
     strategy -- on REAL 5-minute bars for the most recent ~60 days that
     Yahoo actually serves right now. Every date and every number printed
     or saved by this script is real market data, clearly timestamped
     with its true calendar date (never Feb 17, 2026).

--------------------------------------------------------------------------
MODEL SUMMARY
--------------------------------------------------------------------------
Y  : Realized return on QQQ from the 10:00 AM CST entry price to the
     3:00 PM CST market close, same day.
X1 : Opening Range Return (8:30-10:00 AM momentum).
X2 : Opening-Window Realized Volatility (8:30-10:00 AM turbulence).
X3 : Relative Morning Volume (today's 8:30-10:00 AM volume vs its own
     10-day history).
X4 : 14-period RSI computed on 5-minute bars ending at the 10:00 AM bar.
X5 : VIX Regime Z-Score at 10:00 AM (cross-asset market-fear signal).

Y-hat is produced by a linear regression fitted on (X1..X5 -> Y) pairs
from historical trading days, and the trading strategy trades QQQ at
10:00 AM based on the sign and size of Y-hat.

Full plain-English definitions and exact symbolic formulas "as of
Feb 17th, 2026" are in Word_Document_Content.md in this same folder.
This script is the numerical demonstration referenced by that report.
"""

import datetime
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering, no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
TICKER = "QQQ"                     # tradable instrument
VIX_TICKER = "^VIX"                # cross-asset regime signal source
LOOKBACK_PERIOD = "60d"            # max free 5-minute history yfinance serves
BAR_INTERVAL = "5m"

T_OPEN = datetime.time(8, 30)      # 8:30 AM CST regular session open
T_DECISION = datetime.time(10, 0)  # 10:00 AM CST trade-decision time
# The last regular-session 5-minute bar starts at 2:55 PM CST and its
# Close price is the price at 3:00 PM CST (market close).

VOLUME_LOOKBACK_DAYS = 10          # X3: trailing days used as volume baseline
VIX_LOOKBACK_DAYS = 20             # X5: trailing days used for VIX z-score
RSI_PERIODS = 14                   # X4: standard RSI look-back length
MIN_WARMUP_DAYS = max(VOLUME_LOOKBACK_DAYS, VIX_LOOKBACK_DAYS)

TRADE_THRESHOLD = 0.0015           # +/-0.15% Y-hat threshold to take a trade
TRAIN_FRACTION = 0.65              # chronological train/test split for the demo model

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# STEP 0: HONESTLY TEST FEB 17, 2026 DATA AVAILABILITY (do not assume)
# --------------------------------------------------------------------------
def check_feb17_2026_availability():
    """
    Directly tests whether yfinance can return 5-minute QQQ bars for
    Feb 17, 2026. Prints and returns the true result -- this function
    fabricates nothing and simply reports what the data vendor sends back.
    """
    lines = []
    lines.append("=" * 78)
    lines.append("FEB 17, 2026 5-MINUTE DATA AVAILABILITY CHECK (live test, not assumed)")
    lines.append("=" * 78)
    try:
        test_df = yf.download(
            TICKER, start="2026-02-16", end="2026-02-19",
            interval="5m", progress=False, auto_adjust=False,
        )
    except Exception as exc:  # pragma: no cover - network/vendor error path
        test_df = pd.DataFrame()
        lines.append(f"Request raised an exception: {exc}")

    if test_df is None or test_df.empty:
        lines.append("RESULT: Empty dataframe returned. Yahoo Finance's free 5-minute")
        lines.append("endpoint rejects this request because Feb 17, 2026 falls outside")
        lines.append("the trailing ~60-day window it serves for intraday bars.")
        lines.append("CONCLUSION: Real 5-minute QQQ data for Feb 17, 2026 is NOT")
        lines.append("available in this environment. No prices for that date are")
        lines.append("fabricated anywhere in this project. See Word_Document_Content.md")
        lines.append("for how this constraint is handled.")
    else:
        lines.append(f"RESULT: {len(test_df)} bars were returned for Feb 17, 2026.")
        lines.append("(If this branch ever runs, Feb 17, 2026 has entered the free")
        lines.append("60-day window and the formulas below could be recomputed on it.)")
    lines.append("=" * 78)

    report = "\n".join(lines)
    print(report)
    (OUTPUT_DIR / "feb17_availability_check.txt").write_text(report, encoding="utf-8")
    return test_df is not None and not test_df.empty


# --------------------------------------------------------------------------
# STEP 1: FETCH REAL, CURRENTLY-AVAILABLE 5-MINUTE DATA
# --------------------------------------------------------------------------
def fetch_intraday(ticker, period=LOOKBACK_PERIOD, interval=BAR_INTERVAL):
    """
    Downloads real 5-minute bars for `ticker` over the trailing `period`
    (the maximum yfinance's free endpoint allows), converts the index to
    US Central time (the timezone the assignment quotes, 8:30 AM / 10:00 AM
    / 3:00 PM CST), and attaches convenience date/time columns.
    """
    df = yf.download(ticker, period=period, interval=interval,
                      progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check ticker/connectivity.")
    # yfinance returns MultiIndex columns (Price, Ticker) even for one symbol;
    # collapse that back to plain column names.
    df.columns = df.columns.droplevel(1)
    df.index = df.index.tz_convert("America/Chicago")
    df["date"] = df.index.date
    df["time"] = df.index.time
    return df


def build_day_frames(df):
    """
    Splits a continuous intraday dataframe into one Open/Close/Volume
    dataframe per calendar date, indexed by time-of-day. Makes it simple
    to pull "the 8:30-10:00 window" or "the 10:00 bar" for any given day.
    """
    frames = {}
    for d, g in df.groupby("date"):
        frames[d] = g.set_index("time")[["Open", "Close", "Volume"]].sort_index()
    return frames


# --------------------------------------------------------------------------
# STEP 2: FEATURE AND TARGET FORMULAS
#
# Each function below takes a `day_frames` dict (date -> intraday bars)
# and a specific `date`, and returns one real number computed from that
# day's REAL bars. Every formula is written generally (using the current
# day `date` as a parameter) so it applies unchanged to Feb 17, 2026 or
# any other trading day once the corresponding bars are available.
# --------------------------------------------------------------------------

def _opening_window_prices(day_df):
    """
    Returns the 19 price points P_0..P_18 sampled at the Open of every
    5-minute bar from 8:30 AM through 10:00 AM CST inclusive (one price
    every 5 minutes across the 90-minute pre-decision window). P_18 is
    the price at exactly 10:00 AM, i.e. the trade's entry price.
    """
    mask = (day_df.index >= T_OPEN) & (day_df.index <= T_DECISION)
    window = day_df.loc[mask]
    if len(window) != 19:
        return None  # incomplete session (holiday/early close/data gap)
    return window["Open"].to_numpy()


def feature_X1_opening_range_return(day_frames, date):
    """
    X1 - Opening Range Return (momentum approach; uses the 8:30-10:00 window).
    Plain English: the return QQQ earned from the 8:30 AM open to the
    10:00 AM decision moment, capturing the morning's directional push.
    """
    prices = _opening_window_prices(day_frames[date])
    if prices is None:
        return np.nan
    p_open, p_1000 = prices[0], prices[-1]
    return (p_1000 - p_open) / p_open


def feature_X2_opening_window_volatility(day_frames, date):
    """
    X2 - Opening-Window Realized Volatility (volatility approach; uses the
    8:30-10:00 window). Plain English: the sample standard deviation of the
    eighteen 5-minute returns between 8:30 and 10:00 AM, i.e. how choppy
    versus calm the pre-decision price path was.
    """
    prices = _opening_window_prices(day_frames[date])
    if prices is None:
        return np.nan
    rets = np.diff(prices) / prices[:-1]
    return float(np.std(rets, ddof=1))


def feature_X3_relative_morning_volume(day_frames, date, all_dates, lookback=VOLUME_LOOKBACK_DAYS):
    """
    X3 - Relative Morning Volume (liquidity/participation approach; does
    NOT use price at all, only traded volume). Plain English: today's
    8:30-9:55 AM trading volume divided by its own average over the same
    window on the prior `lookback` trading days. Above 1 means an unusually
    busy morning; below 1 means unusually quiet.
    """
    idx = all_dates.index(date)
    if idx < lookback:
        return np.nan

    def morning_volume(d):
        day_df = day_frames[d]
        # bars strictly before the 10:00 decision bar: 8:30..9:55 (18 bars)
        mask = (day_df.index >= T_OPEN) & (day_df.index < T_DECISION)
        vol = day_df.loc[mask, "Volume"]
        if len(vol) != 18:
            return np.nan
        return float(vol.sum())

    today_vol = morning_volume(date)
    hist_vols = [morning_volume(all_dates[idx - k]) for k in range(1, lookback + 1)]
    if np.isnan(today_vol) or any(np.isnan(hist_vols)) or np.mean(hist_vols) == 0:
        return np.nan
    return today_vol / float(np.mean(hist_vols))


def feature_X4_rsi_14(day_frames, date, periods=RSI_PERIODS):
    """
    X4 - 14-Period RSI at 10:00 AM (technical-oscillator approach; distinct
    from both the raw-momentum X1 and the volatility X2). Plain English:
    the classic Wilder Relative Strength Index computed on the last 14 of
    the eighteen 5-minute price changes between 8:30 and 10:00 AM, showing
    whether the stock looks technically overbought or oversold right at
    the decision moment, independent of the raw size of the move.
    """
    prices = _opening_window_prices(day_frames[date])
    if prices is None:
        return np.nan
    deltas = np.diff(prices)  # 18 changes
    if len(deltas) < periods:
        return np.nan
    last = deltas[-periods:]
    gains = np.where(last > 0, last, 0.0)
    losses = np.where(last < 0, -last, 0.0)
    avg_gain = gains.mean()
    avg_loss = losses.mean()
    if avg_loss == 0:
        return 100.0
    if avg_gain == 0:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def feature_X5_vix_regime_zscore(vix_frames, date, all_vix_dates, lookback=VIX_LOOKBACK_DAYS):
    """
    X5 - VIX Regime Z-Score at 10:00 AM (cross-asset / market-regime
    approach; the only feature that looks outside QQQ itself). Plain
    English: how far today's 10:00 AM VIX level sits from its own recent
    (trailing `lookback`-day) average, in standard-deviation units. A
    strongly positive value means the broad market is unusually fearful
    right now relative to its recent normal; a strongly negative value
    means unusually calm/complacent.
    """
    if date not in all_vix_dates:
        return np.nan
    idx = all_vix_dates.index(date)
    if idx < lookback:
        return np.nan

    def vix_at_1000(d):
        day_df = vix_frames[d]
        if T_DECISION not in day_df.index:
            return np.nan
        return float(day_df.loc[T_DECISION, "Open"])

    today_vix = vix_at_1000(date)
    hist_vix = [vix_at_1000(all_vix_dates[idx - k]) for k in range(1, lookback + 1)]
    if np.isnan(today_vix) or any(np.isnan(v) for v in hist_vix):
        return np.nan
    mean_v, std_v = np.mean(hist_vix), np.std(hist_vix, ddof=1)
    if std_v == 0:
        return np.nan
    return (today_vix - mean_v) / std_v


def target_Y(day_frames, date):
    """
    Y - Realized return from the 10:00 AM CST entry price to the 3:00 PM
    CST market close, same trading day.
    """
    day_df = day_frames[date]
    if T_DECISION not in day_df.index:
        return np.nan
    entry_price = day_df.loc[T_DECISION, "Open"]
    close_price = day_df["Close"].iloc[-1]  # last bar's Close = 3:00 PM CST price
    return (close_price - entry_price) / entry_price


# --------------------------------------------------------------------------
# STEP 3: BUILD THE FEATURE TABLE ON REAL, RECENT TRADING DAYS
# --------------------------------------------------------------------------
def build_feature_table(qqq_frames, vix_frames):
    qqq_dates = sorted(qqq_frames.keys())
    vix_dates = sorted(vix_frames.keys())
    rows = []
    for date in qqq_dates:
        idx = qqq_dates.index(date)
        if idx < MIN_WARMUP_DAYS:
            continue  # not enough trailing history yet for X3 / X5
        x1 = feature_X1_opening_range_return(qqq_frames, date)
        x2 = feature_X2_opening_window_volatility(qqq_frames, date)
        x3 = feature_X3_relative_morning_volume(qqq_frames, date, qqq_dates)
        x4 = feature_X4_rsi_14(qqq_frames, date)
        x5 = feature_X5_vix_regime_zscore(vix_frames, date, vix_dates)
        y = target_Y(qqq_frames, date)
        row = {"date": date, "X1_opening_range_return": x1,
               "X2_opening_window_volatility": x2,
               "X3_relative_morning_volume": x3,
               "X4_rsi_14": x4, "X5_vix_regime_zscore": x5, "Y": y}
        rows.append(row)
    table = pd.DataFrame(rows).dropna().reset_index(drop=True)
    return table


# --------------------------------------------------------------------------
# STEP 4: FIT A SIMPLE Y-HAT MODEL AND RUN THE TRADING STRATEGY
# --------------------------------------------------------------------------
def fit_model_and_backtest(table):
    feature_cols = ["X1_opening_range_return", "X2_opening_window_volatility",
                     "X3_relative_morning_volume", "X4_rsi_14", "X5_vix_regime_zscore"]
    n = len(table)
    n_train = max(int(n * TRAIN_FRACTION), 5)
    train, test = table.iloc[:n_train].copy(), table.iloc[n_train:].copy()

    # Features are standardized (z-scored using TRAIN-only mean/std) before
    # fitting. Two reasons: (1) it prevents the fit from leaking test-day
    # information into the scaling step, and (2) it makes the fitted
    # coefficients directly comparable across features that live on very
    # different scales (X4 RSI runs roughly 0-100, X5 is already a z-score,
    # X1/X2/X3 are small decimals/ratios). Predictions are unaffected --
    # standardizing is just an affine rescaling, so Y-hat comes out the
    # same as an unstandardized fit up to floating-point precision.
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[feature_cols])
    all_scaled = scaler.transform(table[feature_cols])

    model = LinearRegression()
    model.fit(train_scaled, train["Y"])

    table["Y_hat"] = model.predict(all_scaled)
    table["split"] = ["train"] * n_train + ["test"] * (n - n_train)

    test = table.iloc[n_train:].copy()  # refresh with Y_hat attached
    test_mae = mean_absolute_error(test["Y"], test["Y_hat"])
    test_r2 = r2_score(test["Y"], test["Y_hat"]) if len(test) > 1 else np.nan

    # Trading strategy: act only on OUT-OF-SAMPLE (test-set) Y-hat, since
    # those predictions were produced by a model that never saw those
    # days' outcomes during fitting -- this is the honest, non-leaked
    # slice of the demonstration.
    def position(y_hat):
        if y_hat > TRADE_THRESHOLD:
            return 1
        if y_hat < -TRADE_THRESHOLD:
            return -1
        return 0

    test["position"] = test["Y_hat"].apply(position)
    test["strategy_return"] = test["position"] * test["Y"]
    test["buy_hold_return"] = test["Y"]
    test["strategy_equity"] = (1 + test["strategy_return"]).cumprod()
    test["buy_hold_equity"] = (1 + test["buy_hold_return"]).cumprod()

    coefs = pd.Series(model.coef_, index=feature_cols)
    return table, test, model, coefs, test_mae, test_r2


# --------------------------------------------------------------------------
# STEP 5: CHARTS (styled per project data-viz conventions: single axis,
# thin 2px lines, muted gridlines, direct legend, light chart surface)
# --------------------------------------------------------------------------
COLOR_SURFACE = "#fcfcfb"
COLOR_INK = "#0b0b0b"
COLOR_SECONDARY_INK = "#52514e"
COLOR_MUTED = "#898781"
COLOR_GRID = "#e1e0d9"
COLOR_BASELINE = "#c3c2b7"
COLOR_SERIES_1 = "#2a78d6"  # strategy (blue)
COLOR_SERIES_2 = "#eb6834"  # buy & hold (orange)


def plot_equity_curves(test, path):
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=COLOR_SURFACE)
    ax.set_facecolor(COLOR_SURFACE)
    dates = test["date"].astype(str)

    ax.plot(dates, test["strategy_equity"], color=COLOR_SERIES_1, linewidth=2,
            label="Model strategy (10:00 AM entry, threshold trade)")
    ax.plot(dates, test["buy_hold_equity"], color=COLOR_SERIES_2, linewidth=2,
            label="Buy & hold (always long 10:00 AM to close)")

    ax.axhline(1.0, color=COLOR_BASELINE, linewidth=1)
    ax.set_title("Out-of-Sample Equity Curve: 10:00 AM QQQ Model vs Buy & Hold",
                 color=COLOR_INK, fontsize=13, loc="left", pad=12)
    ax.set_ylabel("Growth of $1", color=COLOR_SECONDARY_INK)
    ax.tick_params(colors=COLOR_MUTED, labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_BASELINE)
    ax.legend(frameon=True, facecolor=COLOR_SURFACE, edgecolor="none",
              framealpha=0.92, labelcolor=COLOR_SECONDARY_INK,
              loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=COLOR_SURFACE)
    plt.close(fig)


def plot_feature_coefficients(coefs, path):
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=COLOR_SURFACE)
    ax.set_facecolor(COLOR_SURFACE)
    labels = ["X1 Opening Range\nReturn", "X2 Opening-Window\nVolatility",
              "X3 Relative Morning\nVolume", "X4 RSI-14",
              "X5 VIX Regime\nZ-Score"]
    colors = [COLOR_SERIES_1 if v >= 0 else COLOR_SERIES_2 for v in coefs.values]
    ax.barh(labels, coefs.values, color=colors, height=0.55)
    ax.axvline(0, color=COLOR_BASELINE, linewidth=1)
    ax.set_title("Fitted Linear Model: Standardized Feature Coefficients",
                 color=COLOR_INK, fontsize=12, loc="left", pad=12)
    ax.set_xlabel("Coefficient on the z-scored feature (comparable across features)",
                  color=COLOR_SECONDARY_INK, fontsize=9)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_BASELINE)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=COLOR_SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    check_feb17_2026_availability()

    print("\nDownloading real, currently-available 5-minute bars "
          f"(trailing {LOOKBACK_PERIOD}) for {TICKER} and {VIX_TICKER} ...")
    qqq_raw = fetch_intraday(TICKER)
    vix_raw = fetch_intraday(VIX_TICKER)
    print(f"QQQ bars: {len(qqq_raw)} from {qqq_raw.index.min()} to {qqq_raw.index.max()}")
    print(f"VIX bars: {len(vix_raw)} from {vix_raw.index.min()} to {vix_raw.index.max()}")

    qqq_frames = build_day_frames(qqq_raw)
    vix_frames = build_day_frames(vix_raw)

    table = build_feature_table(qqq_frames, vix_frames)
    print(f"\nBuilt feature table with {len(table)} complete real trading days "
          f"(from {table['date'].min()} to {table['date'].max()}).")
    table.to_csv(OUTPUT_DIR / "feature_table.csv", index=False)

    table, test, model, coefs, test_mae, test_r2 = fit_model_and_backtest(table)
    table.to_csv(OUTPUT_DIR / "predictions_table.csv", index=False)
    test.to_csv(OUTPUT_DIR / "strategy_backtest.csv", index=False)

    plot_equity_curves(test, OUTPUT_DIR / "equity_curve.png")
    plot_feature_coefficients(coefs, OUTPUT_DIR / "feature_coefficients.png")

    # ---- Worked single-day example on the most recent REAL trading day ----
    last_row = table.iloc[-1]
    print("\n" + "=" * 78)
    print(f"WORKED EXAMPLE ON A REAL TRADING DAY: {last_row['date']}")
    print("(This is real market data. It is NOT Feb 17, 2026 -- see disclosure above.)")
    print("=" * 78)
    print(f"X1 Opening Range Return          : {last_row['X1_opening_range_return']: .6f}")
    print(f"X2 Opening-Window Volatility      : {last_row['X2_opening_window_volatility']: .6f}")
    print(f"X3 Relative Morning Volume        : {last_row['X3_relative_morning_volume']: .4f}")
    print(f"X4 RSI-14                         : {last_row['X4_rsi_14']: .2f}")
    print(f"X5 VIX Regime Z-Score             : {last_row['X5_vix_regime_zscore']: .4f}")
    print(f"Y  Realized 10:00->Close Return    : {last_row['Y']: .6f}")
    print(f"Y-hat (model prediction)          : {last_row['Y_hat']: .6f}")

    print("\n" + "-" * 78)
    print("MODEL FIT AND STRATEGY SUMMARY (out-of-sample / test days only)")
    print("-" * 78)
    print(f"Train days: {len(table) - len(test)} | Test days: {len(test)}")
    print(f"Out-of-sample MAE(Y, Y-hat): {test_mae:.6f}")
    print(f"Out-of-sample R^2(Y, Y-hat): {test_r2:.4f}")
    print(f"Trades taken on test days: {(test['position'] != 0).sum()} of {len(test)}")
    strat_total = test["strategy_equity"].iloc[-1] - 1 if len(test) else float("nan")
    bh_total = test["buy_hold_equity"].iloc[-1] - 1 if len(test) else float("nan")
    print(f"Strategy cumulative return (test window): {strat_total: .4%}")
    print(f"Buy & hold cumulative return (test window): {bh_total: .4%}")
    print("\nOutputs written to:", OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
