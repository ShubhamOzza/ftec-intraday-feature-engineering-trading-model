"""The figures, saved to docs/figures/. Every input comes from run_all; nothing is typed in."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import path  # noqa: E402
from .features import FEATURES, NAMES  # noqa: E402


def setup() -> None:
    V.apply()
    matplotlib.rcParams["axes.axisbelow"] = True


def _save(fig, name: str) -> str:
    rel = f"docs/figures/{name}.png"
    fig.savefig(path(rel))
    plt.close(fig)
    return rel


def _pct(ax, axis="y", decimals=1):
    fmt = PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def first_window(test: pd.DataFrame, strat: np.ndarray, random_totals: np.ndarray, actual: float) -> str:
    """Left: the first version's 14 test days. Right: where its total sits among random positions."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    x = np.arange(len(test))
    ax.plot(x, np.cumprod(1 + strat) - 1, color=V.SERIES[0], marker="o", ms=4, label="model, +-0.15% threshold")
    ax.plot(x, np.cumprod(1 + test["Y"].to_numpy()) - 1, color=V.SERIES[1], marker="o", ms=4, label="always long")
    ax.axhline(0, color=V.NEUTRAL, lw=0.8)
    ax.set_xticks(x[::2], [d.strftime("%b %d") for d in pd.to_datetime(test["date"])][::2], rotation=0)
    _pct(ax)
    ax.set_ylabel("cumulative return, 10:00 to close")
    ax.set_title("The first version's test window, 14 days in 2026")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.hist(random_totals, bins=40, color=V.BLUE_RAMP[2], edgecolor="white", linewidth=0.4)
    ax.axvline(actual, color=V.SERIES[1], lw=2)
    ax.text(actual, ax.get_ylim()[1] * 0.92, "  first version", color=V.INK, fontsize=8.5, va="top")
    _pct(ax, "x")
    ax.set_xlabel("total return of random positions, same number of trades")
    ax.set_ylabel("draws")
    ax.set_title("Random positions on the same 14 days")
    fig.tight_layout()
    return _save(fig, "fig1_first_window")


def example_day(day: pd.DataFrame, hw: dict, label: str) -> str:
    """The example day's 5-minute path, the 8:30-10:00 window shaded, entry and exit marked."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    t = pd.to_datetime([f"2000-01-01 {x}" for x in day["time"].astype(str)])
    ax.plot(t, day["close"].to_numpy(), color=V.SERIES[0], lw=1.6)
    t0, t1 = pd.Timestamp(f"2000-01-01 {hw['session_open']}"), pd.Timestamp(f"2000-01-01 {hw['decision_time']}")
    ax.axvspan(t0, t1, color=V.BLUE_RAMP[0], alpha=0.25, lw=0)
    entry = day.loc[day["time"].astype(str).str.startswith(hw["decision_time"]), "open"].iloc[0]
    ax.scatter([t1], [entry], color=V.SERIES[1], s=40, zorder=3)
    ax.scatter([t[-1] + pd.Timedelta(minutes=5)], [day["close"].iloc[-1]], color=V.SERIES[1], s=40, zorder=3)
    ax.annotate(f"entry {entry:.2f}", (t1, entry), xytext=(6, 8), textcoords="offset points", fontsize=8.5, color=V.INK)
    ax.annotate(f"close {day['close'].iloc[-1]:.2f}", (t[-1], day["close"].iloc[-1]), xytext=(-60, 10),
                textcoords="offset points", fontsize=8.5, color=V.INK)
    ax.text(t0 + (t1 - t0) / 2, ax.get_ylim()[0], "features\nfrom here", ha="center", va="bottom", fontsize=8,
            color=V.INK_2)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylabel("QQQ price, $")
    ax.set_title(f"QQQ on {label}, 5-minute bars (Central time)")
    fig.tight_layout()
    return _save(fig, "fig2_example_day")


def feature_bins(train: pd.DataFrame) -> str:
    """Mean Y by quintile of each feature on the training years."""
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.9), sharey=True)
    for ax, f in zip(axes, FEATURES):
        q = pd.qcut(train[f].rank(method="first"), 5, labels=False)
        m = train.groupby(q)["Y"].mean()
        ax.bar(m.index + 1, m.values, color=V.SERIES[0], width=0.7)
        ax.axhline(0, color=V.NEUTRAL, lw=0.8)
        ax.set_title(f"{f} {NAMES[f]}", fontsize=8.5)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("quintile (1 = lowest)", fontsize=8)
    _pct(axes[0], decimals=2)
    axes[0].set_ylabel("mean Y, 10:00 to close")
    fig.tight_layout()
    return _save(fig, "fig3_feature_bins")


def validation_scores(val: pd.DataFrame, chosen: str) -> str:
    """Out-of-sample R-squared against a zero forecast for every candidate on the validation years."""
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    v = val.sort_values("r2_zero")
    colors = [V.SERIES[1] if n == chosen else V.NEUTRAL if n == "mean" else V.SERIES[0] for n in v.index]
    ax.barh(v.index, v["r2_zero"], color=colors, height=0.6)
    ax.axvline(0, color=V.NEUTRAL, lw=0.8)
    _pct(ax, "x", decimals=1)
    ax.set_xlabel("out-of-sample R-squared against a zero forecast, 2023-2024")
    ax.set_title("Validation years: every model against forecasting zero")
    ax.legend(handles=[Patch(color=V.SERIES[1], label="chosen"), Patch(color=V.SERIES[0], label="other models"),
                       Patch(color=V.NEUTRAL, label="training mean")],
              loc="lower right")
    fig.tight_layout()
    return _save(fig, "fig4_validation")


def test_equity(dates, curves: dict[str, np.ndarray]) -> str:
    """Cumulative return on the test years for the strategy and its baselines."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for (name, r), c in zip(curves.items(), V.SERIES):
        ax.plot(pd.to_datetime(dates), np.cumprod(1 + r) - 1, color=c, lw=1.6, label=name)
    ax.axhline(0, color=V.NEUTRAL, lw=0.8)
    _pct(ax, decimals=0)
    ax.set_ylabel("cumulative return")
    ax.set_title("Test years 2025-2026, 10:00 to close, after costs")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig5_test_equity")


def walk_forward(wf: pd.DataFrame, wff: pd.DataFrame, chosen: str) -> str:
    """R-squared against zero for each year of the yearly refit, linear model and the chosen forest."""
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    x = np.arange(len(wf))
    ax.bar(x - 0.19, wf["r2_zero"], width=0.36, color=V.SERIES[0])
    ax.bar(x + 0.19, wff["r2_zero"], width=0.36, color=V.SERIES[1])
    ax.axhline(0, color=V.NEUTRAL, lw=0.8)
    ax.set_xticks(x, wf.index.astype(str))
    _pct(ax, decimals=1)
    ax.set_ylabel("R-squared against zero")
    ax.set_title("Walk-forward: each model refitted every January on all earlier years")
    ax.legend(handles=[Patch(color=V.SERIES[0], label="linear (first version)"),
                       Patch(color=V.SERIES[1], label=chosen)], loc="lower right")
    fig.tight_layout()
    return _save(fig, "fig6_walk_forward")


def gao(g: pd.DataFrame) -> str:
    """Mean last half-hour return by quintile of the first half-hour return."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    q = pd.qcut(g["r_first"].rank(method="first"), 5, labels=False)
    m = g.groupby(q)["r_last"].mean()
    ax.bar(m.index + 1, m.values, color=V.SERIES[0], width=0.65)
    ax.axhline(0, color=V.NEUTRAL, lw=0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1e4:.1f}"))
    ax.set_ylabel("mean last half-hour return, bp")
    ax.set_xlabel("quintile of the first half-hour return (1 = most negative)")
    ax.set_title("Intraday momentum on QQQ, 2016-2026")
    fig.tight_layout()
    return _save(fig, "fig7_gao")
