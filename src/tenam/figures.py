"""The figures, saved to docs/figures/. Every input comes from run_all; nothing is typed in."""
from __future__ import annotations

from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import path  # noqa: E402
from .features import NAMES  # noqa: E402


def setup() -> None:
    V.apply()
    matplotlib.rcParams["axes.axisbelow"] = True


def _save(fig, name: str) -> str:
    rel = f"docs/figures/{name}.png"
    fig.savefig(path(rel))
    plt.close(fig)
    return rel


def example_day(eb: pd.DataFrame, ex: dict, rep: dict) -> str:
    """17 February 2026: the bars to 10:30, the morning range, the entry, the short's stop and the 10:30 exit."""
    b = eb.loc[[t < datetime.strptime("10:30", "%H:%M").time() for t in eb["time"]]]
    end = [datetime.combine(d, t) + pd.Timedelta(minutes=5) for d, t in zip(b["date"], b["time"])]   # bar close time
    x = np.array([(e.hour - 8) * 60 + e.minute - 30 for e in end])                                     # minutes from 8:30
    fig, ax = plt.subplots(figsize=(9, 3.8))
    morning = x <= 90
    ax.fill_between([0, 90], b["low"][morning].min(), b["high"][morning].max(), color=V.BLUE_RAMP[0], alpha=0.18, lw=0)
    ax.vlines(x, b["low"], b["high"], color=V.NEUTRAL, lw=1.2, zorder=2)
    ax.plot(x, b["close"], color=V.SERIES[0], lw=2, marker="o", ms=3.5, zorder=3, label="5-minute close")
    ax.axvline(90, color=V.INK_2, lw=0.8, ls=":")
    ax.axhline(ex["stop_short"], color=V.CRITICAL, lw=1.2, ls="--", label="short's stop, entry + 0.20%")
    ax.scatter([90], [ex["entry"]], s=70, color=V.SERIES[1], zorder=4, label="entry at 10:00")
    ax.scatter([120], [ex["exit"]], s=70, color=V.INK, marker="s", zorder=4, label="10:30 price")
    ax.set_xticks(range(0, 121, 15))
    ax.set_xticklabels([f"{8 + (30 + m) // 60}:{(30 + m) % 60:02d}" for m in range(0, 121, 15)])
    ax.set_xlabel("Central time (bar close)")
    ax.set_ylabel("SPY price ($)")
    ax.text(3, b["high"][morning].max(), "morning range, 8:30-10:00", va="bottom", fontsize=8.5, color=V.INK_2)
    ax.set_title("17 February 2026: the morning, the 10:00 entry and the 30 minutes after")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    return _save(fig, "fig1_example_day")


def feature_bins(tr: pd.DataFrame, cols: list[str], base: float) -> str:
    """Share of up days by quintile of each feature on the training years."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=True)
    axes = axes.ravel()
    for ax, c in zip(axes, cols):
        q = pd.qcut(tr[c], 5, labels=False, duplicates="drop")
        share = tr.groupby(q)["up"].mean()
        ax.bar(share.index + 1, share.values, color=V.SERIES[0], width=0.7, zorder=2)
        ax.axhline(base, color=V.INK_2, lw=1, ls="--")
        ax.set_title(f"{c}: {NAMES[c]}", fontsize=9)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("quintile, low to high")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(max(0, base - 0.08), base + 0.08)
    for ax in (axes[0], axes[3]):
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("share of days with Y > 0")
    fig.suptitle("Training years 2016-2022: share of up days by feature quintile (dashed: all days)", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig2_feature_bins")


def calibration(y: np.ndarray, p: np.ndarray, base: float, hi: float, lo: float) -> str:
    """Left: where the test-year probabilities fall. Right: predicted against observed, by decile."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.hist(p, bins=40, color=V.SERIES[0], zorder=2)
    for v, lab in ((lo, f"short below {lo:.2f}"), (hi, f"long above {hi:.2f}")):
        ax.axvline(v, color=V.SERIES[1], lw=1.4, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.92, lab, rotation=90, ha="right", va="top", fontsize=8, color=V.INK_2)
    ax.set_xlim(min(lo - 0.03, p.min()), max(hi + 0.03, p.max()))
    ax.set_xlabel("Y-hat on 2025-2026 days")
    ax.set_ylabel("days")
    ax.set_title("Y-hat stays near 0.5")
    ax = axes[1]
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    d = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").mean()
    xl = (d["p"].min() - 0.01, d["p"].max() + 0.01)
    yl = (min(d["y"].min(), xl[0]) - 0.03, max(d["y"].max(), base) + 0.16)
    ax.plot(xl, xl, color=V.NEUTRAL, lw=1.2, ls=":", label="perfect calibration")
    ax.axhline(base, color=V.INK_2, lw=1, ls="--", label="training up share")
    ax.scatter(d["p"], d["y"], color=V.SERIES[0], s=45, zorder=3, label="each tenth of the days, by Y-hat")
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("mean Y-hat in the decile")
    ax.set_ylabel("share of days with Y > 0")
    ax.set_title("Predicted against observed, 2025-2026")
    ax.legend(loc="upper right")
    return _save(fig, "fig3_calibration")


def test_strategy(days, r_main: np.ndarray, r_long: np.ndarray, shuffled: np.ndarray, actual: float, used) -> str:
    """Left: cumulative net return on the test years. Right: the strategy's mean per trade among shuffled days."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    x = pd.to_datetime(pd.Index(days))
    ax.plot(x, np.cumprod(1 + r_long) - 1, color=V.SERIES[1], lw=1.6, label="always long 10:00-10:30")
    ax.plot(x, np.cumprod(1 + r_main) - 1, color=V.SERIES[0], lw=2, label=f"model, {used[0]:.2f} / {used[1]:.2f}, stop")
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("cumulative return, 1 bp a side")
    ax.set_title("Test years 2025-2026")
    ax.legend(loc="lower left")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax = axes[1]
    ax.hist(shuffled * 1e4, bins=60, color=V.NEUTRAL, zorder=2)
    ax.axvline(actual * 1e4, color=V.SERIES[0], lw=2, label="model")
    ax.set_xlabel("mean net return per trade (bp)")
    ax.set_ylabel("shuffles")
    ax.set_title("Same trades on random days")
    ax.legend(loc="upper right")
    return _save(fig, "fig4_test_strategy")


def walk_forward(wf: pd.DataFrame) -> str:
    """AUC of the report's model in each year, refitted every January on all earlier days."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    yrs = wf.index.astype(int)
    colours = [V.SERIES[1] if y >= 2025 else (V.SERIES[2] if y >= 2023 else V.SERIES[0]) for y in yrs]
    ax.axhline(0.5, color=V.INK_2, lw=1, ls="--")
    ax.vlines(yrs, 0.5, wf["auc"], color=colours, lw=2.5, zorder=2)
    ax.scatter(yrs, wf["auc"], color=colours, s=60, zorder=3)
    for y, a in zip(yrs, wf["auc"]):
        ax.text(y, a + (0.004 if a >= 0.5 else -0.004), f"{a:.3f}", ha="center", va="bottom" if a >= 0.5 else "top",
                fontsize=8, color=V.INK_2)
    ax.set_xticks(yrs)
    ax.set_ylabel("AUC (0.5 = no skill)")
    span = max(0.03, float(np.abs(wf["auc"] - 0.5).max()) + 0.012)
    ax.set_ylim(0.5 - span, 0.5 + span)
    ax.grid(axis="x", visible=False)
    ax.set_title("Refitted every January: AUC by year (blue train era, aqua validation, orange test)")
    return _save(fig, "fig5_walk_forward")
