"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from the stored walk-forward: the report's model's AUC in each
year around the 0.5 line, the two test years in their own colour. The card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

TITLE = "Can Five Features Known at 10:00 AM Tell Whether SPY Rises by 10:30?"
DESC = ("My FinTech trading-model homework rebuilt after submission on {{results.data.table.n_days:,}} days of 5-minute "
        "bars. The submitted script turned out not to match its report, and the report's 'new' feature is Chaikin Money "
        "Flow. On 2025-2026 the logistic model's AUC is {{results.model.report_test.auc:.3f}}, its 0.60 / 0.40 "
        "thresholds traded {{results.strategy.report_thresholds.n_trades}} of {{results.split.test.n}} days, and a "
        "looser rule averaged {{results.strategy.main.mean_bp:+.1f}} bp a trade after costs.")


def thumb(ctx: dict) -> str:
    rows = ctx["results"]["tables"]["walk_forward"]["rows"]
    years = {int(r["Year"]): float(r["AUC"]) - 0.5 for r in rows}
    ys = sorted(years)
    top = max(abs(v) for v in years.values())
    x0, x1, mid, half = 18, 302, 80, 54
    w = (x1 - x0) / len(ys)
    out = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
           '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
           f'text-anchor="middle">AUC MINUS 0.5 BY YEAR, {ys[0]}-{ys[-1]}</text>']
    for i, y in enumerate(ys):
        v = years[y]
        hgt = abs(v) / top * half
        ytop = mid - hgt if v > 0 else mid
        colour = "#f47230" if y >= 2025 else "#257de0"
        out.append(f'<rect x="{x0 + i * w + 3:.1f}" y="{ytop:.1f}" width="{w - 6:.1f}" height="{max(hgt, 0.8):.1f}" rx="2" fill="{colour}"/>')
    out.append(f'<line x1="{x0}" y1="{mid}" x2="{x1}" y2="{mid}" stroke="#9aa5b1" stroke-width="0.8"/>')
    for i, y in enumerate(ys):
        if i in (0, len(ys) - 1):
            out.append(f'<text x="{x0 + i * w + w / 2:.1f}" y="154" font-family="IBM Plex Mono,monospace" font-size="8" '
                       f'fill="rgba(20,30,20,.6)" text-anchor="middle">{y}</text>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project", "title": TITLE, "desc": render_text(DESC, ctx),
            "stack": ["Python", "scikit-learn", "Logistic regression", "Feature engineering", "Intraday data"],
            "page": "projects/spy-10am-intraday-model.html", "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
