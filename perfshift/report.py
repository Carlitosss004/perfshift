"""Render analysis results as text, JSON or a standalone HTML page."""

from __future__ import annotations

import html
import json
from itertools import groupby

from .analysis import Change
from .data import History, Series

BLOCKS = "▁▂▃▄▅▆▇█"


def sparkline(values: tuple[float, ...], width: int = 60) -> str:
    """Compress a series to ``width`` block characters using bucket medians."""
    n = len(values)
    width = min(width, n)
    buckets = []
    for i in range(width):
        chunk = sorted(values[i * n // width : (i + 1) * n // width])
        buckets.append(chunk[len(chunk) // 2])
    low, high = min(buckets), max(buckets)
    if high == low:
        return BLOCKS[0] * width
    return "".join(BLOCKS[round((v - low) / (high - low) * (len(BLOCKS) - 1))] for v in buckets)


def _describe(change: Change) -> str:
    label = "REGRESSION " if change.is_regression else "improvement"
    text = (
        f"  {label} {change.benchmark}: {change.before:.4g} -> {change.after:.4g} "
        f"({change.relative:+.1%}, p={change.p_value:.3f})"
    )
    if change.skipped:
        text += f" [{change.skipped} unmeasured commit(s) after {change.previous_commit}]"
    return text


def text_report(history: History, changes: list[Change]) -> str:
    lines = [f"{len(history.series)} benchmark(s), {len(history.commits)} commit(s)", ""]
    width = max(len(s.name) for s in history.series)
    for series in history.series:
        lines.append(f"{series.name:<{width}}  {sparkline(series.values)}")
    lines.append("")
    if not changes:
        lines.append("No significant changes.")
    for commit, group in groupby(changes, key=lambda c: c.commit):
        lines.append(f"commit {commit}")
        lines.extend(_describe(c) for c in group)
    return "\n".join(lines) + "\n"


def json_report(changes: list[Change]) -> str:
    payload = [
        {
            "benchmark": c.benchmark,
            "commit": c.commit,
            "previous_commit": c.previous_commit,
            "unmeasured_commits": c.skipped,
            "before": c.before,
            "after": c.after,
            "relative_change": round(c.relative, 6),
            "p_value": c.p_value,
            "regression": c.is_regression,
        }
        for c in changes
    ]
    return json.dumps({"changes": payload}, indent=2) + "\n"


def _chart(series: Series, changes: list[Change], total: int) -> str:
    w, h, pad = 800, 160, 10
    low, high = min(series.values), max(series.values)
    span = (high - low) or 1.0

    def x(position: int) -> float:
        return pad + (w - 2 * pad) * position / max(total - 1, 1)

    def y(value: float) -> float:
        return h - pad - (h - 2 * pad) * (value - low) / span

    dots = "".join(
        f'<circle cx="{x(p):.1f}" cy="{y(v):.1f}" r="2.5">'
        f"<title>{html.escape(c)}: {v:.4g}</title></circle>"
        for c, v, p in zip(series.commits, series.values, series.positions)
    )
    marks = "".join(
        f'<line class="{"bad" if c.is_regression else "good"}" x1="{x(c.position):.1f}" '
        f'x2="{x(c.position):.1f}" y1="0" y2="{h}"><title>{html.escape(c.commit)} '
        f"{c.relative:+.1%}</title></line>"
        for c in changes
    )
    bounds = [0, *(c.index for c in changes), len(series.values)]
    levels = [changes[0].before, *(c.after for c in changes)] if changes else []
    steps = "".join(
        f'<line class="level" x1="{x(series.positions[a]):.1f}" '
        f'x2="{x(series.positions[b - 1]):.1f}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        for a, b, v in zip(bounds, bounds[1:], levels)
    )
    notes = "".join(
        f'<li class="{"bad" if c.is_regression else "good"}">'
        f"{'Regression' if c.is_regression else 'Improvement'} at "
        f"<code>{html.escape(c.commit)}</code>: {c.relative:+.1%}</li>"
        for c in changes
    )
    return (
        f"<section><h2>{html.escape(series.name)}</h2>"
        f'<svg viewBox="0 0 {w} {h}" role="img">{marks}{dots}{steps}</svg>'
        f"<ul>{notes or '<li>No significant changes</li>'}</ul></section>"
    )


def html_report(history: History, changes: list[Change]) -> str:
    charts = "".join(
        _chart(s, [c for c in changes if c.benchmark == s.name], len(history.commits))
        for s in history.series
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>perfshift report</title>
<style>
body{{font:14px system-ui,sans-serif;max-width:840px;margin:2em auto;padding:0 1em}}
svg{{width:100%;border:1px solid #ccc}}
circle{{fill:#667}}
line{{stroke-width:2}}
line.level{{stroke:#1f6feb}}
line.bad{{stroke:#c62828;stroke-dasharray:5 3}}
line.good{{stroke:#2e7d32;stroke-dasharray:2 3}}
li.bad{{color:#c62828}}
li.good{{color:#2e7d32}}
</style></head><body><h1>perfshift report</h1>
<p>Dashed red lines are regressions, dotted green lines improvements.</p>
{charts}</body></html>
"""
