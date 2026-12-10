"""Render a Pareto table as a standalone SVG chart and as a markdown table.

The SVG needs no plotting library and carries its own light and dark colours, so it can be
embedded in a README. Systems outside the configured region are named in the caption with
their numbers, never dropped silently. The markdown table holds every value of the chart.
"""

import math
from html import escape
from typing import Any

from app.eval.pareto import ParetoConfig

WIDTH, HEIGHT = 880, 620
_LEFT, _RIGHT, _TOP, _BOTTOM = 64, 24, 100, 122
_RADIUS = 5
_LEADER_FROM = 24  # a label further above or below its point than this gets a leader line
_STYLE = """
  svg { color-scheme: light dark; }
  text { font: 13px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #191919; }
  .title { font-size: 17px; font-weight: 600; }
  .quiet { fill: #666666; }
  .label { paint-order: stroke; stroke: #ffffff; stroke-width: 3; }
  .leader { stroke: #8a8a8a; }
  .surface { fill: #ffffff; }
  .grid { stroke: #e7e7e7; }
  .axis { stroke: #c2c2c2; }
  .frontier { fill: #257de0; }
  .other { fill: #8a8a8a; }
  .ring { stroke: #ffffff; stroke-width: 2; }
  .step, .whisker { stroke: #257de0; fill: none; stroke-width: 2; stroke-linejoin: round; }
  .whisker { stroke-width: 1.5; opacity: 0.55; }
  @media (prefers-color-scheme: dark) {
    text { fill: #efefef; }
    .quiet { fill: #9c9c9c; }
    .label { stroke: #191919; }
    .surface { fill: #191919; }
    .grid { stroke: #303030; }
    .axis { stroke: #474747; }
    .frontier { fill: #338ced; }
    .ring { stroke: #191919; }
    .step, .whisker { stroke: #338ced; }
  }
"""


def _ticks(low: float, high: float, target: int = 8) -> list[float]:
    """Round tick values inside ``[low, high]``, about ``target`` of them."""
    raw = (high - low) / target
    base = 10.0 ** math.floor(math.log10(raw))
    step = next(m * base for m in (1, 2, 5, 10) if m * base >= raw * 0.999)
    first = math.ceil(low / step - 1e-9)
    return [i * step for i in range(first, math.floor(high / step + 1e-9) + 1)]


def _scope(table: dict[str, Any]) -> str:
    half = f", {table['half']} half" if table["half"] else ""
    return f"{table['split']} split{half}, n={table['queries']:,}"


def _outside(config: ParetoConfig, entry: dict[str, Any]) -> bool:
    (x0, x1), (y0, y1) = config.cost_range, config.accuracy_range
    return not (x0 <= entry["cost_per_1k_usd"] <= x1 and y0 <= entry["accuracy"] <= y1)


def render_svg(config: ParetoConfig, table: dict[str, Any], run_id: str) -> str:
    """Draw accuracy against cost: frontier as a blue staircase, dominated systems in grey."""
    (x0, x1), (y0, y1) = config.cost_range, config.accuracy_range
    right, bottom = WIDTH - _RIGHT, HEIGHT - _BOTTOM

    def x(cost: float) -> float:
        return _LEFT + (cost - x0) / (x1 - x0) * (right - _LEFT)

    def y(accuracy: float) -> float:
        return bottom - (min(max(accuracy, y0), y1) - y0) / (y1 - y0) * (bottom - _TOP)

    def text(tx: float, ty: float, content: str, css: str = "", anchor: str = "start") -> str:
        css = f' class="{css}"' if css else ""
        return (
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}"{css}>{escape(content)}</text>'
        )

    shown = [e for e in table["systems"] if not _outside(config, e)]
    hidden = [e for e in table["systems"] if _outside(config, e)]
    frontier = [e for e in shown if e["frontier"]]
    title = "Answer accuracy against API cost"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        f'<desc id="d">{escape(_scope(table))}. Source: {escape(run_id)}. On the frontier: '
        f"{escape(', '.join(e['label'] for e in table['systems'] if e['frontier']))}.</desc>",
        f"<style>{_STYLE}</style>",
        f'<rect class="surface" width="{WIDTH}" height="{HEIGHT}"/>',
        text(_LEFT, 30, title, "title"),
        text(_LEFT, 51, f"Judged accuracy on MultiHop-RAG ({_scope(table)})", "quiet"),
        f'<circle class="frontier" cx="{_LEFT + 5}" cy="74" r="{_RADIUS}"/>',
        text(_LEFT + 16, 78.5, "On the frontier, with 95% interval"),
        f'<circle class="other" cx="{_LEFT + 251}" cy="74" r="{_RADIUS}"/>',
        text(_LEFT + 262, 78.5, "Another system is at least as accurate for no more cost"),
    ]
    for tick in _ticks(y0, y1):
        out.append(f'<path class="grid" d="M{_LEFT} {y(tick):.1f}H{right}"/>')
        out.append(text(_LEFT - 10, y(tick) + 4.5, f"{tick:.0%}", "quiet", "end"))
    out.append(f'<path class="axis" d="M{_LEFT} {bottom}H{right}"/>')
    for tick in _ticks(x0, x1):
        out.append(text(x(tick), bottom + 20, f"${tick:.3f}", "quiet", "middle"))
    out.append(
        text((_LEFT + right) / 2, bottom + 42, "API list cost per 1,000 queries", "quiet", "middle")
    )
    if frontier:  # the best accuracy a given cost can buy
        path = f"M{x(frontier[0]['cost_per_1k_usd']):.1f} {y(frontier[0]['accuracy']):.1f}"
        for entry in frontier[1:]:
            path += f"H{x(entry['cost_per_1k_usd']):.1f}V{y(entry['accuracy']):.1f}"
        out.append(f'<path class="step" d="{path}H{right}"/>')
    for entry in frontier:
        low, high = entry["accuracy_ci95"]
        cx = x(entry["cost_per_1k_usd"])
        out.append(f'<path class="whisker" d="M{cx:.1f} {y(low):.1f}V{y(high):.1f}"/>')
    offsets = {s.label: s.offset for s in config.system}
    for entry in sorted(shown, key=lambda e: e["frontier"]):  # frontier marks on top
        cx, cy = x(entry["cost_per_1k_usd"]), y(entry["accuracy"])
        css = "frontier" if entry["frontier"] else "other"
        tip = f"{entry['label']}: {entry['accuracy']:.3f}, ${entry['cost_per_1k_usd']:.4f} per 1k"
        out.append(
            f'<circle class="{css} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="{_RADIUS + 1}">'
            f"<title>{escape(tip)}</title></circle>"
        )
        dx, dy = offsets[entry["label"]]
        if abs(dy) > _LEADER_FROM:
            stop = cy + dy - math.copysign(12, dy)
            out.append(f'<path class="leader" d="M{cx:.1f} {cy:.1f}L{cx + dx:.1f} {stop:.1f}"/>')
        css = "label" if entry["frontier"] else "label quiet"
        out.append(text(cx + dx, cy + dy, entry["label"], css, "end" if dx < 0 else "start"))
    notes = [
        f"Outside the plotted range: {e['label']}, {e['accuracy']:.1%} at "
        f"${e['cost_per_1k_usd']:.4f}."
        for e in hidden
    ]
    notes += config.notes
    out += [text(_LEFT, bottom + 68 + 18 * i, note, "quiet") for i, note in enumerate(notes)]
    return "\n".join([*out, "</svg>"]) + "\n"


def render_markdown(config: ParetoConfig, table: dict[str, Any], run_id: str) -> str:
    """Write every value of the chart as a markdown table, with the runs behind them."""
    lines = [
        f"# Answer accuracy against API cost ({_scope(table)})",
        "",
        f"Source: `{run_id}`. {config.description}".rstrip(),
        "",
        "Accuracy is judged, with a bootstrap 95% interval. Bounds count the answers the rules "
        "left to the judge as all wrong and all right. Cost is the API list price per 1,000 "
        "queries; local compute is not priced.",
        "",
        "| System | Frontier | Cost / 1k queries | Accuracy [95% CI] | Bounds | Run |",
        "|---|---|---|---|---|---|",
    ]
    for e in table["systems"]:
        (low, high), (lower, upper) = e["accuracy_ci95"], e["accuracy_bounds"]
        lines.append(
            f"| {e['label']} | {'yes' if e['frontier'] else ''} | ${e['cost_per_1k_usd']:.4f} | "
            f"{e['accuracy']:.3f} [{low:.3f}, {high:.3f}] | {lower:.3f}-{upper:.3f} | "
            f"`{e['run']}` |"
        )
    for note in config.notes:
        lines += ["", note]
    return "\n".join(lines) + "\n"
