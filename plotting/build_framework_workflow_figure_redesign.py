#!/usr/bin/env python3
"""Build a redesigned journal-style framework figure for the manuscript."""

from __future__ import annotations

import argparse
import html
from pathlib import Path


W, H = 2100, 1180
FONT = "Arial, Helvetica, sans-serif"

INK = "#202124"
MUTED = "#5d6872"
LINE = "#8b949e"
LIGHT = "#d7dde3"
PANEL = "#f8fafb"
TEAL = "#2e8f90"
TEAL_DARK = "#176b6c"
TEAL_SOFT = "#e8f4f3"
BLUE = "#3e78ad"
BLUE_SOFT = "#edf5fb"
GREEN = "#2c8b57"
GREEN_SOFT = "#eef8ef"
AMBER = "#c98518"
AMBER_SOFT = "#fff5e4"
RED = "#b26a6a"
RED_SOFT = "#fbefef"
GRAY_SOFT = "#f3f5f7"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def wrap(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    count = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and count + add > max_chars:
            lines.append(" ".join(cur))
            cur = [word]
            count = len(word)
        else:
            cur.append(word)
            count += add
    if cur:
        lines.append(" ".join(cur))
    return lines


class SVG:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, text: str) -> None:
        self.parts.append(text)

    def rect(self, x: float, y: float, w: float, h: float, rx: float = 12, fill: str = "none", stroke: str = LINE, sw: float = 2, dash: str | None = None) -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = LINE, sw: float = 2, marker: bool = False, dash: str | None = None) -> None:
        marker_attr = ' marker-end="url(#arrow)"' if marker else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}" fill="none"{marker_attr}{dash_attr}/>')

    def path(self, d: str, stroke: str = LINE, sw: float = 2, fill: str = "none", marker: bool = False, dash: str | None = None) -> None:
        marker_attr = ' marker-end="url(#arrow)"' if marker else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}"{marker_attr}{dash_attr}/>')

    def circle(self, x: float, y: float, r: float, fill: str, stroke: str = "none", sw: float = 0) -> None:
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x: float, y: float, text: str, size: int = 22, weight: int = 400, fill: str = INK, anchor: str = "start", max_chars: int | None = None, line_height: float = 1.16) -> None:
        lines = []
        for part in text.split("\n"):
            lines.extend(wrap(part, max_chars) if max_chars else [part])
        attrs = f'x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"'
        if len(lines) == 1:
            self.add(f"<text {attrs}>{esc(lines[0])}</text>")
            return
        tspans = []
        for i, line in enumerate(lines):
            dy = 0 if i == 0 else size * line_height
            tspans.append(f'<tspan x="{x:.1f}" dy="{dy:.1f}">{esc(line)}</tspan>')
        self.add(f"<text {attrs}>{''.join(tspans)}</text>")


def table_icon(svg: SVG, x: float, y: float, s: float = 1.0) -> None:
    svg.rect(x, y, 86 * s, 96 * s, rx=6 * s, fill="#ffffff", stroke="#5c636a", sw=2)
    for i in range(1, 4):
        svg.line(x + 10 * s, y + (18 + i * 16) * s, x + 76 * s, y + (18 + i * 16) * s, stroke="#5c636a", sw=1.5)
    svg.line(x + 38 * s, y + 18 * s, x + 38 * s, y + 82 * s, stroke="#5c636a", sw=1.5)


def database_icon(svg: SVG, x: float, y: float, s: float = 1.0) -> None:
    svg.add(f'<ellipse cx="{x + 48*s:.1f}" cy="{y + 18*s:.1f}" rx="{48*s:.1f}" ry="{16*s:.1f}" fill="{GREEN_SOFT}" stroke="{GREEN}" stroke-width="2"/>')
    svg.rect(x, y + 18 * s, 96 * s, 60 * s, rx=0, fill=GREEN_SOFT, stroke=GREEN, sw=2)
    svg.add(f'<ellipse cx="{x + 48*s:.1f}" cy="{y + 78*s:.1f}" rx="{48*s:.1f}" ry="{16*s:.1f}" fill="{GREEN_SOFT}" stroke="{GREEN}" stroke-width="2"/>')
    svg.line(x, y + 18 * s, x, y + 78 * s, stroke=GREEN, sw=2)
    svg.line(x + 96 * s, y + 18 * s, x + 96 * s, y + 78 * s, stroke=GREEN, sw=2)


def audit_icon(svg: SVG, x: float, y: float, s: float = 1.0) -> None:
    svg.rect(x, y, 80 * s, 96 * s, rx=6 * s, fill="#ffffff", stroke=BLUE, sw=2)
    for i in range(3):
        yy = y + (27 + i * 20) * s
        svg.rect(x + 14 * s, yy - 9 * s, 13 * s, 13 * s, rx=2 * s, fill=BLUE_SOFT, stroke=BLUE, sw=1.5)
        svg.line(x + 36 * s, yy - 2 * s, x + 66 * s, yy - 2 * s, stroke=BLUE, sw=1.5)


def card(svg: SVG, x: float, y: float, w: float, h: float, title: str, body: str, fill: str, stroke: str, title_size: int = 20, body_size: int = 15, max_chars: int = 25) -> None:
    svg.rect(x, y, w, h, rx=14, fill=fill, stroke=stroke, sw=2)
    svg.text(x + w / 2, y + 30, title, size=title_size, weight=500, anchor="middle", max_chars=max_chars)
    if body:
        svg.text(x + w / 2, y + 59, body, size=body_size, fill=MUTED, anchor="middle", max_chars=max_chars, line_height=1.12)


def tag(svg: SVG, x: float, y: float, text: str, fill: str, stroke: str) -> None:
    w = max(72, 10 * len(text) + 26)
    svg.rect(x, y, w, 30, rx=15, fill=fill, stroke=stroke, sw=1.5)
    svg.text(x + w / 2, y + 21, text, size=14, weight=500, anchor="middle", fill=INK)


def numbered_step(svg: SVG, cx: float, cy: float, n: int, title: str, body: str, fill: str, stroke: str) -> None:
    w, h = 238, 112
    x, y = cx - w / 2, cy - h / 2
    svg.rect(x, y, w, h, rx=16, fill=fill, stroke=stroke, sw=2)
    svg.circle(x + 28, y + 28, 16, stroke, stroke=stroke, sw=0)
    svg.text(x + 28, y + 35, str(n), size=17, weight=700, fill="#ffffff", anchor="middle")
    svg.text(cx, y + 33, title, size=19, weight=500, anchor="middle", max_chars=24)
    svg.text(cx, y + 66, body, size=14, fill=MUTED, anchor="middle", max_chars=28, line_height=1.14)


def build_svg(path: Path) -> None:
    svg = SVG()
    svg.add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
        "<defs>"
        '<marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto" markerUnits="strokeWidth">'
        '<path d="M 0 0 L 12 6 L 0 12 z" fill="#7b858e"/>'
        "</marker>"
        "</defs>"
    )
    svg.rect(24, 24, W - 48, H - 48, rx=0, fill="#ffffff", stroke="#6f6f6f", sw=2)

    # Panel a
    svg.text(78, 65, "a", size=30, weight=700)
    svg.text(112, 65, "Core workflow: from an ordinary LCI table to auditable GWP100 results", size=29)
    svg.rect(72, 96, W - 144, 492, rx=22, fill=PANEL, stroke=LIGHT, sw=1.8)

    # Input block
    svg.text(120, 140, "Input", size=22, weight=700)
    table_icon(svg, 125, 180, 0.9)
    card(svg, 230, 174, 238, 92, "Ordinary LCI", "unmapped foreground rows", "#ffffff", LINE, max_chars=24)
    card(svg, 230, 300, 238, 92, "Case context", "functional unit and boundary", "#ffffff", LINE, max_chars=24)
    svg.line(349, 266, 349, 300, stroke=LINE, sw=2, marker=True)

    # Workflow spine
    centers = [610, 860, 1110, 1360, 1610]
    cy = 295
    steps = [
        ("Parse rows", "normalize names, amounts, units", GREEN_SOFT, GREEN),
        ("Semantic plan", "LLM interprets row roles and intent", BLUE_SOFT, BLUE),
        ("Map exchanges", "ecoinvent candidates, proxies, factors", TEAL_SOFT, TEAL),
        ("Calculate GWP100", "Brightway2 foreground calculation", GREEN_SOFT, GREEN),
        ("Audit result", "risk labels, contribution trace", BLUE_SOFT, BLUE),
    ]
    for i, (cx, (title, body, fill, stroke)) in enumerate(zip(centers, steps), 1):
        numbered_step(svg, cx, cy, i, title, body, fill, stroke)
        if i < len(centers):
            svg.line(cx + 119, cy, centers[i] - 119, cy, stroke=LINE, sw=2.5, marker=True)
    svg.line(468, 295, 491, 295, stroke=LINE, sw=2.5, marker=True)

    # LLM/rules lane tags
    svg.text(560, 450, "LLM-assisted reasoning", size=18, weight=500, fill=BLUE)
    svg.line(748, 444, 1010, 444, stroke=BLUE, sw=4)
    tag(svg, 820, 468, "LLM", BLUE_SOFT, BLUE)
    svg.text(1130, 450, "Deterministic constraints", size=18, weight=500, fill=GREEN)
    svg.line(1330, 444, 1585, 444, stroke=GREEN, sw=4)
    tag(svg, 1378, 468, "rules", GREEN_SOFT, GREEN)
    tag(svg, 1472, 468, "database", GREEN_SOFT, GREEN)
    tag(svg, 1592, 468, "bw2", GREEN_SOFT, GREEN)

    # Output block
    svg.text(1790, 140, "Outputs", size=22, weight=700)
    audit_icon(svg, 1750, 178, 0.78)
    svg.text(1840, 200, "Audited GWP100\nresult", size=19, weight=500, max_chars=18, line_height=1.08)
    svg.text(1840, 250, "row contributions; risk labels", size=14, fill=MUTED, max_chars=27)
    svg.rect(1748, 318, 76, 66, rx=7, fill=AMBER_SOFT, stroke=AMBER, sw=2)
    for i, h in enumerate([24, 38, 52]):
        svg.rect(1762 + i * 20, 370 - h, 12, h, rx=0, fill=AMBER, stroke=AMBER, sw=0)
    svg.text(1840, 340, "Mitigation\nportfolio", size=19, weight=500, max_chars=16, line_height=1.08)
    svg.text(1840, 390, "conservative, median, aggressive", size=14, fill=MUTED, max_chars=28)
    svg.line(1729, 295, 1760, 295, stroke=LINE, sw=2.5, marker=True)

    # Panel b
    svg.text(78, 652, "b", size=30, weight=700)
    svg.text(112, 652, "Mitigation generation, evidence gates, and validation design", size=29)
    svg.rect(72, 682, W - 144, 396, rx=22, fill="#ffffff", stroke=LIGHT, sw=1.8)

    # Mitigation pipeline
    svg.rect(118, 728, 1010, 270, rx=18, fill="#ffffff", stroke="#9ca3aa", sw=2, dash="10 8")
    svg.text(158, 770, "Mitigation-stage protocol", size=23, weight=500)
    m_steps = [
        (245, "Hotspot selection", "90% cumulative contribution", GREEN_SOFT, GREEN),
        (485, "Scenario drafting", "LLM proposes options and claims", BLUE_SOFT, BLUE),
        (725, "Evidence gate", "parameter source and boundary check", AMBER_SOFT, AMBER),
        (965, "Quantification", "database substitute or source factor", GREEN_SOFT, GREEN),
    ]
    for idx, (cx, title, body, fill, stroke) in enumerate(m_steps):
        card(svg, cx - 105, 815, 210, 96, title, body, fill, stroke, title_size=18, body_size=13, max_chars=22)
        if idx < len(m_steps) - 1:
            svg.line(cx + 105, 863, m_steps[idx + 1][0] - 105, 863, stroke=LINE, sw=2.2, marker=True)
    svg.text(635, 948, "Headline intervals require source-backed parameters and boundary consistency.", size=15, fill=MUTED, anchor="middle", max_chars=68)

    # Risk classes
    svg.rect(1160, 728, 370, 270, rx=18, fill=GRAY_SOFT, stroke=LIGHT, sw=2)
    svg.text(1195, 770, "Mapping and quantification status", size=23, weight=500)
    status = [
        (1205, 815, "accepted database match", GREEN_SOFT, GREEN),
        (1205, 870, "source-backed proxy/factor", AMBER_SOFT, AMBER),
        (1205, 925, "human-review required", RED_SOFT, RED),
    ]
    for x, y, text, fill, stroke in status:
        svg.rect(x, y, 34, 24, rx=5, fill=fill, stroke=stroke, sw=2)
        svg.text(x + 50, y + 18, text, size=17)

    # Validation evidence
    svg.rect(1565, 728, 420, 270, rx=18, fill="#ffffff", stroke="#9ca3aa", sw=2)
    svg.text(1600, 770, "Validation evidence", size=23, weight=500)
    evidence = [
        ("24-case literature comparison", "calculation accuracy"),
        ("Row-level audit", "mapping validity"),
        ("No-LLM ablation", "LLM contribution"),
        ("Multi-LLM test", "model robustness"),
        ("Expert review", "professional acceptability"),
    ]
    for i, (title, body) in enumerate(evidence):
        y = 794 + i * 38
        svg.circle(1608, y + 8, 5.5, TEAL)
        svg.text(1626, y + 9, title, size=15, weight=500)
        svg.text(1626, y + 27, body, size=13, fill=MUTED)

    # Bottom note
    svg.line(72, 1110, W - 72, 1110, stroke=LIGHT, sw=1.5)
    svg.text(1050, 1142, "Empirical validation in this study targets GWP100 climate-change impact; the same interface can call other Brightway2 methods.", size=18, fill=MUTED, anchor="middle")

    svg.add("</svg>")
    path.write_text("\n".join(svg.parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_svg(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
