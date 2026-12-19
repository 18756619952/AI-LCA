#!/usr/bin/env python3
"""Build the main-text baseline relative error figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def fmt_pct(value: float) -> str:
    return f"{value:+.1f}%"


def bar_color(abs_error: float) -> str:
    if abs_error <= 10:
        return "#2f9f92"
    if abs_error <= 20:
        return "#e9c766"
    return "#e96a4d"


ROUTE_LABELS = {
    "Aluminum primary": "primary",
    "Aluminum secondary": "secondary",
    "Concrete OPC": "OPC",
    "Concrete GGBFS": "GGBFS",
    "Biodiesel palm": "palm",
    "Biodiesel UCO": "UCO",
    "Cement OPC": "OPC",
    "Cement RDF": "RDF",
    "LiOH brine": "brine",
    "LiOH spodumene": "spodumene",
    "HDPE virgin": "virgin",
    "HDPE recycled": "recycled",
    "H2 SMR": "SMR",
    "H2 electrolysis": "electrolysis",
    "Methanol SMR": "SMR",
    "Methanol reformer": "reformer",
    "PET virgin": "virgin",
    "PET recycled": "recycled",
    "PP virgin": "virgin",
    "PP recycled": "recycled",
    "Paper virgin board": "virgin",
    "Paper recycled board": "recycled",
    "Steel BF-BOF": "BF-BOF",
    "Steel EAF": "EAF",
}

PRODUCT_LABELS = {
    "Lithium hydroxide monohydrate": "LiOH.H2O",
    "Paper packaging board": "Paper board",
}


CASE_DISPLAY_LABELS = {
    "Aluminum primary": "Al-primary",
    "Aluminum secondary": "Al-secondary",
    "Concrete OPC": "Conc-OPC",
    "Concrete GGBFS": "Conc-GGBFS",
    "Biodiesel palm": "BD-palm",
    "Biodiesel UCO": "BD-UCO",
    "Cement OPC": "Cem-OPC",
    "Cement RDF": "Cem-RDF",
    "LiOH brine": "LiOH-brine",
    "LiOH spodumene": "LiOH-spodumene",
    "HDPE virgin": "HDPE-virgin",
    "HDPE recycled": "HDPE-recycled",
    "H2 SMR": "H2-SMR",
    "H2 electrolysis": "H2-electrolysis",
    "Methanol SMR": "MeOH-SMR",
    "Methanol reformer": "MeOH-reformer",
    "PET virgin": "PET-virgin",
    "PET recycled": "PET-recycled",
    "PP virgin": "PP-virgin",
    "PP recycled": "PP-recycled",
    "Paper virgin board": "Paper-virgin",
    "Paper recycled board": "Paper-recycled",
    "Steel BF-BOF": "Steel-BF-BOF",
    "Steel EAF": "Steel-EAF",
}


def apply_case_display_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["case_short"] = df["case_short"].map(lambda value: CASE_DISPLAY_LABELS.get(value, value))
    return df


def product_label(value: str) -> str:
    return PRODUCT_LABELS.get(value, value)


def build_figure(csv_path: Path, summary_path: Path, output_stem: Path) -> None:
    df = pd.read_csv(csv_path)
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    df = apply_case_display_labels(df.sort_values("seq", ascending=True).reset_index(drop=True))
    y_positions = list(range(len(df)))
    colors = [bar_color(v) for v in df["absolute_error_percent"]]

    fig = plt.figure(figsize=(13.8, 7.4), dpi=220)
    grid = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[22, 1.45],
        wspace=0.025,
        left=0.20,
        right=0.965,
        top=0.86,
        bottom=0.205,
    )
    ax = fig.add_subplot(grid[0, 0])
    ax_proxy = fig.add_subplot(grid[0, 1], sharey=ax)

    # Tolerance bands behind the bars.
    ax.axvspan(-30, -20, color="#faebe9", zorder=0)
    ax.axvspan(-20, -10, color="#fbf4df", zorder=0)
    ax.axvspan(-10, 10, color="#e8f4f2", zorder=0)
    ax.axvspan(10, 20, color="#fbf4df", zorder=0)
    ax.axvspan(20, 30, color="#faebe9", zorder=0)

    ax.barh(
        y_positions,
        df["signed_error_percent"],
        height=0.68,
        color=colors,
        edgecolor="#5d6b75",
        linewidth=0.55,
        zorder=3,
    )

    ax.axvline(0, color="#65717c", linewidth=0.9, zorder=4)
    for x in [-30, -20, -10, 10, 20, 30]:
        ax.axvline(x, color="#dde4ea", linewidth=0.75, zorder=1)

    for y, value in zip(y_positions, df["signed_error_percent"]):
        if value >= 0:
            ax.text(
                min(value + 0.45, 31.2),
                y,
                fmt_pct(value),
                va="center",
                ha="left",
                fontsize=8.6,
                color="#2f3b46",
            )
        else:
            ax.text(
                max(value - 0.45, -31.2),
                y,
                fmt_pct(value),
                va="center",
                ha="right",
                fontsize=8.6,
                color="#2f3b46",
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(df["case_short"], fontsize=8.7)
    ax.invert_yaxis()
    ax.set_xlim(-32, 31.8)
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    ax.tick_params(axis="x", labelsize=9.4)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlabel(
        "Relative difference from literature reference (%)\n"
        "(model baseline - source reference) / source reference",
        fontsize=9.4,
        labelpad=7,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#edf1f4", linewidth=0.7, zorder=0)

    # Fixed-width audit column for reviewed/proxy provider rows.
    ax_proxy.set_xlim(0, 1)
    ax_proxy.set_ylim(ax.get_ylim())
    ax_proxy.set_xticks([])
    ax_proxy.tick_params(axis="y", left=False, labelleft=False)
    for spine in ax_proxy.spines.values():
        spine.set_visible(False)
    ax_proxy.axvline(0.06, color="#dde4ea", linewidth=0.85)
    ax_proxy.text(
        0.52,
        1.015,
        "Reviewed/proxy\nprovider rows",
        transform=ax_proxy.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#4b5966",
        linespacing=1.0,
    )
    for y, count in zip(y_positions, df["reviewed_provider_count"]):
        ax_proxy.text(
            0.52,
            y,
            f"{int(count)}",
            ha="center",
            va="center",
            fontsize=8.7,
            family="DejaVu Sans Mono",
            color="#2f3b46" if count else "#8b97a3",
        )

    title = "Baseline LCIA validation against literature GWP values"
    subtitle = (
        f"{int(summary['can_report_final_lca_count'])}/"
        f"{int(summary['case_count'])} reportable baselines; "
        f"median absolute error {summary['median_absolute_error_percent']:.1f}%; "
        "all cases within +/-30%; "
        f"unresolved required rows = {int(summary['unresolved_required_rows_total'])}."
    )
    fig.text(0.5, 0.955, title, ha="center", va="top", fontsize=15.6, weight="bold")
    fig.text(0.5, 0.917, subtitle, ha="center", va="top", fontsize=9.7, color="#5d6878")

    legend_elements = [
        Line2D([0], [0], color="#2f9f92", lw=7, label="|error| <= 10%"),
        Line2D([0], [0], color="#e9c766", lw=7, label="10-20%"),
        Line2D([0], [0], color="#e96a4d", lw=7, label="20-30%"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.045),
        fontsize=8.8,
        handlelength=2.4,
        columnspacing=1.5,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def build_horizontal_clean_figure(csv_path: Path, summary_path: Path, output_stem: Path) -> None:
    df = pd.read_csv(csv_path)
    with summary_path.open("r", encoding="utf-8") as f:
        json.load(f)

    df = apply_case_display_labels(df.sort_values("seq", ascending=True).reset_index(drop=True))
    y_positions = list(range(len(df)))
    colors = [bar_color(v) for v in df["absolute_error_percent"]]

    fig, ax = plt.subplots(figsize=(12.9, 6.9), dpi=300)
    fig.subplots_adjust(left=0.245, right=0.985, top=0.975, bottom=0.155)

    ax.axvspan(-30, -20, color="#faebe9", zorder=0)
    ax.axvspan(-20, -10, color="#fbf4df", zorder=0)
    ax.axvspan(-10, 10, color="#e8f4f2", zorder=0)
    ax.axvspan(10, 20, color="#fbf4df", zorder=0)
    ax.axvspan(20, 30, color="#faebe9", zorder=0)

    ax.barh(
        y_positions,
        df["signed_error_percent"],
        height=0.66,
        color=colors,
        edgecolor="#5d6b75",
        linewidth=0.55,
        zorder=3,
    )

    ax.axvline(0, color="#65717c", linewidth=0.9, zorder=4)
    for x in [-30, -20, -10, 10, 20, 30]:
        ax.axvline(x, color="#dde4ea", linewidth=0.75, zorder=1)

    for y, value in zip(y_positions, df["signed_error_percent"]):
        if value >= 0:
            ax.text(
                min(value + 0.45, 31.2),
                y,
                fmt_pct(value),
                va="center",
                ha="left",
                fontsize=8.4,
                color="#2f3b46",
            )
        else:
            ax.text(
                max(value - 0.45, -31.2),
                y,
                fmt_pct(value),
                va="center",
                ha="right",
                fontsize=8.4,
                color="#2f3b46",
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(df["case_short"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-32, 32)
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    ax.tick_params(axis="x", labelsize=9.2, width=0.7, length=3.5)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlabel(
        "Relative difference from literature reference (%)",
        fontsize=9.2,
        labelpad=6,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="x", color="#edf1f4", linewidth=0.65, zorder=0)

    legend_elements = [
        Line2D([0], [0], color="#2f9f92", lw=7, label="≤10%"),
        Line2D([0], [0], color="#e9c766", lw=7, label="10–20%"),
        Line2D([0], [0], color="#e96a4d", lw=7, label="20–30%"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.60, 0.026),
        fontsize=8.4,
        handlelength=2.0,
        handletextpad=0.45,
        columnspacing=1.35,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def build_vertical_figure(csv_path: Path, summary_path: Path, output_stem: Path) -> None:
    df = pd.read_csv(csv_path)
    with summary_path.open("r", encoding="utf-8") as f:
        json.load(f)

    df = apply_case_display_labels(df.sort_values("seq", ascending=True).reset_index(drop=True))
    x_positions = list(range(len(df)))
    colors = [bar_color(v) for v in df["absolute_error_percent"]]

    # Double-column journal figure: 183 mm wide, compact enough for a main-text panel.
    fig = plt.figure(figsize=(183 / 25.4, 86 / 25.4), dpi=600)
    grid = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[1.0, 0.28],
        hspace=0.01,
        left=0.085,
        right=0.995,
        top=0.835,
        bottom=0.245,
    )
    ax = fig.add_subplot(grid[0])
    ax_labels = fig.add_subplot(grid[1], sharex=ax)

    # Tolerance bands behind the bars.
    ax.axhspan(-30, -20, color="#faebe9", zorder=0)
    ax.axhspan(-20, -10, color="#fbf4df", zorder=0)
    ax.axhspan(-10, 10, color="#e8f4f2", zorder=0)
    ax.axhspan(10, 20, color="#fbf4df", zorder=0)
    ax.axhspan(20, 30, color="#faebe9", zorder=0)

    bars = ax.bar(
        x_positions,
        df["signed_error_percent"],
        width=0.50,
        color=colors,
        edgecolor="#5d6b75",
        linewidth=0.45,
        zorder=3,
    )

    ax.axhline(0, color="#65717c", linewidth=0.55, zorder=4)
    for y in [-30, -20, -10, 10, 20, 30]:
        ax.axhline(y, color="#dde4ea", linewidth=0.45, zorder=1)

    ax.set_xlim(-0.75, len(df) - 0.25)
    ax.set_ylim(-32, 32)
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_ylabel(
        "Relative difference from literature reference (%)",
        fontsize=7.2,
    )
    ax.set_xticks(x_positions)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", labelsize=6.8, width=0.45, length=2.5)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#edf1f4", linewidth=0.35, zorder=0)

    # A fixed top audit row keeps the proxy counts aligned with the case bars.
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(x_positions)
    ax_top.set_xticklabels(
        [str(int(v)) for v in df["reviewed_provider_count"]],
        fontsize=5.8,
        family="DejaVu Sans Mono",
    )
    ax_top.tick_params(axis="x", length=0, pad=0.8, colors="#4b5966")
    ax_top.set_xlabel("Reviewed/proxy provider rows", fontsize=6.0, color="#4b5966", labelpad=3)
    for spine in ax_top.spines.values():
        spine.set_visible(False)

    # Bottom strip: aligned numerical relative differences plus case labels.
    ax_labels.set_ylim(0, 1)
    ax_labels.set_yticks([])
    ax_labels.set_xlim(ax.get_xlim())
    ax_labels.set_xticks(x_positions)
    ax_labels.set_xticklabels(df["case_short"], rotation=50, ha="right", fontsize=5.6)
    ax_labels.tick_params(axis="x", length=0, pad=1.5)
    for spine in ax_labels.spines.values():
        spine.set_visible(False)
    for idx, (x, value) in enumerate(zip(x_positions, df["signed_error_percent"])):
        ax_labels.text(
            x,
            0.88 if idx % 2 == 0 else 0.64,
            fmt_pct(value),
            ha="center",
            va="top",
            fontsize=4.7,
            color="#2f3b46",
            clip_on=False,
        )
    ax_labels.text(
        -0.72,
        0.78,
        "Error",
        ha="right",
        va="top",
        fontsize=5.0,
        color="#4b5966",
        clip_on=False,
    )

    legend_elements = [
        Patch(facecolor="#2f9f92", edgecolor="none", label="|error| <= 10%"),
        Patch(facecolor="#e9c766", edgecolor="none", label="10-20%"),
        Patch(facecolor="#e96a4d", edgecolor="none", label="20-30%"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(0.086, 0.985),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.9,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"))
    plt.close(fig)


def build_vertical_clean_figure(csv_path: Path, summary_path: Path, output_stem: Path) -> None:
    df = pd.read_csv(csv_path)
    with summary_path.open("r", encoding="utf-8") as f:
        json.load(f)

    df = apply_case_display_labels(df.sort_values("seq", ascending=True).reset_index(drop=True))
    x_positions = list(range(len(df)))
    colors = [bar_color(v) for v in df["absolute_error_percent"]]

    # Clean double-column main-text panel. Exact per-case values and proxy counts
    # are better kept in the SI table; the figure emphasizes the error envelope.
    fig, ax = plt.subplots(figsize=(183 / 25.4, 76 / 25.4), dpi=600)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.88, bottom=0.34)

    ax.axhspan(-30, -20, color="#e96a4d", alpha=0.08, zorder=0)
    ax.axhspan(-20, -10, color="#e9c766", alpha=0.15, zorder=0)
    ax.axhspan(-10, 10, color="#2f9f92", alpha=0.10, zorder=0)
    ax.axhspan(10, 20, color="#e9c766", alpha=0.15, zorder=0)
    ax.axhspan(20, 30, color="#e96a4d", alpha=0.08, zorder=0)

    bars = ax.bar(
        x_positions,
        df["signed_error_percent"],
        width=0.48,
        color=colors,
        edgecolor="#5d6b75",
        linewidth=0.42,
        zorder=3,
    )

    ax.axhline(0, color="#65717c", linewidth=0.55, zorder=4)
    for y in [-30, -20, -10, 10, 20, 30]:
        ax.axhline(y, color="#dfe6eb", linewidth=0.4, zorder=1)

    for i, (bar, value, abs_value) in enumerate(
        zip(bars, df["signed_error_percent"], df["absolute_error_percent"])
    ):
        if abs_value <= 10:
            continue
        x = bar.get_x() + bar.get_width() / 2
        if value >= 0:
            y = value + 1.0
            va = "bottom"
        else:
            y = value - 1.0
            va = "top"
        ha = "center"
        rotation = 0
        if i == 0:
            x += 0.08
            ha = "left"
        elif i == len(df) - 1:
            x -= 0.08
            ha = "right"
        ax.text(
            x,
            y,
            fmt_pct(value),
            ha=ha,
            va=va,
            fontsize=5.6,
            color="#2f3b46",
            rotation=rotation,
            clip_on=False,
        )

    ax.set_xlim(-0.75, len(df) - 0.25)
    ax.set_ylim(-35, 35)
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_ylabel("Relative difference from literature GWP (%)", fontsize=7.2)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(df["case_short"], rotation=50, ha="right", fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.tick_params(axis="y", labelsize=6.8, width=0.45, length=2.5)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#edf1f4", linewidth=0.35, zorder=0)

    legend_elements = [
        Patch(facecolor="#2f9f92", edgecolor="none", label="|error| <= 10%"),
        Patch(facecolor="#e9c766", edgecolor="none", label="10-20%"),
        Patch(facecolor="#e96a4d", edgecolor="none", label="20-30%"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.10),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.9,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"))
    plt.close(fig)


def build_grouped_maintext_figure(csv_path: Path, summary_path: Path, output_stem: Path) -> None:
    df = pd.read_csv(csv_path)
    with summary_path.open("r", encoding="utf-8") as f:
        json.load(f)

    df = df.sort_values("seq").reset_index(drop=True)
    product_order = []
    for product in df["product_group"]:
        if product not in product_order:
            product_order.append(product)

    bar_x = []
    route_labels = []
    product_centers = []
    product_boundaries = []
    cursor = 0.0
    inner_gap = 0.52
    group_gap = 1.10
    for product in product_order:
        group = df[df["product_group"] == product].sort_values("route_slot")
        xs = []
        for _, row in group.iterrows():
            xs.append(cursor)
            bar_x.append(cursor)
            route_labels.append(ROUTE_LABELS.get(row["case_short"], row["case_short"]))
            cursor += inner_gap
        product_centers.append((sum(xs) / len(xs), product_label(product)))
        product_boundaries.append(cursor - inner_gap / 2 + group_gap / 2)
        cursor += group_gap
    product_boundaries = product_boundaries[:-1]

    colors = [bar_color(v) for v in df["absolute_error_percent"]]

    fig, ax = plt.subplots(figsize=(183 / 25.4, 92 / 25.4), dpi=600)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.88, bottom=0.315)

    ax.axhspan(-30, -20, color="#e96a4d", alpha=0.075, zorder=0)
    ax.axhspan(-20, -10, color="#e9c766", alpha=0.14, zorder=0)
    ax.axhspan(-10, 10, color="#2f9f92", alpha=0.10, zorder=0)
    ax.axhspan(10, 20, color="#e9c766", alpha=0.14, zorder=0)
    ax.axhspan(20, 30, color="#e96a4d", alpha=0.075, zorder=0)

    bars = ax.bar(
        bar_x,
        df["signed_error_percent"],
        width=0.34,
        color=colors,
        edgecolor="#52616d",
        linewidth=0.42,
        zorder=3,
    )

    ax.axhline(0, color="#65717c", linewidth=0.55, zorder=4)
    for y in [-30, -20, -10, 10, 20, 30]:
        ax.axhline(y, color="#dfe6eb", linewidth=0.4, zorder=1)

    for boundary in product_boundaries:
        ax.axvline(boundary, color="#f1f4f6", linewidth=0.45, zorder=1)

    for bar, value, abs_value in zip(
        bars, df["signed_error_percent"], df["absolute_error_percent"]
    ):
        if abs_value <= 10:
            continue
        x = bar.get_x() + bar.get_width() / 2
        y = value + 1.1 if value >= 0 else value - 1.1
        ax.text(
            x,
            y,
            fmt_pct(value),
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=5.2,
            color="#2f3b46",
            rotation=0,
            clip_on=False,
        )

    ax.set_xlim(min(bar_x) - 0.7, max(bar_x) + 0.55)
    ax.set_ylim(-35, 35)
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_ylabel("Relative difference from literature GWP (%)", fontsize=7.2)
    ax.set_xticks(bar_x)
    ax.set_xticklabels(route_labels, rotation=90, ha="center", fontsize=5.2)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.tick_params(axis="y", labelsize=6.8, width=0.45, length=2.5)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#edf1f4", linewidth=0.35, zorder=0)

    blend = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for center, label in product_centers:
        ax.text(
            center,
            -0.26,
            label,
            transform=blend,
            ha="center",
            va="top",
            fontsize=5.8,
            color="#2f3b46",
            clip_on=False,
        )

    legend_elements = [
        Patch(facecolor="#2f9f92", edgecolor="none", label="|error| <= 10%"),
        Patch(facecolor="#e9c766", edgecolor="none", label="10-20%"),
        Patch(facecolor="#e96a4d", edgecolor="none", label="20-30%"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.10),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.9,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layout",
        choices=["vertical", "horizontal", "horizontal_clean"],
        default="horizontal_clean",
    )
    parser.add_argument("--style", choices=["annotated", "clean", "grouped"], default="grouped")
    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--summary",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-stem",
        default="output/plots/build_baseline_relative_error_figure",
        type=Path,
    )
    args = parser.parse_args()
    if args.layout == "horizontal":
        build_figure(args.csv, args.summary, args.output_stem)
    elif args.layout == "horizontal_clean":
        build_horizontal_clean_figure(args.csv, args.summary, args.output_stem)
    elif args.style == "grouped":
        build_grouped_maintext_figure(args.csv, args.summary, args.output_stem)
    elif args.style == "clean":
        build_vertical_clean_figure(args.csv, args.summary, args.output_stem)
    else:
        build_vertical_figure(args.csv, args.summary, args.output_stem)


if __name__ == "__main__":
    main()
