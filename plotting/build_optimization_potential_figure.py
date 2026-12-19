#!/usr/bin/env python3
"""Build the main-text optimization potential interval figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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


def is_quantified(status: str) -> bool:
    return str(status) in {"computed", "fallback_computed"}


def build_case_table(result_csv: Path, baseline_csv: Path) -> pd.DataFrame:
    opt = pd.read_csv(result_csv)
    base = pd.read_csv(baseline_csv)[["seq", "case_id", "case_short", "product_group", "route_slot"]]
    df = base.merge(opt, on="case_id", how="left", validate="one_to_one")

    for level in ["conservative", "central", "ambitious"]:
        status_col = f"{level}_status"
        pct_col = f"{level}_pct"
        df[f"{level}_plot"] = df[pct_col].where(df[status_col].map(is_quantified))

    # Do not visually imply that an unquantified lower/central estimate is zero.
    df.loc[df["conservative_status"].ne("computed"), "conservative_plot"] = pd.NA
    df.loc[df["central_status"].ne("computed"), "central_plot"] = pd.NA
    df["case_short"] = df["case_short"].map(lambda value: CASE_DISPLAY_LABELS.get(value, value))
    return df.sort_values("seq").reset_index(drop=True)


def build_figure(result_csv: Path, baseline_csv: Path, output_stem: Path, data_out: Path) -> None:
    df = build_case_table(result_csv, baseline_csv)
    data_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_out, index=False)

    y_positions = list(range(len(df)))

    fig, ax = plt.subplots(figsize=(12.8, 6.65), dpi=300)
    fig.subplots_adjust(left=0.245, right=0.988, top=0.988, bottom=0.155)

    ax.set_facecolor("#ffffff")

    for x in [0, 20, 40, 60, 80, 100]:
        ax.axvline(x, color="#edf2f5", linewidth=0.55, zorder=1)

    range_color = "#d5dde3"
    conservative_color = "#6aaed6"
    central_color = "#244c66"
    ambitious_color = "#d8793c"

    for y, row in zip(y_positions, df.itertuples(index=False)):
        con = row.conservative_plot
        cen = row.central_plot
        amb = row.ambitious_plot
        plotted = [v for v in [con, cen, amb] if pd.notna(v)]
        if len(plotted) >= 2:
            ax.hlines(y, min(plotted), max(plotted), color=range_color, linewidth=0.95, zorder=2)

        if pd.notna(con):
            ax.plot(con, y, marker="|", markersize=9.2, markeredgewidth=1.45, color=conservative_color, zorder=4)
        if pd.notna(cen):
            ax.plot(cen, y, marker="o", markersize=4.35, color=central_color, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
        if pd.notna(amb):
            if len(plotted) == 1:
                ax.plot(amb, y, marker="|", markersize=11.5, markeredgewidth=1.75, color=ambitious_color, zorder=5)
            else:
                ax.plot(amb, y, marker="|", markersize=9.2, markeredgewidth=1.45, color=ambitious_color, zorder=4)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(df["case_short"], fontsize=8.15)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=8.9, width=0.7, length=3.2)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("GWP100 reduction relative to reference case (%)", fontsize=9.0, labelpad=7)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="x", color="#f1f4f6", linewidth=0.55, zorder=0)

    legend_elements = [
        Line2D([0], [0], marker="|", color=conservative_color, linestyle="None", markersize=9.2, markeredgewidth=1.45, label="Conservative"),
        Line2D([0], [0], marker="o", color=central_color, linestyle="None", markersize=4.7, label="Median"),
        Line2D([0], [0], marker="|", color=ambitious_color, linestyle="None", markersize=9.2, markeredgewidth=1.45, label="Aggressive"),
        Line2D([0], [0], color=range_color, linewidth=0.95, label="Range"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.60, 0.018),
        fontsize=8.25,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=1.15,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-csv",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--baseline-csv",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-stem",
        default="output/plots/build_optimization_potential_figure",
        type=Path,
    )
    parser.add_argument(
        "--data-out",
        default="output/plots/plot_data.csv",
        type=Path,
    )
    args = parser.parse_args()
    build_figure(args.result_csv, args.baseline_csv, args.output_stem, args.data_out)


if __name__ == "__main__":
    main()
