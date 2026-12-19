#!/usr/bin/env python3
"""Build the main-text runtime and token consumption figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def load_report_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_case_table(package_dir: Path, baseline_csv: Path) -> pd.DataFrame:
    base = pd.read_csv(baseline_csv)[["seq", "case_id", "case_short", "product_group", "route_slot"]]
    rows = []
    for case_dir in sorted((package_dir / "optimization").iterdir()):
        if not case_dir.is_dir():
            continue
        summary_path = case_dir / "07_report" / "report_summary.json"
        if not summary_path.exists():
            continue
        summary = load_report_summary(summary_path)
        case_id = summary["case_id"]

        full_runtime = summary.get("full_pipeline_runtime", {})
        baseline_runtime = summary.get("baseline_stage_runtime", {})
        optimization_runtime = summary.get("optimization_stage_runtime", {})
        full_tokens = summary.get("full_pipeline_token_usage", {})
        baseline_tokens = summary.get("baseline_stage_token_usage", {})
        optimization_tokens = summary.get("optimization_stage_token_usage", {})

        rows.append(
            {
                "case_id": case_id,
                "baseline_seconds": baseline_runtime.get("total_elapsed_seconds"),
                "optimization_seconds": optimization_runtime.get("total_elapsed_seconds"),
                "total_seconds": full_runtime.get("total_elapsed_seconds"),
                "baseline_tokens": baseline_tokens.get("total_tokens"),
                "optimization_tokens": optimization_tokens.get("total_tokens"),
                "total_tokens": full_tokens.get("total_tokens"),
                "baseline_prompt_tokens": baseline_tokens.get("prompt_tokens"),
                "baseline_completion_tokens": baseline_tokens.get("completion_tokens"),
                "optimization_prompt_tokens": optimization_tokens.get("prompt_tokens"),
                "optimization_completion_tokens": optimization_tokens.get("completion_tokens"),
                "token_source": full_tokens.get("source"),
                "runtime_source": full_runtime.get("source"),
            }
        )

    usage = pd.DataFrame(rows)
    df = base.merge(usage, on="case_id", how="left", validate="one_to_one")
    if df[["baseline_seconds", "optimization_seconds", "baseline_tokens", "optimization_tokens"]].isna().any().any():
        missing = df[df[["baseline_seconds", "optimization_seconds", "baseline_tokens", "optimization_tokens"]].isna().any(axis=1)]
        raise ValueError(f"Missing runtime/token data for cases: {missing['case_id'].tolist()}")

    df["baseline_minutes"] = df["baseline_seconds"] / 60.0
    df["optimization_minutes"] = df["optimization_seconds"] / 60.0
    df["total_minutes"] = df["total_seconds"] / 60.0
    df["baseline_k_tokens"] = df["baseline_tokens"] / 1000.0
    df["optimization_k_tokens"] = df["optimization_tokens"] / 1000.0
    df["total_k_tokens"] = df["total_tokens"] / 1000.0
    df["case_short"] = df["case_short"].map(lambda value: CASE_DISPLAY_LABELS.get(value, value))
    return df.sort_values("seq").reset_index(drop=True)


def nice_xlim(max_value: float, step: int) -> float:
    return ((int(max_value) // step) + 1) * step


def build_figure(package_dir: Path, baseline_csv: Path, output_stem: Path, data_out: Path) -> None:
    df = build_case_table(package_dir, baseline_csv)
    data_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_out, index=False)

    y_positions = list(range(len(df)))
    baseline_color = "#2f9f92"
    optimization_color = "#d8793c"
    edge_color = "#5d6b75"

    fig, (ax_time, ax_token) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(13.1, 6.9),
        dpi=300,
        gridspec_kw={"width_ratios": [1.03, 1.0], "wspace": 0.14},
        sharey=True,
    )
    fig.subplots_adjust(left=0.245, right=0.985, top=0.955, bottom=0.15)

    for ax in (ax_time, ax_token):
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="x", labelsize=8.7, width=0.7, length=3.1)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", color="#edf1f4", linewidth=0.65, zorder=0)

    bar_height = 0.64
    ax_time.barh(
        y_positions,
        df["baseline_minutes"],
        height=bar_height,
        color=baseline_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )
    ax_time.barh(
        y_positions,
        df["optimization_minutes"],
        left=df["baseline_minutes"],
        height=bar_height,
        color=optimization_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )

    ax_token.barh(
        y_positions,
        df["baseline_k_tokens"],
        height=bar_height,
        color=baseline_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )
    ax_token.barh(
        y_positions,
        df["optimization_k_tokens"],
        left=df["baseline_k_tokens"],
        height=bar_height,
        color=optimization_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )

    ax_time.set_yticks(y_positions)
    ax_time.set_yticklabels(df["case_short"], fontsize=8.15)
    ax_time.invert_yaxis()
    ax_token.tick_params(axis="y", labelleft=False)

    ax_time.set_xlim(0, nice_xlim(float(df["total_minutes"].max()), 5))
    ax_token.set_xlim(0, nice_xlim(float(df["total_k_tokens"].max()), 50))
    ax_time.set_xlabel("Runtime (min)", fontsize=9.0, labelpad=7)
    ax_token.set_xlabel("Token consumption (k tokens)", fontsize=9.0, labelpad=7)

    ax_time.text(
        0.0,
        1.015,
        "a",
        transform=ax_time.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        weight="bold",
    )
    ax_token.text(
        0.0,
        1.015,
        "b",
        transform=ax_token.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        weight="bold",
    )

    total_runtime_h = df["total_seconds"].sum() / 3600.0
    total_tokens_m = df["total_tokens"].sum() / 1_000_000.0
    ax_time.text(
        0.98,
        1.012,
        f"Total = {total_runtime_h:.2f} h",
        transform=ax_time.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#4b5966",
    )
    ax_token.text(
        0.98,
        1.012,
        f"Total = {total_tokens_m:.2f}M tokens",
        transform=ax_token.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#4b5966",
    )

    legend_elements = [
        Patch(facecolor=baseline_color, edgecolor=edge_color, linewidth=0.45, label="LCIA calculation"),
        Patch(facecolor=optimization_color, edgecolor=edge_color, linewidth=0.45, label="Optimization generation"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.58, 0.035),
        fontsize=8.5,
        handlelength=1.5,
        columnspacing=1.25,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(output_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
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
        default="output/plots/build_runtime_token_consumption_figure",
        type=Path,
    )
    parser.add_argument(
        "--data-out",
        default="output/plots/plot_data.csv",
        type=Path,
    )
    args = parser.parse_args()
    build_figure(args.package_dir, args.baseline_csv, args.output_stem, args.data_out)


if __name__ == "__main__":
    main()
