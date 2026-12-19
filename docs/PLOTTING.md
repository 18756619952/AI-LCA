# Plotting scripts

Install `pip install -r requirements.txt` once for the core model, HITL and
plotting. No separate plotting installation is needed. The scripts retain the
original drawing code with explicit input/output paths. They do not call LLMs
or calculate new LCA results. Experimental inputs and generated images are not
bundled. Historical filenames do not guarantee numbering in every manuscript.

```bash
python plotting/build_framework_workflow_figure_redesign.py --output output/plots/framework.svg
python plotting/build_baseline_relative_error_figure.py --csv PRIVATE_BASELINE.csv --summary PRIVATE_SUMMARY.json --output-stem output/plots/baseline
python plotting/build_optimization_potential_figure.py --result-csv PRIVATE_SCENARIOS.csv --baseline-csv PRIVATE_BASELINE.csv --data-out output/plots/scenario_data.csv --output-stem output/plots/mitigation
python plotting/build_runtime_token_consumption_figure.py --package-dir PRIVATE_PACKAGE --baseline-csv PRIVATE_BASELINE.csv --data-out output/plots/runtime_data.csv --output-stem output/plots/runtime
python plotting/build_fig5_ablation_multillm_combined.py --ablation-csv PRIVATE_ABLATION.csv --baseline-csv PRIVATE_MODEL_ERRORS.csv --cost-csv PRIVATE_MODEL_COSTS.csv --mitigation-csv PRIVATE_MODEL_SCENARIOS.csv --output-stem output/plots/multimodel
python plotting/build_figure4_figure5_hitl_split.py --source-json PRIVATE_HITL_PLOT.json --output-dir output/plots/hitl
```

The workflow diagram is static conceptual artwork; study-context wording is
retained from the original source. Other plots need numerical input files.
PNG/PDF/SVG/TIFF are exported where supported by the original implementation.
The multimodel PDF embeds the raster panel; the SVG is separately drawn.

## Input tables

`seq` controls case order. A baseline table contains `seq`, `case_id`,
`case_short`, `product_group`, `route_slot`, `signed_error_percent`,
`absolute_error_percent`. Annotated layouts may additionally use `reviewed_rows`,
`proxy_rows`, `gwp_model`, `gwp_reference`. The summary JSON supplies
`can_report_final_lca_count`, `case_count`, `median_absolute_error_percent`,
`unresolved_required_rows_total` for annotated layouts; clean layouts read it
without rendering those annotations.

The mitigation table contains `case_id`, `conservative_status`, `central_status`,
`ambitious_status`, and corresponding `conservative_pct`, `central_pct`,
`ambitious_pct` values. Runtime input is a caller-supplied package with
`optimization/CASE/07_report/report_summary.json` containing case ID and
baseline/optimization/full runtime and token-usage dictionaries. No package is
silently selected from the author's local archives.

For the combined ablation/multimodel drawing:

| Input | Columns |
|---|---|
| Ablation | `case_id`, `short_label`, `provider_failed_rows`, `provider_mapping_required_rows`, `can_be_used_as_final_lca`, `status` |
| Model errors | `case_id`, `model`, `relative_error_percent` |
| Model costs | `case_id`, `model`, `elapsed_seconds`, `total_tokens` |
| Model scenarios | `case_id`, `model`, `conservative_percent`, `central_percent`, `ambitious_percent` |

The original layout expects all three series (`DeepSeek`, `GPT-5.5`,
`Qwen3.7-Max`) for each case. DeepSeek is displayed as DeepSeek-V4-Pro. Model
provenance, planner failures and baseline differences must be qualified outside
the image; the renderer does not certify or repair results.

## HITL plot JSON

- `panel_a_historical_data`: ordered rows with `case_short`, `conservative_plot`,
  `central_plot`, `ambitious_plot` percentages.
- `panel_b_counts`: the five review-dimension keys in HITL.md, each holding
  `PASS`, `CONDITIONAL`, `FAIL`, `INSUFFICIENT_EVIDENCE` counts. Positive dimension
  totals must agree; the number of evaluations is derived from the input.
- `panel_c_portfolios`: rows keyed by `case` (`PP_Virgin` or `PET_Virgin`) and
  `expert` (`System-only`, `expert_A`, `expert_B`), with `values` for
  `conservative`, `central`, `ambitious`. The PET expert_B row also requires
  `sensitivity_min` and `sensitivity_max` dictionaries for these levels.

This is intentionally the original two-case PP/PET layout. Scenario spans and
sensitivity bounds are not confidence intervals. Input loading, font lookup and
count-dependent bounds are adapted; numerical values are never embedded or
replaced. Keep private input files outside Git. The Chinese-language image
export bundle and unpublished source artwork are not redistributed here.
