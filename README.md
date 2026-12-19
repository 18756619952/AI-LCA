# AI-LCA

AI-LCA is an auditable LLM-rule hybrid workflow for converting ordinary life
cycle inventory (LCI) tables into computable life cycle models and for generating
mitigation-strategy scenarios.

The framework uses large language models for semantic interpretation, database
search assistance, proxy suggestions, and strategy ideation. Rule modules, a
background life-cycle database, and a life-cycle calculation engine perform
constraint checking, candidate screening, risk labeling, numerical calculation,
and audit reporting.

## Scope of this Repository

This repository contains an integrated model, human-in-the-loop (HITL)
review/recalculation workflow, and plotting source code. It excludes real expert submissions,
case inventories, experimental results, licensed databases and generated figures.

Users should provide their own LCI tables and case configuration files.

## HITL and Plotting

The default installation below covers the core model, HITL and plotting.
See [HITL usage](docs/HITL.md) for expert review and recalculation, and
[plotting usage](docs/PLOTTING.md) for drawing scripts with explicit input paths.
The optional localhost review interface is `scripts/hitl_web.py`.
Plot inputs are not bundled: code alone cannot reproduce the manuscript data.
`examples/make_hitl_demo.py` generates marked synthetic task inputs, never
research evidence. Tests use synthetic fixtures and mocked services.

## Requirements

- Python 3.10 or later
- A configured Brightway2 environment
- A valid licensed background database, such as ecoinvent, if background
  process matching and LCIA calculation are required
- An OpenAI-compatible LLM endpoint for LLM-assisted interpretation and
  mitigation-strategy generation

The ecoinvent database is not redistributed in this repository.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

This single command installs dependencies for all three parts. The
`requirements-hitl.txt` and `requirements-plotting.txt` files organize feature
dependencies and are automatically included; users do not need to install them
separately. For development and automated tests, use
`pip install -r requirements-dev.txt` instead.

Dependency installation does not import a background database, configure LCIA
methods, set API credentials, or provide case data. Those must be supplied by
the user before a full LCA run.

## Workflow

1. Supply an LCI table and case configuration, then run the baseline and
   mitigation stages.
2. Export review tasks from the resulting case model and strategy artifacts.
   Experts submit their feedback through the HITL commands or local interface.
3. Import feedback, create explicit revisions and resolve review decisions.
   HITL reuses the model's optimization and LCIA modules to recalculate
   supported changes; blocked requests remain in the audit trail.
4. Supply the resulting tables to the plotting scripts.

HITL is connected to the calculation engine, but human review is an explicit
stage: running the main pipeline does not automatically collect feedback or
approve a strategy. Plotting is also explicitly invoked after results exist.

## Configuration

Copy `.env.example` to `.env` or export the corresponding variables in your
shell. API keys should never be committed to GitHub.

Common variables:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.example.com/v1"
export OPENAI_MODEL="your-model"
export LLM_LCA_BW2_PROJECT="your_brightway_project"
export LLM_LCA_BW2_DATABASE="your_background_database"
```

Model profiles can be configured in `configs/llm_model_profiles.json`.

## Running a Case

The recommended entry point is:

```bash
python scripts/run_case_from_yaml.py path/to/your_case.yaml --run-label test_run
```

To run only the baseline calculation stage:

```bash
python scripts/run_baseline_stage.py \
  --input path/to/lci.csv \
  --run-tag test_baseline \
  --case-id my_case \
  --product-name "Product name" \
  --functional-unit "1 kg product" \
  --system-boundary "cradle-to-gate" \
  --target-metric "GWP100" \
  --use-llm \
  --use-llm-query-expansion
```

To run optimization from a completed baseline/full-pipeline artifact:

```bash
python scripts/run_optimization_stage.py \
  --case-id my_case \
  --source-full-pipeline artifacts/baseline/full_pipeline/my_case_run \
  --run-label optimization_test
```

Generated outputs are written under `artifacts/` by default. The `artifacts/`
directory is ignored by Git.

## Repository Layout

```text
src/        Core model, mapping, baseline, LCIA, and optimization modules
config/     Rule profiles, mapping policies, unit bridges, and mechanism library
configs/    LLM model profile configuration
scripts/    Command-line entry points
src/hitl/   Expert feedback, revisions, branch management and recalculation
plotting/   Drawing scripts taking user-provided result files
docs/       HITL and plotting input formats and commands
examples/   Scripts generating marked synthetic demonstration inputs
```

## Data and Credentials

This repository does not contain proprietary background databases, API keys,
manuscript validation data, or generated run artifacts. Users are responsible
for configuring licensed databases and LLM credentials locally.

