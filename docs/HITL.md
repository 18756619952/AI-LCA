# Human-in-the-loop workflow

Install `pip install -r requirements.txt` once for the core model, HITL and
plotting. No separate HITL installation is needed. Run commands from the repository
root. Keep expert files and calculation inputs in a private directory outside
Git. Submissions, revisions, explicit review resolutions and numerical execution
are separate records. A computed result is not source verification or new
expert approval. No real questionnaires or human-subject records are bundled.

## Synthetic task demonstration

```bash
python examples/make_hitl_demo.py --output-dir demo_inputs
python scripts/hitl.py create --run-dir demo_run --case-model demo_inputs/case_model.json --expert-roster demo_inputs/expert_roster.json --assignments demo_inputs/assignments.json
python scripts/hitl.py export-independent --run-dir demo_run
```

This only generates TEST_FIXTURE task files, without API or LCA calls. Use a
fresh run directory. To use real inputs, replace them with your own case model,
roster and assignments; do not use fixture numbers as research results.

## Inputs and commands

- `case_model`: the optimization-stage case model with `case_id`, functional
  unit, boundary, `records`, `hotspots`, impact method/unit and baseline impact.
  A raw LCI CSV is not sufficient for this interface.
- `expert_roster`: list of objects with unique `expert_id`; `assignments`: list
  of `expert_id` / `case_id` pairs.
- Independent submissions contain `proposal_id`, `expert_id`, `case_id`,
  `hotspot_record_ids`, `strategy_description`, `parameter_suggestions` and
  `evidence`. Use `import-independent --submission FILE` and
  `freeze-independent --completion-records FILE`.
- `export-system-review` accepts the original scenario, contract, compliance,
  mapping and computed-result files. Every subcommand supports `--help`.
- Reviews identify the expert, case, strategy and version. Dimensions are
  `technical_validity`, `functional_equivalence`, `boundary_consistency`,
  `parameter_credibility`, `practical_feasibility`; ratings are `PASS`,
  `CONDITIONAL`, `FAIL`, `INSUFFICIENT_EVIDENCE`. The separate final decision
  is `ACCEPT`, `REVISE`, `REJECT` or `INSUFFICIENT_EVIDENCE`.
- `import-review --review FILE` and `import-review-xlsx --review-xlsx FILE`
  preserve submissions. `revise` creates a parent/child strategy version.
  `consensus` requires operator-authored decisions resolving expert conflicts.
  `revalidate` executes supported changes; `report` exports audit summaries.

Field validation is in `src/hitl/schema.py` and `src/hitl/excel_adapter.py`.
Missing parameters, blocked mappings, rejected ideas and computed strategies
remain distinct. Numerical execution never generates expert opinions.

## Branches, planning and the review interface

`scripts/hitl_expert_branches.py` accepts source/output roots and keeps expert
branches separate. `scripts/hitl.py execute-expert-case`,
`replan-expert-strategy` and `validate-expert-plan` expose bounded planning and
revalidation with explicit paths. LLM planning needs locally configured API
credentials. LCA execution needs your own Brightway project, LCIA methods and
licensed database. Never put API keys in submissions or source code.

For a prepared review run:

```bash
python scripts/hitl_web.py --run-dir PRIVATE_RUN --expert-id EXPERT_ID --port 8765
```

The interface binds to localhost. Importing the module does not start a server.

## Scoped portfolios

```bash
python scripts/hitl_scoped_portfolio.py --spec PRIVATE_SPEC.json --source-project PROJECT --database DATABASE --output-dir NEW_DIRECTORY
```

The specification contains `case_model`, validated standalone `items` keyed by
strategy ID, `mapping_by_sid`, original `decisions`, `expert_id`, `interval`
(`conservative`, `central`, `ambitious`), `partitions`, `direct_strategy_ids`,
optional `product_mix`, and `dispositions` for excluded strategies. Partitions
identify records, disjoint components, shares and explicit interventions. No
shares or parameters are inferred. The runner copies the Brightway project and
uses the existing scope-aware engine; it neither sums percentage reductions nor
merges experts. Source/evidence qualifications and blocked requests must remain
visible in any scientific interpretation.
