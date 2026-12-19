from __future__ import annotations

"""Execute one expert/case branch with the shared strategy-planning entry.

ACCEPT results are carried from the frozen run; changed/new strategies are
planned and recalculated. Review ratings remain untouched. No consensus,
scientific approval or literature verification is manufactured here.
"""

from pathlib import Path
from typing import Any

from .io import read_json
from .schema import sha256_file


def _archive_context(source_context_dir: Path | None, submission: dict[str, Any]) -> dict[str, Any]:
    if source_context_dir is None:
        return {}
    context = {}
    rid = str(submission.get('review_id') or '')
    excerpt = source_context_dir / 'source_reading' / (rid + '_excerpts.json')
    if rid and excerpt.exists():
        context['previously_retrieved_source_excerpts'] = read_json(excerpt)
        context['source_excerpt_sha256'] = sha256_file(excerpt)
    findings = source_context_dir.parent / 'hitl_manual_evidence_search_20261030' / 'parameter_evidence_findings_20261030.md'
    if findings.exists():
        context['previous_database_and_source_audit'] = {'path': str(findings), 'sha256': sha256_file(findings),
                                                        'text': findings.read_text()}
    return context


def run_expert_case(*, intake_dir: Path, output_dir: Path, expert_id: str, case_key: str,
                    model: str, project: str, database: str,
                    source_context_dir: Path | None = None, enable_search: bool = True) -> dict[str, Any]:
    """Append-only branch; both revision and supplement call the same planner."""
    from .feedback_execution import run_feedback_expert_case
    return run_feedback_expert_case(intake_dir=intake_dir, output_dir=output_dir,
        expert_id=expert_id, case_key=case_key, model=model, project=project,
        database=database, enable_search=enable_search, source_context_dir=source_context_dir)
