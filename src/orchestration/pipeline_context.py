from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Optional
import json


@dataclass
class PipelineContext:

    run_id: str
    pipeline_dir: str

    # Core baseline / final outputs
    baseline_result: Optional[str] = None
    full_pipeline_summary: Optional[str] = None
    cross_scenario_ranking: Optional[str] = None
    final_summary: Optional[str] = None
    scenario_csv: Optional[str] = None
    flow_csv: Optional[str] = None

    # Optimization outputs
    provider_batch_report: Optional[str] = None
    amount_report: Optional[str] = None
    mixed_comparison: Optional[str] = None
    mixed_result: Optional[str] = None
    mixed_bundle: Optional[str] = None
    mixed_package_result: Optional[str] = None

    # HITL outputs
    hitl_summary: Optional[str] = None
    hitl_approved_summary: Optional[str] = None
    hitl_review_items: Optional[str] = None
    hitl_approved_only: Optional[str] = None
    human_review_queue: Optional[str] = None
    human_decisions: Optional[str] = None

    # Discovery metadata
    artifact_registry: Optional[str] = None
    completeness_score: Optional[int] = None

    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
