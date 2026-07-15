from __future__ import annotations

from typing import Callable, List, Optional

from .request_schema import CandidateSelectionRequest, CandidateRecord


def simple_intensity_screen(request: CandidateSelectionRequest, candidates: List[CandidateRecord], *, intensity_lookup: Optional[Callable[[CandidateRecord], float]] = None, required_max_ratio: float = 0.8, max_candidates: int = 12) -> List[CandidateRecord]:
    baseline = request.baseline_unit_impact
    for c in candidates[:max_candidates]:
        c.selected_for_intensity_screen = True
        if intensity_lookup is None or baseline is None:
            c.intensity = {"status": "not_calculated", "accepted": request.mode != "optimization_substitution", "reason": "no_intensity_lookup_or_baseline"}
        else:
            try:
                val = float(intensity_lookup(c))
                ratio = val / baseline if baseline else None
                accepted = ratio is not None and ratio <= required_max_ratio
                c.intensity = {"status": "passed" if accepted else "failed", "accepted": bool(accepted), "baseline_unit_impact": baseline, "candidate_unit_impact": val, "candidate_to_baseline_ratio": ratio, "required_max_ratio": required_max_ratio, "reason": "candidate_lower_than_baseline" if accepted else "candidate_not_low_enough"}
            except Exception as e:
                c.intensity = {"status": "error", "accepted": False, "reason": str(e)}
    return candidates[:max_candidates]
