from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Any, Tuple

from .request_schema import CandidateSelectionRequest, CandidateRecord
from src.runtime_settings import FORMAL_MODEL

SYSTEM_PROMPT = """You are reviewing LCA database provider candidates. Score semantic fit only. Do not invent providers. Return valid JSON only."""


def build_llm_scoring_prompt(request: CandidateSelectionRequest, candidates: List[CandidateRecord]) -> str:
    payload = {
        "task": "Score provider candidates for semantic fit, functional equivalence, and market representativeness.",
        "request": request.to_dict(),
        "scoring_scale": "0.0 to 1.0",
        "allowed_decision_hint": ["accept", "review", "reject"],
        "requirements": [
            "Return one score object per candidate whenever possible.",
            "Use the exact candidate_id string supplied for each candidate. Do not rewrite, shorten, or invent candidate IDs.",
            "Low impact alone is not enough; voltage, location, and representativeness matter.",
            "Reject byproduct or industry-specific providers if they do not represent the intended supply function.",
            "Prefer candidates matching baseline function and voltage rather than only low-carbon names.",
            "For electricity substitution, a market dataset matching the baseline voltage is usually more representative than a single production dataset with a different voltage.",
        ],
        "candidates": [
            {
                "ordinal": i,
                "candidate_id": c.candidate_id,
                "provider_name": c.provider_name,
                "reference_product": c.reference_product,
                "location": c.location,
                "unit": c.unit,
                "voltage": c.voltage,
                "bucket": c.bucket,
                "deterministic_scores": c.deterministic_scores,
            } for i, c in enumerate(candidates)
        ],
        "required_output_schema": {
            "scores": [
                {
                    "candidate_id": "exact candidate_id from input",
                    "ordinal": 0,
                    "semantic_fit_score": 0.0,
                    "functional_equivalence_score": 0.0,
                    "market_representativeness_score": 0.0,
                    "decision_hint": "accept|review|reject",
                    "reason": "short string",
                }
            ],
            "batch_notes": "optional short string"
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x
    except Exception:
        return default


def _normalize_decision_hint(value: Any) -> str:
    v = str(value or "review").strip().lower()
    if v in {"accept", "review", "reject"}:
        return v
    return "review"


def deterministic_semantic_scores(request: CandidateSelectionRequest, candidates: List[CandidateRecord]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in candidates:
        ds = c.deterministic_scores
        voltage = _coerce_float(ds.get("voltage_score", 0.0))
        market = _coerce_float(ds.get("market_representativeness_score", 0.0))
        profile = _coerce_float(ds.get("profile_score", 0.0))
        technology = _coerce_float(ds.get("technology_score", 0.0))
        if c.bucket.startswith("rejected_") or profile <= 0.0:
            decision = "reject"
        elif voltage >= 0.95 and market >= 0.75:
            decision = "accept"
        else:
            decision = "review"
        out[c.candidate_id] = {
            "semantic_fit_score": min(1.0, 0.5 * profile + 0.5 * technology),
            "functional_equivalence_score": voltage,
            "market_representativeness_score": market,
            "decision_hint": decision,
            "reason": "deterministic fallback semantic scoring",
            "source": "deterministic_fallback",
            "llm_scoring_status": "not_requested",
        }
    return out


def call_openai_compatible_json(prompt: str, model: Optional[str] = None, base_url: Optional[str] = None, api_key_env: str = "DASHSCOPE_API_KEY", timeout: int = 90) -> Dict[str, Any]:
    from openai import OpenAI
    api_key = os.environ.get(api_key_env) or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {api_key_env} or OPENAI_API_KEY")
    client = OpenAI(api_key=api_key, base_url=base_url or os.environ.get("OPENAI_BASE_URL"))
    resp = client.chat.completions.create(
        model=model or os.environ.get("OPENAI_MODEL", FORMAL_MODEL),
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
        timeout=timeout,
    )
    return json.loads(resp.choices[0].message.content)


def _build_alias_maps(candidates: List[CandidateRecord]) -> Tuple[Dict[str, CandidateRecord], Dict[str, CandidateRecord]]:
    by_id: Dict[str, CandidateRecord] = {}
    by_ordinal: Dict[str, CandidateRecord] = {}
    for i, c in enumerate(candidates):
        by_id[str(c.candidate_id)] = c
        by_ordinal[str(i)] = c
    return by_id, by_ordinal


def _normalize_llm_scores(data: Dict[str, Any], candidates: List[CandidateRecord]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Return scores keyed by candidate_id plus an auditable matching summary.

    The LLM is instructed to return exact candidate_id values, but this function
    also accepts an ordinal field to make the integration robust. Missing or
    malformed items are not silently treated as real LLM scores; the caller will
    explicitly mark them as fallback_missing_llm_score.
    """
    by_id, by_ordinal = _build_alias_maps(candidates)
    scores_by_id: Dict[str, Dict[str, Any]] = {}
    returned = data.get("scores", []) if isinstance(data, dict) else []
    if not isinstance(returned, list):
        returned = []
    unmatched_items: List[Dict[str, Any]] = []
    duplicate_ids: List[str] = []

    for item in returned:
        if not isinstance(item, dict):
            unmatched_items.append({"item": str(item)[:200], "reason": "not_object"})
            continue
        raw_id = str(item.get("candidate_id") or "").strip()
        ordinal = str(item.get("ordinal") if item.get("ordinal") is not None else "").strip()
        rec = by_id.get(raw_id)
        match_method = "candidate_id"
        if rec is None and ordinal:
            rec = by_ordinal.get(ordinal)
            match_method = "ordinal"
        if rec is None:
            unmatched_items.append({"candidate_id": raw_id, "ordinal": ordinal, "reason": "no_matching_input_candidate"})
            continue
        if rec.candidate_id in scores_by_id:
            duplicate_ids.append(rec.candidate_id)
            continue
        scores_by_id[rec.candidate_id] = {
            "semantic_fit_score": _coerce_float(item.get("semantic_fit_score")),
            "functional_equivalence_score": _coerce_float(item.get("functional_equivalence_score")),
            "market_representativeness_score": _coerce_float(item.get("market_representativeness_score")),
            "decision_hint": _normalize_decision_hint(item.get("decision_hint")),
            "reason": str(item.get("reason") or "LLM semantic candidate scoring").strip()[:1000],
            "source": "llm_openai_compatible",
            "llm_scoring_status": "matched",
            "match_method": match_method,
        }
    summary = {
        "requested_candidate_count": len(candidates),
        "returned_score_count": len(returned),
        "matched_score_count": len(scores_by_id),
        "missing_score_count": max(0, len(candidates) - len(scores_by_id)),
        "unmatched_returned_count": len(unmatched_items),
        "duplicate_returned_count": len(duplicate_ids),
        "unmatched_returned_items": unmatched_items[:20],
        "duplicate_candidate_ids": duplicate_ids[:20],
        "batch_notes": data.get("batch_notes") if isinstance(data, dict) else None,
    }
    return scores_by_id, summary


def _attach_batch_status(candidates: List[CandidateRecord], status: Dict[str, Any]) -> None:
    for c in candidates:
        c.metadata.setdefault("llm_candidate_scoring_batch", dict(status))


def summarize_llm_scoring(candidates: List[CandidateRecord]) -> Dict[str, Any]:
    source_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    errors: List[str] = []
    batch_status: Dict[str, Any] = {}
    for c in candidates:
        source = str((c.llm_scores or {}).get("source") or "missing")
        source_counts[source] = source_counts.get(source, 0) + 1
        status = str((c.llm_scores or {}).get("llm_scoring_status") or "missing")
        status_counts[status] = status_counts.get(status, 0) + 1
        err = (c.llm_scores or {}).get("llm_error")
        if err and str(err) not in errors:
            errors.append(str(err))
        if not batch_status and isinstance(c.metadata.get("llm_candidate_scoring_batch"), dict):
            batch_status = dict(c.metadata.get("llm_candidate_scoring_batch") or {})
    if batch_status:
        out = dict(batch_status)
    else:
        out = {"status": "unknown"}
    out.update({
        "source_counts": source_counts,
        "status_counts": status_counts,
        "error_messages": errors[:5],
        "candidate_count": len(candidates),
    })
    if source_counts.get("llm_openai_compatible", 0) > 0:
        out["status"] = "llm_openai_compatible_ok"
    elif source_counts.get("deterministic_fallback_after_llm_error", 0) > 0:
        out["status"] = "failed_fallback"
    elif source_counts.get("deterministic_fallback_missing_llm_score", 0) > 0:
        out["status"] = "llm_called_partial_or_no_match_fallback"
    elif source_counts.get("deterministic_fallback", 0) == len(candidates):
        out["status"] = "not_requested_deterministic_fallback"
    return out


def score_candidates_with_llm(
    request: CandidateSelectionRequest,
    candidates: List[CandidateRecord],
    *,
    use_llm: bool = False,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: str = "DASHSCOPE_API_KEY",
    allow_fallback: bool = True,
) -> List[CandidateRecord]:
    if not candidates:
        return candidates

    fallback_scores = deterministic_semantic_scores(request, candidates)

    if not use_llm:
        batch_status = {
            "enabled": False,
            "attempted": False,
            "status": "not_requested_deterministic_fallback",
            "requested_candidate_count": len(candidates),
            "matched_score_count": 0,
            "missing_score_count": len(candidates),
        }
        for c in candidates:
            c.llm_scores = dict(fallback_scores[c.candidate_id])
        _attach_batch_status(candidates, batch_status)
        return candidates

    batch_status: Dict[str, Any] = {
        "enabled": True,
        "attempted": True,
        "status": "started",
        "model": model or os.environ.get("OPENAI_MODEL", FORMAL_MODEL),
        "base_url": base_url or os.environ.get("OPENAI_BASE_URL"),
        "api_key_env": api_key_env,
        "requested_candidate_count": len(candidates),
    }
    try:
        prompt = build_llm_scoring_prompt(request, candidates)
        data = call_openai_compatible_json(prompt, model=model, base_url=base_url, api_key_env=api_key_env)
        llm_scores, summary = _normalize_llm_scores(data, candidates)
        batch_status.update(summary)
        batch_status["raw_response_keys"] = sorted(list(data.keys())) if isinstance(data, dict) else []
        if llm_scores:
            batch_status["status"] = "llm_openai_compatible_ok"
        else:
            batch_status["status"] = "llm_called_no_scores_matched"

        for c in candidates:
            if c.candidate_id in llm_scores:
                c.llm_scores = llm_scores[c.candidate_id]
            else:
                score = dict(fallback_scores[c.candidate_id])
                score["source"] = "deterministic_fallback_missing_llm_score"
                score["llm_scoring_status"] = "missing_llm_score"
                score["reason"] = "LLM scoring was requested, but this candidate did not receive a matched LLM score; deterministic fallback used for this candidate."
                c.llm_scores = score
    except Exception as e:
        if not allow_fallback:
            raise
        batch_status.update({
            "status": "failed_fallback",
            "error": str(e),
            "matched_score_count": 0,
            "missing_score_count": len(candidates),
        })
        for c in candidates:
            score = dict(fallback_scores[c.candidate_id])
            score["source"] = "deterministic_fallback_after_llm_error"
            score["llm_scoring_status"] = "llm_call_failed_fallback"
            score["llm_error"] = str(e)
            c.llm_scores = score

    _attach_batch_status(candidates, batch_status)
    return candidates
