from __future__ import annotations

from src.hitl.evidence_retrieval import retrieve_evidence_for_mapping_gaps


def _inputs(mapping_status: str = "no_database_candidate"):
    case = {
        "case_id": "TEST_FIXTURE_case",
        "product_name": "TEST_FIXTURE resin",
        "functional_unit": "1 kg resin",
        "system_boundary": "cradle-to-gate",
        "impact_method": ["TEST_FIXTURE", "GWP100"],
        "records": [{"record_id": "TEST_FIXTURE_row", "flow_name": "TEST_FIXTURE polymer", "unit": "kg"}],
    }
    contracts = {"contracts": [{
        "contract_id": "TEST_FIXTURE_contract",
        "scenario_id": "TEST_FIXTURE_scenario",
        "calculation_mode": "fuel_switch",
        "description": "TEST_FIXTURE change fuel",
        "mechanism": "TEST_FIXTURE lower impact fuel",
        "affected_record_ids": ["TEST_FIXTURE_row"],
        "database_search_terms": ["TEST_FIXTURE hydrogen"],
        "source_requirements": ["TEST_FIXTURE source needed"],
    }]}
    mapping = {"brightway_database": "TEST_FIXTURE_db", "mappings": [{
        "contract_id": "TEST_FIXTURE_contract",
        "status": mapping_status,
        "reason": "TEST_FIXTURE no match" if mapping_status == "parameter_mapped" else "TEST_FIXTURE mapping state",
        "candidate_count": 3,
    }]}
    return case, contracts, mapping


def test_external_search_is_gated_by_completed_database_miss_and_never_becomes_input():
    case, contracts, mapping = _inputs()
    seen = []

    def searcher(payload):
        seen.append(payload)
        return {
            "status": "ok",
            "source_mode": "TEST_FIXTURE_search",
            "content": "TEST_FIXTURE source lead; verify the source before use.",
            "search_info": {"search_results": [{"title": "TEST_FIXTURE report", "url": "https://example.invalid/report", "snippet": "TEST_FIXTURE"}]},
        }

    result = retrieve_evidence_for_mapping_gaps(case_model=case, contracts_doc=contracts, mapping_doc=mapping, searcher=searcher)
    assert len(seen) == 1
    assert result["retrieval_count"] == 1
    row = result["records"][0]
    assert row["trigger"] == "database_search_completed_no_accepted_candidate"
    assert row["verification_status"] == "UNVERIFIED_HUMAN_REVIEW_REQUIRED"
    assert row["calculation_input"] is False
    assert row["search_results"][0]["url"] == "https://example.invalid/report"
    assert row["verification_status"].startswith("UNVERIFIED_")


def test_database_unavailable_or_matching_candidate_does_not_trigger_external_search():
    case, contracts, mapping = _inputs("not_mapped")
    mapping["mappings"][0]["reason"] = "TEST_FIXTURE Brightway database unavailable"
    called = []
    result = retrieve_evidence_for_mapping_gaps(
        case_model=case,
        contracts_doc=contracts,
        mapping_doc=mapping,
        searcher=lambda payload: called.append(payload) or {},
    )
    assert result["retrieval_count"] == 0
    assert called == []

    mapping["mappings"][0].update({"status": "mapped", "reason": "TEST_FIXTURE accepted database candidate"})
    result = retrieve_evidence_for_mapping_gaps(
        case_model=case,
        contracts_doc=contracts,
        mapping_doc=mapping,
        searcher=lambda payload: called.append(payload) or {},
    )
    assert result["retrieval_count"] == 0
    assert called == []


def test_external_fallback_runs_only_when_explicitly_enabled_without_injected_searcher(monkeypatch):
    case, contracts, mapping = _inputs()
    calls = []
    monkeypatch.setattr(
        "src.hitl.evidence_retrieval._llm_evidence_context",
        lambda **kwargs: calls.append(kwargs) or {"status": "ok", "content": "TEST_FIXTURE", "search_info": {}},
    )
    skipped = retrieve_evidence_for_mapping_gaps(case_model=case, contracts_doc=contracts, mapping_doc=mapping)
    assert calls == []
    assert skipped["records"][0]["search_status"] == "search_not_requested"
    searched = retrieve_evidence_for_mapping_gaps(case_model=case, contracts_doc=contracts, mapping_doc=mapping, enabled=True)
    assert len(calls) == 1
    assert searched["records"][0]["search_enabled"] is True
