from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from src.hitl.web import make_server


def _fixture_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "system_review_tasks" / "E01").mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({
        "case_id": "CASE_PP",
        "workflow_mode": "system_first",
        "independent_phase_locked": False,
    }))
    (run / "expert_roster.json").write_text(json.dumps([{"expert_id": "E01"}]))
    strategy = {"strategy_id": "strategy_01", "strategy_version": 1, "description": "test strategy", "boundary_risk": "low"}
    task = {"task_id": "review_E01_strategy_01_v1", "expert_id": "E01", "case_id": "CASE_PP", "strategy": strategy}
    (run / "system_review_tasks" / "E01" / "strategy_01_v1.json").write_text(json.dumps(task))
    (run / "system_strategy_snapshot.json").write_text(json.dumps({"review_rows": [strategy]}))
    return run


def test_local_web_review_is_schema_validated_and_immutable(tmp_path: Path) -> None:
    run = _fixture_run(tmp_path)
    server = make_server(run, "E01", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        page = urlopen(f"{base}/?expert=E01").read().decode()
        assert "strategy_01" in page and "HITL reviewer workspace" in page
        review_page = urlopen(f"{base}/task/strategy_01?expert=E01").read().decode()
        assert "说明机制是否能在目标工艺中实现" in review_page
        assert "引用参数来源、年份、适用范围、单位和区间" in review_page
        fields = {
            "final_decision": "ACCEPT",
            "final_reason": "All dimensions pass for the fixture.",
            "revision_changes": "[]",
        }
        for name in ("technical_validity", "functional_equivalence", "boundary_consistency", "parameter_credibility", "practical_feasibility"):
            fields[f"{name}__rating"] = "PASS"
            fields[f"{name}__reason"] = "Evidence reviewed."
            fields[f"{name}__conditions"] = ""
        req = Request(f"{base}/submit/strategy_01", data=urlencode(fields).encode(), method="POST")
        try:
            urlopen(req)
        except HTTPError as exc:
            assert exc.code == 303
        review_index = json.loads((run / "review_index.json").read_text())
        assert len(review_index) == 1
        assert review_index[0]["final_decision"] == "ACCEPT"
        assert list((run / "web_submissions").glob("*.json"))
        second = Request(f"{base}/submit/strategy_01", data=urlencode(fields).encode(), method="POST")
        try:
            urlopen(second)
            raise AssertionError("duplicate submission was accepted")
        except HTTPError as exc:
            assert exc.code == 409
    finally:
        server.shutdown()
        server.server_close()


def test_local_web_accepts_blind_independent_proposal(tmp_path: Path) -> None:
    run = _fixture_run(tmp_path)
    independent_dir = run / "independent_tasks" / "E01"
    independent_dir.mkdir(parents=True)
    (independent_dir / "CASE_PP.json").write_text(json.dumps({
        "task_id": "independent_E01_CASE_PP",
        "expert_id": "E01",
        "case_id": "CASE_PP",
        "case_context": {"functional_unit": "1 kg polymer", "system_boundary": "cradle-to-gate"},
        "hotspots": [{"record_id": "row_01", "flow_name": "polymer feedstock", "amount": 1, "unit": "kg"}],
    }))
    server = make_server(run, "E01", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        page = urlopen(f"{base}/proposal/CASE_PP?expert=E01").read().decode()
        assert "No system-generated strategy is shown" in page
        fields = {
            "proposal_id": "P_E01_01",
            "hotspot_record_ids": "row_01",
            "strategy_description": "Use lower-carbon feedstock.",
            "mechanism": "Substitute feedstock while maintaining polymer grade.",
            "target_material_or_process": "polymer feedstock",
            "applicability_conditions": "Supplier PCF and grade testing required.",
            "parameter_suggestions_json": "[]",
            "evidence_json": "[]",
            "functional_or_boundary_change_note": "No functional unit change.",
        }
        req = Request(f"{base}/submit-proposal/CASE_PP", data=urlencode(fields).encode(), method="POST")
        try:
            urlopen(req)
        except HTTPError as exc:
            assert exc.code == 303
        index = json.loads((run / "independent_submissions_index.json").read_text())
        assert len(index) == 1
        archived = json.loads((run / index[0]["path"]).read_text())
        assert archived["proposal"]["strategy_description"] == "Use lower-carbon feedstock."
        assert (run / "web_proposals" / "P_E01_01.json").exists()
    finally:
        server.shutdown()
        server.server_close()
