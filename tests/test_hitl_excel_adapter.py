from __future__ import annotations

import json
from pathlib import Path
from html import escape
import zipfile

import pytest

from src.hitl.excel_adapter import INDEPENDENT_COLUMNS, REVIEW_REQUIRED_COLUMNS, _require_columns, import_independent_xlsx, import_review_xlsx, read_flat_xlsx
from src.hitl.schema import ValidationError
from src.hitl.tasks import FrozenPhaseError
from src.hitl.schema import sha256_file


TEMPLATES = None


def _write_fixture_xlsx(path, row):
    def column(number):
        name = ''
        while number:
            number, remainder = divmod(number - 1, 26)
            name = chr(65 + remainder) + name
        return name
    def cells(values, row_number):
        return ''.join(f'<c r="{column(i)}{row_number}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>' for i, v in enumerate(values, 1))
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             '<sheetData><row>' + cells(row, 1) + '</row><row>' + cells(row.values(), 2) + '</row></sheetData></worksheet>')
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="TEST_FIXTURE" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr('xl/worksheets/sheet1.xml', sheet)


@pytest.fixture(scope='module', autouse=True)
def fixture_workbooks(tmp_path_factory):
    global TEMPLATES
    TEMPLATES = tmp_path_factory.mktemp('synthetic_workbooks')
    independent = dict.fromkeys(sorted(INDEPENDENT_COLUMNS), '')
    independent.update(workbook_marker='TEST_FIXTURE', case_id='TEST_FIXTURE_CASE_PP')
    review = dict.fromkeys(sorted(REVIEW_REQUIRED_COLUMNS), '')
    review.update(workbook_marker='TEST_FIXTURE', case_id='TEST_FIXTURE_CASE_PP',
                  expert_id='TEST_FIXTURE_EXPERT', strategy_id='TEST_FIXTURE_STRATEGY_01',
                  task_id='TEST_FIXTURE_TASK_REVIEW_01', review_id='TEST_FIXTURE_REVIEW_01',
                  strategy_version='1', final_decision='ACCEPT', final_reason='TEST_FIXTURE reason')
    for key in ['technical_validity', 'functional_equivalence', 'boundary_consistency', 'parameter_credibility', 'practical_feasibility']:
        review[key + '_rating'] = 'PASS'
        review[key + '_reason'] = 'TEST_FIXTURE reason'
    _write_fixture_xlsx(TEMPLATES / 'TEST_FIXTURE_independent_strategy_template.xlsx', independent)
    _write_fixture_xlsx(TEMPLATES / 'TEST_FIXTURE_system_review_template.xlsx', review)


def test_fixture_workbooks_are_readable_and_separate() -> None:
    independent = TEMPLATES / "TEST_FIXTURE_independent_strategy_template.xlsx"
    review = TEMPLATES / "TEST_FIXTURE_system_review_template.xlsx"
    rows_i = read_flat_xlsx(independent)
    rows_r = read_flat_xlsx(review)
    assert len(rows_i) == len(rows_r) == 1
    assert rows_i[0]["workbook_marker"] == "TEST_FIXTURE"
    assert rows_i[0]["case_id"] == "TEST_FIXTURE_CASE_PP"
    assert "strategy_id" not in rows_i[0]
    assert rows_r[0]["strategy_id"] == "TEST_FIXTURE_STRATEGY_01"
    assert rows_r[0]["final_decision"] == "ACCEPT"
    assert rows_r[0]["workbook_marker"] == "TEST_FIXTURE"
    assert rows_r[0]["task_id"] == "TEST_FIXTURE_TASK_REVIEW_01"
    assert rows_r[0]["review_id"] == "TEST_FIXTURE_REVIEW_01"


def test_excel_adapter_rejects_unknown_and_missing_columns() -> None:
    with pytest.raises(ValidationError, match="columns mismatch"):
        _require_columns({"proposal_id": "p", "unexpected": "lost"}, INDEPENDENT_COLUMNS, "independent")


def test_valid_review_xlsx_imports_through_existing_schema_and_task_manifest(tmp_path: Path) -> None:
    run = tmp_path / "review_run"
    run.mkdir()
    (run / "state.json").write_text(json.dumps({"case_id": "TEST_FIXTURE_CASE_PP", "independent_phase_locked": True}), encoding="utf-8")
    (run / "expert_roster.json").write_text(json.dumps([{"expert_id": "TEST_FIXTURE_EXPERT"}]), encoding="utf-8")
    (run / "system_review_task_manifest.json").write_text(json.dumps([{
        "task_id": "TEST_FIXTURE_TASK_REVIEW_01", "expert_id": "TEST_FIXTURE_EXPERT", "strategy_id": "TEST_FIXTURE_STRATEGY_01"
    }]), encoding="utf-8")
    (run / "system_strategy_snapshot.json").write_text(json.dumps({"review_rows": [{
        "strategy_id": "TEST_FIXTURE_STRATEGY_01", "strategy_version": 1
    }]}), encoding="utf-8")
    source = TEMPLATES / "TEST_FIXTURE_system_review_template.xlsx"
    before_hash = sha256_file(source)
    result = import_review_xlsx(run, source)
    assert result["status"] == "IMPORTED"
    assert result["review_count"] == 1
    assert result["source_sha256"] == before_hash
    archived = Path(result["archived_original"])
    assert sha256_file(archived) == before_hash
    assert result["items"][0]["review_id"] == "TEST_FIXTURE_REVIEW_01"
    saved_review = json.loads(Path(result["items"][0]["path"]).read_text(encoding="utf-8"))
    assert saved_review["final_decision"] == "ACCEPT"
    assert saved_review["dimensions"]["technical_validity"]["rating"] == "PASS"
    assert saved_review["revision_changes"] == []


def test_excel_import_archives_original_and_respects_phase_locks(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "state.json").write_text(json.dumps({"independent_phase_locked": True}), encoding="utf-8")
    independent = TEMPLATES / "TEST_FIXTURE_independent_strategy_template.xlsx"
    with pytest.raises(FrozenPhaseError, match="independent phase is locked"):
        import_independent_xlsx(run, independent)
    archived = list((run / "excel_submissions_original").glob("independent_*.xlsx"))
    assert len(archived) == 1
    assert archived[0].read_bytes() == independent.read_bytes()

    review_run = tmp_path / "review_run"
    review_run.mkdir()
    (review_run / "state.json").write_text(json.dumps({"independent_phase_locked": False}), encoding="utf-8")
    review = TEMPLATES / "TEST_FIXTURE_system_review_template.xlsx"
    with pytest.raises(FrozenPhaseError, match="locked independent phase"):
        import_review_xlsx(review_run, review)
    archived_review = list((review_run / "excel_submissions_original").glob("review_*.xlsx"))
    assert len(archived_review) == 1
    assert archived_review[0].read_bytes() == review.read_bytes()
