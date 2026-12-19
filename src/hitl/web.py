from __future__ import annotations

"""Local browser UI for system-first HITL reviews.

The UI delegates validation and immutable storage to the existing HITL backend.
It binds to localhost by default and is intended for a researcher-managed,
isolated task directory.
"""

from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from .io import read_json, read_state
from .reviews import import_review
from .schema import DECISIONS, DIMENSIONS, DIMENSION_RATINGS, ValidationError, utc_now
from .tasks import import_independent_submission


LABELS = {
    "technical_validity": "Technical validity / 技术有效性",
    "functional_equivalence": "Functional equivalence / 功能等效性",
    "boundary_consistency": "Boundary consistency / 边界一致性",
    "parameter_credibility": "Parameter credibility / 参数可信度",
    "practical_feasibility": "Practical feasibility / 实际可行性",
}

REASON_GUIDANCE = {
    "technical_validity": "说明机制是否能在目标工艺中实现，并指出所依据的工艺条件、数据或文献。",
    "functional_equivalence": "说明替代前后产品功能、等级、性能和功能单位是否可比；列出尚未证明的性能要求。",
    "boundary_consistency": "指出哪些生命周期阶段、共产品、分配或回收负荷发生变化，以及是否与基准边界一致。",
    "parameter_credibility": "引用参数来源、年份、适用范围、单位和区间；说明参数与本案例的差异。",
    "practical_feasibility": "结合规模、设备、供应、质量控制、成本或运行条件说明可实施性和主要约束。",
}


def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,180}", value or ""):
        raise ValidationError("identifier contains unsupported characters")
    return value


def _tasks(run_dir: Path, expert_id: str) -> list[dict[str, Any]]:
    root = run_dir / "system_review_tasks" / _safe_id(expert_id)
    rows = []
    for path in sorted(root.glob("*.json")):
        task = read_json(path)
        if str(task.get("expert_id")) == expert_id:
            task["_path"] = path
            rows.append(task)
    return rows


def _independent_tasks(run_dir: Path, expert_id: str) -> list[dict[str, Any]]:
    root = run_dir / "independent_tasks" / _safe_id(expert_id)
    rows = []
    for path in sorted(root.glob("*.json")):
        task = read_json(path)
        if str(task.get("expert_id")) == expert_id:
            task["_path"] = path
            rows.append(task)
    return rows


def _submitted(run_dir: Path, expert_id: str) -> set[str]:
    path = run_dir / "review_index.json"
    if not path.exists():
        return set()
    return {str(x.get("strategy_id")) for x in read_json(path) if str(x.get("expert_id")) == expert_id}


def _proposed_cases(run_dir: Path, expert_id: str) -> set[str]:
    path = run_dir / "independent_submissions_index.json"
    if not path.exists():
        return set()
    return {str(x.get("case_id")) for x in read_json(path) if str(x.get("expert_id")) == expert_id}


def _form_value(form: dict[str, list[str]], name: str, limit: int = 20000) -> str:
    value = (form.get(name) or [""])[0].strip()
    if len(value) > limit:
        raise ValidationError(f"{name} exceeds {limit} characters")
    return value


def review_from_form(task: dict[str, Any], form: dict[str, list[str]], expert_id: str) -> dict[str, Any]:
    dimensions = {}
    for name in DIMENSIONS:
        dimensions[name] = {
            "rating": _form_value(form, f"{name}__rating").upper(),
            "reason": _form_value(form, f"{name}__reason"),
            "conditions": _form_value(form, f"{name}__conditions"),
        }
    changes_text = _form_value(form, "revision_changes")
    changes = [] if not changes_text else json.loads(changes_text)
    if not isinstance(changes, list):
        raise ValidationError("revision_changes must be a JSON array")
    return {
        "review_id": f"web_{expert_id}_{task['strategy']['strategy_id']}_{utc_now().replace(':', '').replace('+00:00', 'Z')}",
        "task_id": task.get("task_id"),
        "expert_id": expert_id,
        "case_id": task.get("case_id"),
        "strategy_id": task["strategy"]["strategy_id"],
        "strategy_version": task["strategy"].get("strategy_version", 1),
        "dimensions": dimensions,
        "final_decision": _form_value(form, "final_decision").upper(),
        "final_reason": _form_value(form, "final_reason"),
        "revision_changes": changes,
    }


def _strategy_table(strategy: dict[str, Any]) -> str:
    effect = strategy.get("computed_effect") or {}
    source = strategy.get("parameter_source") or {}
    risk = strategy.get("risk_and_boundary") or {}
    fields = [
        ("Description", strategy.get("strategy_description") or strategy.get("description")),
        ("Hotspots", strategy.get("hotspot_record_ids") or strategy.get("affected_record_ids")),
        ("Mechanism", strategy.get("mechanism")),
        ("Calculation mode", strategy.get("calculation_mode")),
        ("Parameter source", source),
        ("Proposed parameters", strategy.get("proposed_process_or_parameter")),
        ("Evidence", strategy.get("evidence")),
        ("Functional-equivalence claim", risk.get("functional_equivalence_claim") or strategy.get("functional_equivalence_claim")),
        ("Boundary risk", risk.get("boundary_risk") or strategy.get("boundary_risk")),
        ("Boundary change", risk.get("expected_boundary_change")),
        ("Methodology and compatibility", risk.get("compliance") or strategy.get("compatibility")),
        ("Historical computation", effect),
    ]
    rows = []
    for label, value in fields:
        if value in (None, "", [], {}):
            continue
        rendered = json.dumps(value, ensure_ascii=False, indent=2) if isinstance(value, (dict, list)) else str(value)
        rows.append(f"<tr><th>{escape(label)}</th><td><pre>{escape(rendered)}</pre></td></tr>")
    return "<table class='data'>" + "".join(rows) + "</table>"


def _dimension(name: str, disabled: bool = False) -> str:
    dis = " disabled" if disabled else ""
    options = "".join(f"<option value='{x}'>{x}</option>" for x in DIMENSION_RATINGS)
    guidance = escape(REASON_GUIDANCE[name])
    return f"<fieldset><legend>{escape(LABELS[name])}</legend><p class='hint'>{guidance}</p><label>Rating<select name='{name}__rating' required{dis}><option value=''>Select / 请选择</option>{options}</select></label><label>Reason / evidence<textarea name='{name}__reason' placeholder='请针对本项写出判断依据。 / Give a dimension-specific rationale.'{dis}></textarea></label><label>Conditions if CONDITIONAL<textarea name='{name}__conditions'{dis}></textarea></label></fieldset>"


def _task_page(task: dict[str, Any], already: bool, message: str = "") -> str:
    sid = str(task["strategy"]["strategy_id"])
    disabled = " disabled" if already else ""
    dimensions = "".join(_dimension(x, already) for x in DIMENSIONS)
    decisions = "".join(f"<option value='{x}'>{x}</option>" for x in DECISIONS)
    notice = escape(message) if message else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>HITL review</title><style>{CSS}</style></head><body><main><p><a href='/?expert={escape(str(task['expert_id']))}'>&larr; Task list</a></p><h1>System strategy review / 系统策略审核</h1><p class='notice'>This page records your review; it does not approve or calculate a scenario.</p><h2>{escape(sid)}</h2>{_strategy_table(task['strategy'])}<form method='post' action='/submit/{escape(sid)}'>{dimensions}<label>Final decision / 最终决定<select name='final_decision' required{disabled}><option value=''>Select / 请选择</option>{decisions}</select></label><label>Final reason / 最终理由<textarea name='final_reason' required{disabled}></textarea></label><label>Revision changes JSON array / 修改内容JSON数组<textarea name='revision_changes' placeholder='[]'{disabled}></textarea></label><button type='submit'{disabled}>Submit immutable review / 提交并锁定</button></form>{f"<p class='success'>{notice}</p>" if notice else ""}</main></body></html>"""


def _dashboard(run_dir: Path, expert_id: str, message: str = "") -> str:
    state = read_state(run_dir)
    done = _submitted(run_dir, expert_id)
    items = []
    for task in _tasks(run_dir, expert_id):
        sid = str(task["strategy"]["strategy_id"])
        status = "Submitted / 已提交" if sid in done else "Pending / 待提交"
        items.append(f"<li><a href='/task/{escape(sid)}?expert={escape(expert_id)}'>{escape(sid)}</a> — {status}</li>")
    proposal_items = []
    proposed = _proposed_cases(run_dir, expert_id)
    for task in _independent_tasks(run_dir, expert_id):
        cid = str(task["case_id"])
        status = "Submitted / 已提交" if cid in proposed else "Pending / 待提交"
        proposal_items.append(f"<li><a href='/proposal/{escape(cid)}?expert={escape(expert_id)}'>{escape(cid)}</a> — {status}</li>")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>HITL tasks</title><style>{CSS}</style></head><body><main><h1>HITL reviewer workspace</h1><p>Expert: <b>{escape(expert_id)}</b></p><p>Workflow: <b>{escape(str(state.get('workflow_mode', 'independent_then_system')))}</b></p><p class='notice'>Only tasks assigned to this expert are shown. Submitted records are immutable.</p><h2>Blind independent proposals / 独立策略提出</h2><ul>{''.join(proposal_items) or '<li>No independent tasks exported.</li>'}</ul><h2>Assigned system strategies / 系统策略审核</h2><ul>{''.join(items) or '<li>No system review tasks exported.</li>'}</ul>{f"<p class='success'>{escape(message)}</p>" if message else ""}</main></body></html>"


def _proposal_page(task: dict[str, Any], already: bool, message: str = "") -> str:
    context = task.get("case_context") or {}
    hotspots = task.get("hotspots") or []
    hotspot_html = "".join(
        f"<article class='hotspot'><h3>{escape(str(h.get('record_id')))} — {escape(str(h.get('flow_name')))}</h3><p>{escape(json.dumps(h, ensure_ascii=False, indent=2))}</p></article>"
        for h in hotspots
    )
    options = "".join(f"<option value='{escape(str(h.get('record_id')))}'>{escape(str(h.get('record_id')))} — {escape(str(h.get('flow_name')))}</option>" for h in hotspots)
    disabled = " disabled" if already else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Independent proposal</title><style>{CSS}</style></head><body><main><p><a href='/?expert={escape(str(task['expert_id']))}'>&larr; Task list</a></p><h1>Blind independent proposal / 独立策略提出</h1><p class='notice'>No system-generated strategy is shown in this task.</p><p><b>Case:</b> {escape(str(task.get('case_id')))}<br><b>Functional unit:</b> {escape(str(context.get('functional_unit')))}<br><b>Boundary:</b> {escape(str(context.get('system_boundary')))}</p><h2>Hotspots</h2>{hotspot_html}<form method='post' action='/submit-proposal/{escape(str(task['case_id']))}'><label>Proposal ID<input name='proposal_id' required{disabled}></label><label>Target hotspot records<select name='hotspot_record_ids' multiple required{disabled}>{options}</select></label><label>Strategy description<textarea name='strategy_description' required{disabled}></textarea></label><label>Mechanism<textarea name='mechanism'{disabled}></textarea></label><label>Target material or process<input name='target_material_or_process'{disabled}></label><label>Applicability conditions<textarea name='applicability_conditions'{disabled}></textarea></label><label>Parameter suggestions JSON array<textarea name='parameter_suggestions_json' placeholder='[]'{disabled}></textarea></label><label>Evidence JSON array<textarea name='evidence_json' placeholder='[]'{disabled}></textarea></label><label>Functional or boundary change note<textarea name='functional_or_boundary_change_note'{disabled}></textarea></label><button type='submit'{disabled}>Submit immutable proposal / 提交并锁定</button></form>{f"<p class='success'>{escape(message)}</p>" if message else ""}</main></body></html>"""


class HITLHandler(BaseHTTPRequestHandler):
    server_version = "HITLLocal/1.0"

    def _send(self, html: str, status: int = 200) -> None:
        data = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _task(self, sid: str) -> dict[str, Any] | None:
        return next((x for x in _tasks(self.server.run_dir, self.server.expert_id) if str(x["strategy"]["strategy_id"]) == sid), None)  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        expert = (parse_qs(parsed.query).get("expert") or [self.server.expert_id])[0]  # type: ignore[attr-defined]
        if expert != self.server.expert_id:  # type: ignore[attr-defined]
            self._send("<h1>Forbidden</h1>", 403)
            return
        if parsed.path in {"", "/"}:
            self._send(_dashboard(self.server.run_dir, expert))  # type: ignore[attr-defined]
            return
        if parsed.path.startswith("/proposal/"):
            case_id = parsed.path.removeprefix("/proposal/")
            task = next((x for x in _independent_tasks(self.server.run_dir, expert) if str(x.get("case_id")) == case_id), None)  # type: ignore[attr-defined]
            if task is None:
                self._send("<h1>Not found</h1>", 404)
                return
            already = case_id in _proposed_cases(self.server.run_dir, expert)  # type: ignore[attr-defined]
            self._send(_proposal_page(task, already, "Proposal already submitted and locked." if already else ""))
            return
        if parsed.path.startswith("/task/"):
            task = self._task(parsed.path.removeprefix("/task/"))
            if not task:
                self._send("<h1>Not found</h1>", 404)
                return
            sid = str(task["strategy"]["strategy_id"])
            self._send(_task_page(task, sid in _submitted(self.server.run_dir, expert), "Already submitted; this review is immutable." if sid in _submitted(self.server.run_dir, expert) else ""))  # type: ignore[attr-defined]
            return
        self._send("<h1>Not found</h1>", 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/submit-proposal/"):
            case_id = parsed.path.removeprefix("/submit-proposal/")
            expert = self.server.expert_id  # type: ignore[attr-defined]
            task = next((x for x in _independent_tasks(self.server.run_dir, expert) if str(x.get("case_id")) == case_id), None)  # type: ignore[attr-defined]
            if task is None:
                self._send("<h1>Not found</h1>", 404)
                return
            if case_id in _proposed_cases(self.server.run_dir, expert):  # type: ignore[attr-defined]
                self._send(_proposal_page(task, True, "Proposal already submitted; no overwrite is allowed."), 409)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 200_000:
                    raise ValidationError("submission is too large")
                form = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
                suggestions = json.loads(_form_value(form, "parameter_suggestions_json") or "[]")
                evidence = json.loads(_form_value(form, "evidence_json") or "[]")
                proposal = {
                    "proposal_id": _form_value(form, "proposal_id"),
                    "expert_id": expert,
                    "case_id": case_id,
                    "hotspot_record_ids": form.get("hotspot_record_ids") or [],
                    "strategy_description": _form_value(form, "strategy_description"),
                    "mechanism": _form_value(form, "mechanism"),
                    "target_material_or_process": _form_value(form, "target_material_or_process"),
                    "applicability_conditions": _form_value(form, "applicability_conditions"),
                    "parameter_suggestions": suggestions,
                    "evidence": evidence,
                    "functional_or_boundary_change_note": _form_value(form, "functional_or_boundary_change_note"),
                }
                source = self.server.run_dir / "web_proposals" / f"{proposal['proposal_id']}.json"  # type: ignore[attr-defined]
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
                import_independent_submission(self.server.run_dir, source, actor=f"web:{expert}")  # type: ignore[attr-defined]
                self.send_response(303)
                self.send_header("Location", f"/?expert={expert}")
                self.end_headers()
            except (ValidationError, ValueError, OSError, json.JSONDecodeError) as exc:
                self._send(f"<h1>Submission rejected</h1><p>{escape(str(exc))}</p>", 400)
            return
        if not parsed.path.startswith("/submit/"):
            self._send("<h1>Not found</h1>", 404)
            return
        sid = parsed.path.removeprefix("/submit/")
        task = self._task(sid)
        if not task:
            self._send("<h1>Not found</h1>", 404)
            return
        run_dir = self.server.run_dir  # type: ignore[attr-defined]
        expert = self.server.expert_id  # type: ignore[attr-defined]
        if sid in _submitted(run_dir, expert):
            self._send(_task_page(task, True, "Already submitted; no overwrite is allowed."), 409)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 200_000:
                raise ValidationError("submission is too large")
            form = {k: v for k, v in parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True).items()}
            review = review_from_form(task, form, expert)
            # Keep the submitted JSON as an immutable audit source.  The review
            # importer records this path in the review record; deleting a
            # temporary file would make the audit trail incomplete.
            source = run_dir / "web_submissions" / f"{review['review_id']}.json"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
            import_review(run_dir, source, actor=f"web:{expert}")
            self.send_response(303)
            self.send_header("Location", f"/?expert={expert}")
            self.end_headers()
        except (ValidationError, ValueError, OSError, json.JSONDecodeError) as exc:
            self._send(f"<h1>Submission rejected</h1><p>{escape(str(exc))}</p><p><a href='/?expert={escape(expert)}'>Back</a></p>", 400)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[hitl-web] {self.address_string()} - {fmt % args}")


def make_server(run_dir: Path, expert_id: str, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    if not (run_dir / "state.json").exists():
        raise FileNotFoundError(run_dir / "state.json")
    if not _tasks(run_dir, expert_id) and not _independent_tasks(run_dir, expert_id):
        raise ValidationError(f"no exported HITL tasks for expert {expert_id}")
    server = ThreadingHTTPServer((host, port), HITLHandler)
    server.run_dir = run_dir.resolve()  # type: ignore[attr-defined]
    server.expert_id = _safe_id(expert_id)  # type: ignore[attr-defined]
    return server


CSS = """
body{font-family:system-ui,sans-serif;background:#f4f6f8;color:#18212b;margin:0}main{max-width:1000px;margin:2rem auto;background:#fff;padding:2rem;border-radius:12px;box-shadow:0 2px 10px #0001}h1{margin-top:0}label{display:block;margin:1rem 0;font-weight:600}input,select,textarea{display:block;width:100%;box-sizing:border-box;margin-top:.35rem;padding:.55rem;border:1px solid #b7c1cc;border-radius:6px;font:inherit}textarea{min-height:4rem}button{background:#145da0;color:#fff;border:0;padding:.75rem 1rem;border-radius:6px;font-weight:700;cursor:pointer}button:disabled,input:disabled,select:disabled,textarea:disabled{opacity:.65}.notice{background:#eef6ff;border-left:4px solid #2878bd;padding:.75rem}.success{background:#ecf8ee;border-left:4px solid #2e8b57;padding:.75rem}.hint{margin:.5rem 0;color:#46525e;font-size:.95rem;line-height:1.5}.data{width:100%;border-collapse:collapse;margin:1rem 0}.data th,.data td{border:1px solid #d9e0e6;padding:.6rem;text-align:left;vertical-align:top}.data th{width:22%;background:#f4f7fa}.data pre{white-space:pre-wrap;word-break:break-word;margin:0}.hotspot{background:#f7f9fb;padding:.5rem 1rem;margin:.5rem 0}fieldset{border:1px solid #d9e0e6;border-radius:8px;padding:0 1rem 1rem;margin:1rem 0}legend{font-weight:700}a{color:#145da0}
"""
