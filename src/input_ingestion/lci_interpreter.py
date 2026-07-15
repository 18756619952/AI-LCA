"""LLM-assisted raw LCI interpreter.

Purpose
-------
This module sits at the very front of the LLM-LCA workflow. It turns a raw/messy LCI
source into the canonical CSV schema expected by the downstream normalization, mapping,
system-boundary, and Brightway2 layers.

Implemented capabilities
------------------------
1. Table column meaning recognition for CSV-like tables, with heuristic aliases and optional LLM review.
2. Flow type and direction inference: input/output/emission/co-product/product/waste.
3. Functional unit and system-boundary inference with evidence and confidence.
4. Unit denominator/basis detection for mixed-basis inventories such as `g/kg feedstock`.
5. Missing-information warnings and schema-validation ready report.
6. Optional OpenAI-compatible LLM call. If no API key is available, the interpreter falls back to
   deterministic heuristics and records `used_llm=false`.

Important design choice
-----------------------
The LLM only interprets semantics and proposes a structured draft. Numeric normalization and
LCA calculations remain deterministic code paths. This avoids silent arithmetic errors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import base64
import csv
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.input_ingestion.schema_validator import validate_interpreted_records
from src.mapping.category_policies import (
    looks_like_bio_process_input,
    looks_like_commodity_chemical,
    looks_like_energy_carrier,
    looks_like_nutrient,
    looks_like_transport_service,
)


CANONICAL_COLUMNS = [
    "stage",
    "flow_name",
    "flow_type",
    "direction",
    "amount",
    "unit",
    "process_name",
    "notes",
    "source_basis",
]

COLUMN_ALIASES: Dict[str, List[str]] = {
    "stage": ["stage", "life cycle stage", "life-cycle stage", "module", "process stage", "section"],
    "flow_name": ["flow", "flow name", "input", "output", "emission", "item", "name", "material", "energy", "parameter"],
    "flow_type": ["flow type", "type", "category", "flow category"],
    "direction": ["direction", "io", "input output", "in out", "input/output"],
    "amount": ["amount", "value", "quantity", "qty", "mean", "inventory", "lci value"],
    "unit": ["unit", "units", "uom", "unit/basis", "basis unit"],
    "process_name": ["process", "process name", "activity", "operation", "subprocess"],
    "notes": ["notes", "note", "comment", "comments", "description", "source", "source_basis", "source basis"],
    "source_basis": ["source basis", "basis", "reference basis", "per", "denominator", "functional basis"],
}

FLOW_TYPE_KEYWORDS = {
    "electricity": ["electricity", "power", "kwh"],
    "fuel": ["fuel", "combustible", "gas", "biogas", "steam"],
    "transport": ["transport", "freight", "lorry", "truck", "train", "shipping", "tkm", "ton kilometer", "miles"],
    "nutrient": ["nutrient", "fertilizer", "fertiliser", "nitrogen", "phosphorus", "potassium"],
    "emission": ["emission", "emissions", "co2", "co₂", "ch4", "ch₄", "n2o", "n₂o", "nitrous oxide", "methane"],
    "co_product": ["co product", "co-product", "coproduct", "by product", "by-product"],
    "product": ["main product", "product output", "reference product", "final product"],
    "waste": ["waste", "sludge", "wastewater", "residue"],
    "chemical": ["chemical", "acid", "hydroxide", "carbonate", "oxide", "solvent", "enzyme", "biocatalyst", "microorganism", "herbicide"],
}

DIRECTION_OUTPUT_HINTS = ["output", "product", "co-product", "co product", "coproduct", "by-product", "by product"]
DIRECTION_EMISSION_HINTS = ["emission", "emissions", "to air", "direct emission", "n2o", "n₂o", "co2", "co₂", "ch4", "ch₄"]
DIRECTION_WASTE_HINTS = ["waste", "wastewater", "sludge"]


@dataclass
class FieldInference:
    value: Optional[str]
    status: str  # user_provided | inferred | missing_or_ambiguous
    confidence: str
    evidence: List[str] = field(default_factory=list)
    requires_user_confirmation: bool = False


@dataclass
class InterpretationReport:
    input_file: str
    input_kind: str
    used_llm: bool
    llm_backend: Optional[str]
    product_name: FieldInference
    functional_unit: FieldInference
    system_boundary: FieldInference
    records_total: int
    warnings: List[str] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    column_mapping: Dict[str, Optional[str]] = field(default_factory=dict)
    validation_report: Dict[str, Any] = field(default_factory=dict)
    llm_raw_result: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _norm(value: Any) -> str:
    text = _text(value).lower()
    text = text.replace("₂", "2").replace("₄", "4")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_float(value: Any) -> Optional[float]:
    try:
        text = _text(value).replace(",", "")
        if not text:
            return None
        return float(text)
    except Exception:
        return None


def _score_column(header: str, aliases: List[str]) -> int:
    h = _norm(header)
    score = 0
    for alias in aliases:
        a = _norm(alias)
        if not a:
            continue
        if h == a:
            score = max(score, 100)
        elif a in h or h in a:
            score = max(score, 70)
        else:
            # weak token overlap
            ht = set(h.split())
            at = set(a.split())
            if ht and at:
                overlap = len(ht & at)
                if overlap:
                    score = max(score, 10 * overlap)
    return score


def infer_column_mapping(headers: Iterable[str]) -> Dict[str, Optional[str]]:
    headers = list(headers)
    used: set[str] = set()
    mapping: Dict[str, Optional[str]] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        best_header: Optional[str] = None
        best_score = 0
        for header in headers:
            if header in used:
                continue
            score = _score_column(header, aliases)
            if score > best_score:
                best_score = score
                best_header = header
        if best_header and best_score >= 40:
            mapping[canonical] = best_header
            used.add(best_header)
        else:
            mapping[canonical] = None
    return mapping


def read_csv_table(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [{k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()} for row in reader]
        return rows, list(reader.fieldnames or [])


def _detect_source_basis(unit: str, explicit_basis: str = "") -> str:
    explicit_basis = _text(explicit_basis)
    if explicit_basis:
        return explicit_basis
    if "/" in _text(unit):
        return _text(unit).split("/", 1)[1].strip()
    return ""


def infer_flow_type(flow_name: str, unit: str = "", notes: str = "", direction: str = "") -> str:
    combined = _norm(" ".join([flow_name, unit, notes, direction]))
    # Ordering matters: co-product/product/emission before generic material/chemical.
    for flow_type in ["emission", "co_product", "waste"]:
        for kw in FLOW_TYPE_KEYWORDS[flow_type]:
            if _norm(kw) in combined:
                return flow_type
    for kw in FLOW_TYPE_KEYWORDS["product"]:
        if _norm(kw) in combined:
            return "product"
    if looks_like_transport_service(combined, unit=unit, flow_type=""):
        return "transport"
    if looks_like_energy_carrier(combined):
        return "electricity" if any(x in combined for x in ["electricity", "power", "kwh"]) else "fuel"
    if looks_like_nutrient(combined):
        return "nutrient"
    if looks_like_commodity_chemical(combined) or looks_like_bio_process_input(combined):
        return "chemical"
    if unit and _norm(unit).startswith("mj"):
        return "energy"
    return "material"


def infer_direction(flow_name: str, flow_type: str, unit: str = "", notes: str = "", raw_direction: str = "") -> str:
    d = _norm(raw_direction)
    if d in {"input", "in"}:
        return "input"
    if d in {"output", "out"}:
        return "output"
    if d in {"emission", "emissions"}:
        return "emission"
    if d == "waste":
        return "waste"

    combined = _norm(" ".join([flow_name, flow_type, unit, notes, raw_direction]))
    if flow_type == "emission" or any(_norm(x) in combined for x in DIRECTION_EMISSION_HINTS):
        return "emission"
    if flow_type in {"co_product", "product"} or any(_norm(x) in combined for x in DIRECTION_OUTPUT_HINTS):
        return "output"
    if flow_type == "waste" or any(_norm(x) in combined for x in DIRECTION_WASTE_HINTS):
        return "waste"
    return "input"


def infer_product_name(records: List[Dict[str, Any]], override: Optional[str] = None) -> FieldInference:
    if override:
        return FieldInference(value=override, status="user_provided", confidence="high", evidence=["CLI override"])
    output_products = []
    for rec in records:
        if _norm(rec.get("direction")) == "output" and _norm(rec.get("flow_type")) == "product":
            output_products.append(_text(rec.get("flow_name")))
    if output_products:
        return FieldInference(value=output_products[0], status="inferred", confidence="medium", evidence=[f"Detected product output: {output_products[0]}"])
    return FieldInference(value=None, status="missing_or_ambiguous", confidence="low", requires_user_confirmation=True)


def infer_functional_unit(records: List[Dict[str, Any]], product_name: Optional[str], override: Optional[str] = None) -> FieldInference:
    if override:
        return FieldInference(value=override, status="user_provided", confidence="high", evidence=["CLI override"])
    # If a product output has a simple amount/unit, use it as evidence but keep confirmation.
    for rec in records:
        if _norm(rec.get("direction")) == "output" and _norm(rec.get("flow_type")) == "product":
            amount = _parse_float(rec.get("amount"))
            unit = _text(rec.get("unit"))
            name = _text(rec.get("flow_name"))
            if amount and unit and "/" not in unit:
                return FieldInference(value=f"{amount:g} {unit} {name}", status="inferred", confidence="low", evidence=["Simple product output row"], requires_user_confirmation=True)
    # Common source_basis such as '1 kg reference product' or '1 MJ fuel'.
    basis_counts: Dict[str, int] = {}
    for rec in records:
        sb = _text(rec.get("source_basis"))
        if re.match(r"^\s*[0-9]*\.?[0-9]+\s+[A-Za-z]+\s+.+", sb):
            basis_counts[sb] = basis_counts.get(sb, 0) + 1
    if basis_counts:
        best = sorted(basis_counts.items(), key=lambda kv: kv[1], reverse=True)[0][0]
        return FieldInference(value=best, status="inferred", confidence="medium", evidence=["Most frequent source_basis with amount/unit/product pattern"])
    return FieldInference(value=None, status="missing_or_ambiguous", confidence="low", requires_user_confirmation=True)


def infer_system_boundary(records: List[Dict[str, Any]], override: Optional[str] = None) -> FieldInference:
    if override:
        return FieldInference(value=override, status="user_provided", confidence="high", evidence=["CLI override"])
    stages = [_norm(r.get("stage")) for r in records if _text(r.get("stage"))]
    joined = " ".join(stages)
    evidence: List[str] = []
    if any(x in joined for x in ["farming", "cultivation", "feedstock"]):
        evidence.append("Includes feedstock/agricultural upstream stage")
    if any(x in joined for x in ["upgrading", "production", "fermentation", "processing"]):
        evidence.append("Includes production/conversion stages")
    if not any(x in joined for x in ["combustion", "use phase", "operation", "tailpipe"]):
        evidence.append("No use/combustion stage detected")
    if evidence:
        return FieldInference(value="cradle-to-gate", status="inferred", confidence="medium", evidence=evidence, requires_user_confirmation=True)
    return FieldInference(value=None, status="missing_or_ambiguous", confidence="low", requires_user_confirmation=True)


def interpret_csv_heuristic(
    input_csv: Path,
    *,
    product_name: Optional[str] = None,
    functional_unit: Optional[str] = None,
    system_boundary: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], InterpretationReport]:
    raw_rows, headers = read_csv_table(input_csv)
    mapping = infer_column_mapping(headers)
    records: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for idx, row in enumerate(raw_rows, start=1):
        def get(canonical: str) -> str:
            header = mapping.get(canonical)
            return _text(row.get(header)) if header else ""

        flow_name = get("flow_name") or get("notes") or f"unnamed_flow_{idx}"
        unit = get("unit")
        notes = get("notes")
        raw_flow_type = get("flow_type")
        raw_direction = get("direction")
        flow_type = _norm(raw_flow_type).replace(" ", "_") if raw_flow_type else infer_flow_type(flow_name, unit, notes, raw_direction)
        direction = infer_direction(flow_name, flow_type, unit, notes, raw_direction)
        source_basis = get("source_basis") or _detect_source_basis(unit)
        stage = get("stage") or "unspecified_stage"
        process_name = get("process_name") or stage.replace("_", " ")
        amount = get("amount")

        rec = {
            "record_id": _text(row.get("record_id")) or f"row_{idx}",
            "stage": stage,
            "flow_name": flow_name,
            "flow_type": flow_type,
            "direction": direction,
            "amount": amount,
            "unit": unit,
            "process_name": process_name,
            "notes": notes,
            "source_basis": source_basis,
        }
        # Keep raw row for traceability as compact JSON.
        rec["raw_row_json"] = json.dumps(row, ensure_ascii=False)
        rec["interpretation_confidence"] = "heuristic"
        if "/" in unit:
            rec["requires_normalization"] = "true"
        else:
            rec["requires_normalization"] = "false"
        records.append(rec)

    prod = infer_product_name(records, override=product_name)
    fu = infer_functional_unit(records, product_name=prod.value, override=functional_unit)
    boundary = infer_system_boundary(records, override=system_boundary)

    if not fu.value:
        warnings.append("Functional unit could not be inferred. Provide --functional-unit before normalization.")
    if not prod.value:
        warnings.append("Product name could not be inferred reliably.")
    if not boundary.value:
        warnings.append("System boundary could not be inferred reliably.")

    validation = validate_interpreted_records(records, functional_unit=fu.value, system_boundary=boundary.value, product_name=prod.value)
    missing = list(dict.fromkeys(validation.missing_information))

    report = InterpretationReport(
        input_file=str(input_csv),
        input_kind="csv",
        used_llm=False,
        llm_backend=None,
        product_name=prod,
        functional_unit=fu,
        system_boundary=boundary,
        records_total=len(records),
        warnings=warnings,
        missing_information=missing,
        column_mapping=mapping,
        validation_report=validation.to_dict(),
    )
    return records, report


# === N5_UNIFIED_LLM_CLIENT_LCI_INTERPRETER_V1 BEGIN ===

def _llm_available() -> bool:
    return bool(
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("LLM_API_KEY")
    )


def _lci_llm_env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _lci_strip_json_fence(content: str) -> str:
    content = str(content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json|JSON)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return content.strip()


def _lci_extract_llm_content(raw: Any) -> str:
    if isinstance(raw, str):
        return raw

    if isinstance(raw, dict):
        if isinstance(raw.get("content"), str):
            return raw["content"]

        try:
            return raw["choices"][0]["message"]["content"]
        except Exception:
            pass

        try:
            return raw["output"]["choices"][0]["message"]["content"]
        except Exception:
            pass

    return str(raw)


def call_llm_interpreter(
    *,
    rows: List[Dict[str, Any]],
    heuristic_records: List[Dict[str, Any]],
    product_name: Optional[str],
    functional_unit: Optional[str],
    system_boundary: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Unified LCI interpreter LLM call.

    This replaces the old direct HTTP LLM path and routes the
    front-end LCI interpretation through src.llm.openai_compatible_client.
    """
    if not _llm_available():
        return None

    from src.llm.openai_compatible_client import call_openai_compatible_chat

    # N56G_LCI_INTERPRETER_TIMEOUT_ENV_BRIDGE_V1
    # Keep the front-end interpreter request smaller and configurable. Large
    # 80-row JSON prompts were causing read timeouts on some cases.
    sample_n = int(os.environ.get("LLM_LCI_INTERPRETER_SAMPLE_ROWS", "30"))
    sample_rows = rows[:sample_n]
    sample_records = heuristic_records[:sample_n]

    prompt = {
        "task": "Interpret a raw life-cycle inventory table into the canonical LCI schema. Do not calculate LCIA. Do not invent missing numeric values.",
        "canonical_columns": CANONICAL_COLUMNS,
        "user_overrides": {
            "product_name": product_name,
            "functional_unit": functional_unit,
            "system_boundary": system_boundary,
        },
        "requirements": [
            "Identify table column meanings.",
            "Classify each flow as material, energy, transport, product, co_product, emission, waste, or unknown.",
            "Classify direction as input, output, emission, waste, or unknown.",
            "Infer product name, functional unit, and system boundary only when evidence is present.",
            "Detect mixed unit bases such as mass/intermediate-product or energy/intermediate-product ratios.",
            "Report missing information and warnings.",
            "Return strict JSON only.",
        ],
        "raw_rows_sample": sample_rows,
        "heuristic_draft_records_sample": sample_records,
        "output_json_schema": {
            "product_name": {
                "value": "string|null",
                "status": "user_provided|inferred|missing_or_ambiguous",
                "confidence": "high|medium|low",
                "evidence": ["string"],
                "requires_user_confirmation": "boolean",
            },
            "functional_unit": {
                "value": "string|null",
                "status": "user_provided|inferred|missing_or_ambiguous",
                "confidence": "high|medium|low",
                "evidence": ["string"],
                "requires_user_confirmation": "boolean",
            },
            "system_boundary": {
                "value": "string|null",
                "status": "user_provided|inferred|missing_or_ambiguous",
                "confidence": "high|medium|low",
                "evidence": ["string"],
                "requires_user_confirmation": "boolean",
            },
            "records": [
                {
                    "record_id": "row_1",
                    "stage": "...",
                    "flow_name": "...",
                    "flow_type": "...",
                    "direction": "...",
                    "amount": "...",
                    "unit": "...",
                    "process_name": "...",
                    "notes": "...",
                    "source_basis": "...",
                    "requires_normalization": "true|false",
                    "interpretation_confidence": "high|medium|low",
                }
            ],
            "warnings": ["string"],
            "missing_information": ["string"],
        },
    }

    # N56G_LCI_INTERPRETER_TIMEOUT_ENV_BRIDGE_V1
    # Front-end LCI interpretation can inherit the general/optimization search
    # settings unless explicitly overridden.
    if "LLM_LCI_INTERPRETER_ENABLE_SEARCH" in os.environ:
        enable_search = _lci_llm_env_bool("LLM_LCI_INTERPRETER_ENABLE_SEARCH", False)
    else:
        enable_search = (
            _lci_llm_env_bool("LLM_OPTIMIZATION_ENABLE_SEARCH", False)
            or _lci_llm_env_bool("LLM_SEARCH_FORCED", False)
        )

    search_options = None
    if enable_search:
        search_options = {}
        if (
            _lci_llm_env_bool("LLM_LCI_SEARCH_FORCED", False)
            or _lci_llm_env_bool("LLM_SEARCH_FORCED", False)
        ):
            search_options["forced_search"] = True
        strategy = os.environ.get("LLM_LCI_SEARCH_STRATEGY") or os.environ.get("LLM_SEARCH_STRATEGY")
        if strategy:
            search_options["search_strategy"] = strategy

    try:
        raw = call_openai_compatible_chat(
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful LCA data-ingestion assistant. Return only valid JSON.",
                },
                {
                    "role": "user",
                    "content": json.dumps(prompt, ensure_ascii=False),
                },
            ],
            temperature=0,
            timeout=int(os.environ.get("LLM_LCI_INTERPRETER_TIMEOUT", "240")),
            response_format={"type": "json_object"},
            enable_search=enable_search,
            search_options=search_options,
        )

        content = _lci_strip_json_fence(_lci_extract_llm_content(raw))
        return json.loads(content)

    except Exception as exc:
        return {"_llm_error": str(exc)}

# === N5_UNIFIED_LLM_CLIENT_LCI_INTERPRETER_V1 END ===


def _field_from_llm(obj: Any, fallback: FieldInference) -> FieldInference:
    if not isinstance(obj, dict):
        return fallback
    return FieldInference(
        value=obj.get("value", fallback.value),
        status=obj.get("status", fallback.status),
        confidence=obj.get("confidence", fallback.confidence),
        evidence=list(obj.get("evidence") or fallback.evidence),
        requires_user_confirmation=bool(obj.get("requires_user_confirmation", fallback.requires_user_confirmation)),
    )


def _merge_llm_result(
    heuristic_records: List[Dict[str, Any]],
    heuristic_report: InterpretationReport,
    llm_result: Optional[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], InterpretationReport]:
    if not llm_result or llm_result.get("_llm_error"):
        if llm_result and llm_result.get("_llm_error"):
            heuristic_report.warnings.append(f"LLM interpretation failed; used heuristic fallback: {llm_result.get('_llm_error')}")
            heuristic_report.llm_raw_result = llm_result
        return heuristic_records, heuristic_report

    records = heuristic_records
    if isinstance(llm_result.get("records"), list) and len(llm_result["records"]) == len(heuristic_records):
        # Accept only canonical fields and preserve raw traceability from heuristic rows.
        merged: List[Dict[str, Any]] = []
        for h, l in zip(heuristic_records, llm_result["records"]):
            if not isinstance(l, dict):
                merged.append(h)
                continue
            rec = dict(h)
            for col in CANONICAL_COLUMNS + ["record_id", "requires_normalization", "interpretation_confidence"]:
                if col in l and _text(l.get(col)):
                    rec[col] = l.get(col)
            rec["interpretation_backend"] = "llm_reviewed"
            merged.append(rec)
        records = merged
    else:
        heuristic_report.warnings.append("LLM result did not contain the same number of records; kept heuristic records.")

    prod = _field_from_llm(llm_result.get("product_name"), heuristic_report.product_name)
    fu = _field_from_llm(llm_result.get("functional_unit"), heuristic_report.functional_unit)
    boundary = _field_from_llm(llm_result.get("system_boundary"), heuristic_report.system_boundary)
    warnings = list(heuristic_report.warnings) + [str(x) for x in (llm_result.get("warnings") or [])]
    missing = list(dict.fromkeys(list(heuristic_report.missing_information) + [str(x) for x in (llm_result.get("missing_information") or [])]))
    validation = validate_interpreted_records(records, functional_unit=fu.value, system_boundary=boundary.value, product_name=prod.value)

    report = InterpretationReport(
        input_file=heuristic_report.input_file,
        input_kind=heuristic_report.input_kind,
        used_llm=True,
        llm_backend=_llm_config()[2],
        product_name=prod,
        functional_unit=fu,
        system_boundary=boundary,
        records_total=len(records),
        warnings=warnings,
        missing_information=missing,
        column_mapping=heuristic_report.column_mapping,
        validation_report=validation.to_dict(),
        llm_raw_result=llm_result,
    )
    return records, report


def write_interpreted_csv(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(CANONICAL_COLUMNS)
    extras: List[str] = []
    for rec in records:
        for k in rec:
            if k not in fieldnames and k not in extras:
                extras.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + extras, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)


def interpret_raw_lci_file(
    input_file: Path,
    output_csv: Path,
    report_json: Path,
    *,
    input_kind: str = "auto",
    product_name: Optional[str] = None,
    functional_unit: Optional[str] = None,
    system_boundary: Optional[str] = None,
    use_llm: bool = False,
    strict: bool = False,
) -> InterpretationReport:
    input_kind = (input_kind or "auto").lower()
    if input_kind == "auto":
        suffix = input_file.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            input_kind = "csv"
        elif suffix in {".txt", ".md"}:
            input_kind = "text"
        elif suffix in {".pdf"}:
            input_kind = "pdf"
        elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            input_kind = "image"
        else:
            input_kind = "csv"

    if input_kind != "csv":
        # Keep this explicit rather than pretending OCR/PDF parsing happened. A future patch can
        # add PDF/image extraction. Users can first convert those sources to CSV or text.
        raise RuntimeError(
            f"Raw LCI input_kind={input_kind!r} is recognized but not yet executable in this local runner. "
            "Convert the table to CSV first, or add a PDF/image extraction plugin."
        )

    raw_rows, _headers = read_csv_table(input_file)
    heuristic_records, heuristic_report = interpret_csv_heuristic(
        input_file,
        product_name=product_name,
        functional_unit=functional_unit,
        system_boundary=system_boundary,
    )
    records, report = heuristic_records, heuristic_report
    if use_llm:
        llm_result = call_llm_interpreter(
            rows=raw_rows,
            heuristic_records=heuristic_records,
            product_name=product_name,
            functional_unit=functional_unit,
            system_boundary=system_boundary,
        )
        records, report = _merge_llm_result(heuristic_records, heuristic_report, llm_result)

    # In strict mode, stop if schema validator has errors or critical missing fields.
    validation = report.validation_report or {}
    if strict and (validation.get("errors", 0) or not report.functional_unit.value):
        raise RuntimeError(
            "Raw LCI interpretation failed strict validation. "
            f"errors={validation.get('errors')} missing={report.missing_information}"
        )

    write_interpreted_csv(output_csv, records)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    return report
