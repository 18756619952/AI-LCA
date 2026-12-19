from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import write_json


def map_contracts(
    *,
    contracts_doc: dict[str, Any],
    case_model: dict[str, Any],
    output_dir: Path,
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    resolved_database = database or _infer_database(case_model)
    db_status = _database_status(project=project, database=resolved_database)
    reports = []
    for contract in contracts_doc.get("contracts") or []:
        if not isinstance(contract, dict):
            continue
        report = _map_one(contract, case_model=case_model, project=project, database=resolved_database)
        reports.append(report)
    doc = {
        "schema_version": "baseline_driven_optimization_mapping_audit_v1",
        "case_id": case_model.get("case_id"),
        "brightway_project": project,
        "brightway_database": resolved_database,
        "database_status": db_status,
        "mapping_count": len(reports),
        "mappings": reports,
    }
    write_json(output_dir / "04_mapping" / "mapping_audit.json", doc)
    return doc


def _map_one(contract: dict[str, Any], *, case_model: dict[str, Any], project: str | None, database: str | None) -> dict[str, Any]:
    db_status = _database_status(project=project, database=database)
    status = contract.get("computability_status")
    if status != "computable":
        return {
            "contract_id": contract.get("contract_id"),
            "scenario_id": contract.get("scenario_id"),
            "status": "not_mapped",
            "reason": contract.get("not_computable_reason") or "contract_not_computable",
            "accepted_candidates": [],
            "rejected_candidates": [],
        }
    if not db_status.get("available"):
        return {
            "contract_id": contract.get("contract_id"),
            "scenario_id": contract.get("scenario_id"),
            "status": "not_mapped",
            "reason": db_status.get("reason") or "brightway_database_unavailable",
            "database_status": db_status,
            "accepted_candidates": [],
            "rejected_candidates": [],
        }
    mode = contract.get("calculation_mode")
    if mode == 'coupled_energy_balance':
        from .coupled_energy import map_coupled_contract
        return map_coupled_contract(contract, case_model, project=project, database=database)
    if mode == "amount_scaling":
        return {
            "contract_id": contract.get("contract_id"),
            "scenario_id": contract.get("scenario_id"),
            "status": "parameter_mapped",
            "reason": "foreground_amount_scaling_uses_baseline_exchange",
            "accepted_candidates": [],
            "rejected_candidates": [],
        }
    if mode == "external_factor":
        return {
            "contract_id": contract.get("contract_id"),
            "scenario_id": contract.get("scenario_id"),
            "status": "parameter_mapped",
            "reason": "external_factor_uses_source_claimed_parameter",
            "accepted_candidates": [],
            "rejected_candidates": [],
        }
    candidates = _search_candidates(contract.get("database_search_terms") or [], project=project, database=database)
    baseline_records = [
        r
        for r in case_model.get("records") or []
        if isinstance(r, dict) and r.get("record_id") in set(contract.get("affected_record_ids") or [])
    ]
    accepted = _accept_candidates(contract, candidates, baseline_records=baseline_records)
    if not accepted and _can_use_source_claimed_parameter_mapping(contract):
        return {
            "contract_id": contract.get("contract_id"),
            "scenario_id": contract.get("scenario_id"),
            "status": "parameter_mapped",
            "reason": "no accepted database candidate; using source-claimed replacement ratio and relative impact parameter",
            "candidate_count": len(candidates),
            "accepted_candidate_count": 0,
            "accepted_candidates": [],
            "rejected_candidates": candidates[:20],
        }
    status = "mapped" if accepted else "no_database_candidate"
    return {
        "contract_id": contract.get("contract_id"),
        "scenario_id": contract.get("scenario_id"),
        "status": status,
        "reason": "accepted_database_candidate" if accepted else "no candidate matched functional and mechanism filters",
        "candidate_count": len(candidates),
        "accepted_candidate_count": len(accepted),
        "accepted_candidates": accepted[:20],
        "rejected_candidates": candidates[:20] if not accepted else [],
    }


def _can_use_source_claimed_parameter_mapping(contract: dict[str, Any]) -> bool:
    mode = contract.get("calculation_mode")
    if mode not in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}:
        return False
    params = contract.get("parameters") if isinstance(contract.get("parameters"), dict) else {}
    if not params.get("replacement_ratios"):
        return False
    has_relative_factor = bool(
        params.get("relative_impact_reduction_percents")
        or params.get("substitute_intensity_ratios")
        or params.get("substitute_absolute_intensities")
        or params.get("direct_burden_displacement_factor")
        or _intervals_have_relative_factor(params.get("parameter_intervals"))
    )
    if not has_relative_factor:
        return False
    source_claim = str(contract.get("parameter_source_claim") or "").strip()
    source_type = str(contract.get("parameter_source_type") or "").strip()
    verification = str(contract.get("parameter_verification_status") or "").strip()
    return bool(source_claim and source_type not in {"", "missing"} and verification in {"not_performed", "not_applicable"})


def _intervals_have_relative_factor(intervals: Any) -> bool:
    if not isinstance(intervals, dict):
        return False
    factor_names = {
        "relative_impact_reduction_percent",
        "impact_reduction_percent",
        "substitute_reduction_percent",
        "replacement_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
        "substitute_intensity_ratio",
        "relative_intensity_ratio",
        "replacement_intensity_ratio",
        "substitute_unit_impact_ratio",
        "relative_unit_impact_ratio",
    }
    for bundle in intervals.values():
        if not isinstance(bundle, dict):
            continue
        params = bundle.get("parameters") if isinstance(bundle.get("parameters"), dict) else {}
        names = set(params)
        top_name = str(bundle.get("parameter_name") or "")
        if top_name:
            names.add(top_name)
        for name in names:
            name_text = str(name or "").lower()
            if name_text in factor_names or any(name_text.endswith(suffix) for suffix in factor_names):
                return True
    return False


def _database_status(*, project: str | None, database: str | None) -> dict[str, Any]:
    if not database:
        return {"available": False, "reason": "missing_brightway_database_name", "project": project, "database": database}
    try:
        import bw2data as bd

        if project:
            bd.projects.set_current(project)
        if database not in bd.databases:
            return {
                "available": False,
                "reason": "brightway_database_not_registered_in_project",
                "project": project,
                "database": database,
                "registered_databases": [str(x) for x in bd.databases],
            }
        db = bd.Database(database)
        size = len(db)
        if size <= 0:
            return {
                "available": False,
                "reason": "brightway_database_registered_but_empty",
                "project": project,
                "database": database,
                "activity_count": size,
            }
        return {"available": True, "project": project, "database": database, "activity_count": size}
    except Exception as exc:
        return {
            "available": False,
            "reason": f"brightway_database_status_error:{type(exc).__name__}:{exc}",
            "project": project,
            "database": database,
        }


def _infer_database(case_model: dict[str, Any]) -> str:
    for record in case_model.get("records") or []:
        if not isinstance(record, dict):
            continue
        key = record.get("input_key")
        if isinstance(key, list) and len(key) >= 2 and str(key[0]).strip():
            return str(key[0])
    copied = ((case_model.get("baseline_artifacts") or {}).get("copied") or {})
    for meta in copied.values():
        text = str(meta)
        if "ecoinvent-3.9.1-cutoff" in text:
            return "ecoinvent-3.9.1-cutoff"
    return "ecoinvent-3.9.1-cutoff"


def _search_candidates(terms: list[str], *, project: str | None, database: str | None) -> list[dict[str, Any]]:
    if not database:
        return []
    try:
        import bw2data as bd

        if project:
            bd.projects.set_current(project)
        db = bd.Database(database)
        rows = []
        norm_terms = [t.lower() for t in terms if str(t).strip()]
        for act in db:
            text = " | ".join(str(act.get(k, "")).lower() for k in ["name", "reference product", "location", "unit"])
            score = sum(_term_score(text, term) for term in norm_terms)
            if score <= 0:
                continue
            rows.append({
                "activity_id": act.get("code"),
                "database": act.get("database"),
                "name": act.get("name"),
                "reference_product": act.get("reference product"),
                "location": act.get("location"),
                "unit": act.get("unit"),
                "score": score,
            })
        rows.sort(key=lambda r: (-float(r.get("score") or 0), str(r.get("name") or "")))
        return rows[:600]
    except Exception as exc:
        return [{"status": "database_search_error", "error": f"{type(exc).__name__}: {exc}"}]


def _term_score(text: str, term: str) -> float:
    if not term:
        return 0
    tokens = [t for t in term.replace(",", " ").split() if len(t) > 2]
    score = 0.0
    if term in text:
        score += 100.0
    for token in tokens:
        if token in text:
            score += 8.0
    return score


def _accept_candidates(
    contract: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    baseline_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    mode = contract.get("calculation_mode")
    terms_text = " ".join(str(x).lower() for x in contract.get("database_search_terms") or [])
    baseline_records = baseline_records or []
    accepted: list[dict[str, Any]] = []
    for cand in candidates:
        if cand.get("status") == "database_search_error":
            continue
        text = " ".join(str(cand.get(k) or "").lower() for k in ["name", "reference_product", "location", "unit"])
        if _is_same_product_geography_candidate(cand, baseline_records):
            continue
        if mode == "database_replacement":
            if _database_replacement_accept(terms_text, text, cand, baseline_records=baseline_records):
                accepted.append({**cand, "accept_reason": "database_replacement_mechanism_match"})
        elif mode == "ratio_replacement":
            if _ratio_replacement_accept(terms_text, text, cand, baseline_records, contract=contract):
                accepted.append({**cand, "accept_reason": "ratio_replacement_candidate"})
        elif mode == "fuel_switch":
            if _fuel_switch_accept(terms_text, text, cand, baseline_records):
                accepted.append({**cand, "accept_reason": "fuel_switch_candidate"})
        elif mode == "transport_switch":
            if _transport_switch_accept(terms_text, text, cand, baseline_records):
                accepted.append({**cand, "accept_reason": "transport_switch_candidate"})
        elif mode == "external_factor":
            accepted.append({**cand, "accept_reason": "external_factor_supporting_candidate"})
        if len(accepted) >= 30:
            break
    return accepted


def _database_replacement_accept(
    terms_text: str,
    candidate_text: str,
    candidate: dict[str, Any] | None = None,
    *,
    baseline_records: list[dict[str, Any]] | None = None,
) -> bool:
    baseline_records = baseline_records or []
    has_baseline_records = bool(baseline_records)
    baseline_is_electricity = has_baseline_records and all(
        _record_is_electricity_record(record) for record in baseline_records
    )
    candidate_is_electricity = _candidate_is_electricity(candidate or {}, candidate_text)
    if has_baseline_records and candidate_is_electricity and not baseline_is_electricity:
        return False
    if "electricity" in terms_text:
        if has_baseline_records and not baseline_is_electricity:
            return False
        return _electricity_supply_accept(candidate_text, candidate or {}, baseline_records=baseline_records or [])
    if "membrane" in terms_text or "sodium hydroxide" in terms_text:
        return "sodium hydroxide" in candidate_text and "membrane" in candidate_text
    if "chlor-alkali" in terms_text:
        return "chlor-alkali" in candidate_text and "membrane" in candidate_text
    return False


def _electricity_supply_accept(
    candidate_text: str,
    candidate: dict[str, Any],
    *,
    baseline_records: list[dict[str, Any]] | None = None,
) -> bool:
    unit = str(candidate.get("unit") or "").lower()
    name = str(candidate.get("name") or "").lower()
    ref = str(candidate.get("reference_product") or "").lower()
    if unit not in {"kilowatt hour", "kilowatt-hour", "kwh"}:
        return False
    if "electricity" not in ref:
        return False
    if not (name.startswith("market for electricity") or name.startswith("market group for electricity") or name.startswith("electricity production")):
        return False
    if not any(x in name + " " + ref for x in ["renewable", "wind", "photovoltaic", "hydro", "geothermal", "nuclear"]):
        return False
    baseline_voltage = _electricity_voltage(" ".join(_record_text(r) for r in (baseline_records or [])))
    candidate_voltage = _electricity_voltage(name + " " + ref)
    if baseline_voltage and candidate_voltage and baseline_voltage != candidate_voltage:
        return False
    return True


def _candidate_is_electricity(candidate: dict[str, Any], candidate_text: str = "") -> bool:
    text = " ".join([
        candidate_text,
        str(candidate.get("name") or "").lower(),
        str(candidate.get("reference_product") or "").lower(),
        str(candidate.get("unit") or "").lower(),
    ])
    return "electricity" in text or "kilowatt hour" in text or "kwh" in text


def _record_is_electricity_record(record: dict[str, Any]) -> bool:
    text = _record_text(record)
    return (
        str(record.get("flow_class") or "").lower() == "electricity"
        or "electricity" in text
        or "kilowatt hour" in text
        or "kwh" in text
    )


def _ratio_replacement_accept(
    terms_text: str,
    candidate_text: str,
    candidate: dict[str, Any],
    baseline_records: list[dict[str, Any]],
    *,
    contract: dict[str, Any] | None = None,
) -> bool:
    contract = contract or {}
    baseline_text = " ".join(_record_text(record) for record in baseline_records)
    family = _replacement_family(terms_text, baseline_text)
    mechanism = _replacement_mechanism(terms_text, contract)
    unit = str(candidate.get("unit") or "").lower()
    if baseline_records and any(_record_text(r).find("kilogram") >= 0 for r in baseline_records) and unit not in {"kilogram", "kg"}:
        return False
    if not _candidate_mechanism_compatible(mechanism, candidate_text):
        return False
    if str(contract.get("target_scope") or "") == "product_composition" and not _product_composition_candidate_matches_affected_material(
        candidate_text,
        baseline_records,
    ):
        return False

    if family == "pet":
        if str(contract.get("target_scope") or "") == "product_composition" and any(x in terms_text for x in ["recycled", "recycling", "circular", "secondary"]):
            return (
                any(x in candidate_text for x in ["polyethylene terephthalate", "pet", "terephthalate"])
                and any(x in candidate_text for x in ["recycled", "secondary"])
                and not _is_waste_only_candidate(candidate)
            )
        if any(x in terms_text for x in ["pta", "terephthalic acid", "purified terephthalic acid"]):
            return _pta_candidate_accept(candidate_text, candidate)
        if any(x in terms_text for x in ["recycled", "recycling", "circular"]):
            return (
                any(x in candidate_text for x in ["terephthalate", "pet"])
                and "recycled" in candidate_text
                and not _is_waste_only_candidate(candidate)
            )
        if any(x in terms_text for x in ["bio", "biomass", "renewable"]):
            return any(x in candidate_text for x in ["terephthalate", "pta"]) and any(x in candidate_text for x in ["bio", "biomass", "renewable"])
        return any(x in candidate_text for x in ["terephthalate", "pet"])
    if family == "pta":
        if any(x in terms_text for x in ["bio", "biomass", "renewable"]):
            return _pta_candidate_accept(candidate_text, candidate) and any(
                x in candidate_text for x in ["bio", "biomass", "renewable"]
            )
        return _pta_candidate_accept(candidate_text, candidate)
    if family == "ethylene_glycol":
        return "ethylene glycol" in candidate_text and any(
            x in candidate_text for x in ["bio", "biomass", "renewable", "recycled", "secondary"]
        )
    if family == "hdpe":
        if str(contract.get("target_scope") or "") == "product_composition" and any(x in terms_text for x in ["recycled", "recycling", "circular", "scrap", "secondary"]):
            return (
                "polyethylene" in candidate_text
                and any(x in candidate_text for x in ["high density", "hdpe"])
                and any(x in candidate_text for x in ["recycled", "secondary"])
                and not _is_waste_only_candidate(candidate)
            )
        if any(x in terms_text for x in ["recycled", "recycling", "circular", "scrap"]):
            return (
                "polyethylene" in candidate_text
                and any(x in candidate_text for x in ["high density", "hdpe"])
                and "recycled" in candidate_text
                and not _is_waste_only_candidate(candidate)
            )
        if any(x in terms_text for x in ["bio", "bio-based", "ethanol", "biomass", "renewable"]):
            return _bio_ethylene_or_polyethylene_accept(candidate_text)
        return "polyethylene" in candidate_text and any(x in candidate_text for x in ["high density", "hdpe"])
    if family == "ethylene":
        return _bio_ethylene_or_polyethylene_accept(candidate_text)
    if family == "pulp_paper":
        if any(x in candidate_text for x in ["open dump", "landfill", "incineration", "municipal waste", "waste paperboard, open dump"]):
            return False
        if any(x in terms_text for x in ["wood waste", "wood processing", "wood flour", "sawdust", "filler"]):
            return any(x in candidate_text for x in ["wood", "sawdust", "filler"]) and any(x in candidate_text for x in ["waste", "post-consumer", "residue", "recycled"])
        return any(x in candidate_text for x in ["deinked", "recycled paper", "recycled pulp", "paper to pulp", "waste paper to pulp"])
    if family == "aluminium":
        if any(x in terms_text for x in ["inert anode", "hall", "electrolysis technology"]):
            return False
        return any(x in candidate_text for x in ["aluminium", "aluminum"]) and any(x in candidate_text for x in ["scrap", "secondary", "recycling", "remelt"])
    if family in {"electricity", "fuel", "transport"}:
        return False
    return False


def _product_composition_candidate_matches_affected_material(
    candidate_text: str,
    baseline_records: list[dict[str, Any]],
) -> bool:
    baseline_families = {
        _material_family_from_text(_record_text(record))
        for record in baseline_records
    }
    baseline_families.discard("unknown")
    if not baseline_families:
        return True
    candidate_family = _material_family_from_text(candidate_text)
    if candidate_family == "unknown":
        return True
    return candidate_family in baseline_families


def _bio_ethylene_or_polyethylene_accept(candidate_text: str) -> bool:
    text = candidate_text.lower()
    if "from ethylene" in text or "ethylene hydration" in text:
        return False
    if "ethylene glycol" in text or "ethylene oxide" in text or "ethylenediamine" in text:
        return False
    if not any(x in text for x in ["ethylene", "polyethylene"]):
        return False
    return any(x in text for x in ["bio", "bio-based", "biobased", "biomass", "sugarcane", "ethanol, from fermentation", "from ethanol"])


def _replacement_mechanism(terms_text: str, contract: dict[str, Any]) -> str:
    text = " ".join([
        terms_text,
        str(contract.get("target_material") or "").lower(),
        str(contract.get("target_product") or "").lower(),
        str(contract.get("opportunity_family_id") or "").lower(),
    ])
    assumptions = contract.get("assumptions") if isinstance(contract.get("assumptions"), list) else []
    for item in assumptions:
        if not isinstance(item, dict):
            continue
        text += " " + " ".join(
            str(item.get(k) or "").lower()
            for k in ["source_basis", "source_claim", "uncertainty_note", "name"]
        )
    if any(x in text for x in ["bio-based", "bio based", "biobased", "sugarcane", "bio-ethylene", "bioethylene", "ethanol"]):
        return "bio_based"
    if any(x in text for x in ["recycled", "recycling", "secondary", "scrap", "pcr", "post-consumer", "post consumer"]):
        return "recycled"
    if any(x in text for x in ["chemical recycling", "pyrolysis", "depolymer", "solvolysis"]):
        return "chemical_recycling"
    return "unspecified"


def _candidate_mechanism_compatible(mechanism: str, candidate_text: str) -> bool:
    text = str(candidate_text or "").lower()
    is_recycled = any(x in text for x in [
        "recycled",
        "recycling",
        "secondary",
        "scrap",
        "post-consumer",
        "post consumer",
        "deinked",
        "waste paper to pulp",
        "waste to pulp",
    ])
    is_bio = any(x in text for x in ["bio", "bio-based", "biobased", "biomass", "sugarcane", "ethanol, from fermentation", "from ethanol"])
    if mechanism == "bio_based":
        return is_bio and not is_recycled
    if mechanism == "recycled":
        return not is_bio
    if mechanism == "chemical_recycling":
        return any(x in text for x in ["pyrolysis", "chemical recycling", "depolymer", "solvolysis", "recycled"])
    return True


def _pta_candidate_accept(candidate_text: str, candidate: dict[str, Any]) -> bool:
    text = candidate_text.lower()
    if _is_waste_only_candidate(candidate):
        return False
    if "polyethylene terephthalate" in text or "pet granulate" in text:
        return False
    return any(x in text for x in ["terephthalic acid", "purified terephthalic acid", " pta "])


def _is_waste_only_candidate(candidate: dict[str, Any]) -> bool:
    name = str(candidate.get("name") or "").lower()
    ref = str(candidate.get("reference_product") or "").lower()
    if ref.startswith("waste ") or "waste polyethylene" in ref:
        return True
    if name.startswith("treatment of waste") and not any(x in ref for x in ["deinked pulp", "recycled pulp"]):
        return True
    return False


def _fuel_switch_accept(
    terms_text: str,
    candidate_text: str,
    candidate: dict[str, Any],
    baseline_records: list[dict[str, Any]],
) -> bool:
    text = candidate_text.lower()
    terms = terms_text.lower()
    baseline = " ".join(_record_text(r) for r in baseline_records)
    ref = str(candidate.get("reference_product") or "").lower()
    name = str(candidate.get("name") or "").lower()
    if _is_transport_service_candidate(candidate):
        return False
    if not _fuel_switch_unit_compatible(candidate, terms=terms):
        return False
    if "other than natural gas" in ref or "other than natural gas" in name:
        if "natural gas" in terms and "biogas" not in terms and "biomethane" not in terms and "biomass" not in terms:
            return False
    if "hydrogen" in terms:
        return (
            "hydrogen" in ref
            and any(x in name for x in ["market for hydrogen", "hydrogen production", "electrolysis"])
            and not any(x in text for x in ["hydrochloric acid", "ethanol", "ethylene", "ammonia"])
        )
    if "natural gas" in terms and "biogas" not in terms and "biomethane" not in terms and "biomass" not in terms:
        return "natural gas" in ref and ("heat" in ref or "natural gas" in ref) and any(
            x in name for x in ["natural gas", "market for heat"]
        )
    if any(x in terms for x in ["biomethane", "biogas"]):
        return any(x in ref for x in ["biomethane", "biogas"]) and not any(
            x in ref for x in ["protein feed", "grass fibre"]
        )
    if any(x in terms for x in ["biodiesel", "b20", "renewable diesel", "biofuel", "fatty acid methyl ester", "fame"]):
        return any(x in text for x in ["biodiesel", "biofuel", "renewable diesel", "fatty acid methyl ester", "fame"])
    if any(x in terms for x in ["biomass", "wood chips"]):
        return any(x in text for x in ["wood chips", "biomass", "biogas", "biomethane", "heat production, hardwood"])
    if "coal" in baseline or "hard coal" in baseline:
        return any(x in text for x in ["natural gas", "wood chips", "biomass", "biogas", "biomethane"])
    return any(x in text for x in ["biomethane", "biogas", "wood chips", "biomass", "biofuel", "biodiesel"])


def _is_transport_service_candidate(candidate: dict[str, Any]) -> bool:
    text = " ".join(str(candidate.get(k) or "").lower() for k in ["name", "reference_product", "unit"])
    return (
        "ton kilometer" in text
        or "tonne kilometer" in text
        or "transport, freight" in text
        or "freight train" in text
        or "market for transport" in text
        or "tanker for liquefied" in text
    )


def _fuel_switch_unit_compatible(candidate: dict[str, Any], *, terms: str) -> bool:
    unit = str(candidate.get("unit") or "").lower().strip()
    if unit in {"ton kilometer", "tonne kilometer", "tkm"}:
        return False
    if unit in {"megajoule", "kilogram", "cubic meter", "litre", "liter", "kilowatt hour"}:
        return True
    text = " ".join(str(candidate.get(k) or "").lower() for k in ["name", "reference_product"])
    if "heat" in terms or "heat" in text:
        return unit in {"megajoule", "kilowatt hour"}
    return False


def _transport_switch_accept(
    terms_text: str,
    candidate_text: str,
    candidate: dict[str, Any],
    baseline_records: list[dict[str, Any]],
) -> bool:
    text = candidate_text.lower()
    terms = terms_text.lower()
    if any(x in terms for x in ["electric truck", "electric lorry", "battery electric"]):
        return "transport, freight, lorry" in text and any(x in text for x in ["electric", "battery"])
    if "rail" in terms or "train" in terms:
        return "freight train" in text or "transport, freight train" in text
    if "ship" in terms or "sea" in terms or "barge" in terms or "waterway" in terms:
        return any(x in text for x in ["freight, sea", "inland waterways", "barge"])
    return any(x in text for x in ["freight train", "transport, freight, sea", "freight, sea", "inland waterways", "barge"])


def _electricity_voltage(text: str) -> str:
    text = text.lower()
    if "medium voltage" in text:
        return "medium"
    if "high voltage" in text:
        return "high"
    if "low voltage" in text:
        return "low"
    return ""


def _replacement_family(terms_text: str, baseline_text: str) -> str:
    text = f"{terms_text} {baseline_text}"
    if any(x in terms_text for x in ["polyethylene terephthalate", "pet granulate", "pet resin", "recycled pet", " pet "]):
        return "pet"
    if any(x in terms_text for x in ["terephthalic acid", "terephthalate", " pta "]):
        return "pta"
    if "ethylene glycol" in terms_text:
        return "ethylene_glycol"
    if any(x in baseline_text for x in ["polyethylene terephthalate", "pet resin", " pet "]):
        return "pet"
    if any(x in baseline_text for x in ["terephthalic acid", "terephthalate", " pta "]):
        return "pta"
    if "ethylene glycol" in baseline_text:
        return "ethylene_glycol"
    if any(x in text for x in ["high density polyethylene", "polyethylene, high density", "hdpe"]):
        return "hdpe"
    if "ethylene" in text and "glycol" not in text:
        return "ethylene"
    if any(x in text for x in ["pulp", "paper", "deinked", "bctmp", "chemi-thermomechanical"]):
        return "pulp_paper"
    if any(x in text for x in ["aluminium", "aluminum", "bauxite", "alumina"]):
        return "aluminium"
    if "electricity" in text:
        return "electricity"
    if any(x in text for x in ["natural gas", "coal", "diesel", "fuel", "heat"]):
        return "fuel"
    if "transport" in text:
        return "transport"
    return "unknown"


def _material_family_from_text(text: str) -> str:
    text = str(text or "").lower()
    if any(x in text for x in ["polyethylene terephthalate", "pet resin", "pet granulate", " pet "]):
        return "pet"
    if any(x in text for x in ["terephthalic acid", "terephthalate", " pta "]):
        return "pta"
    if "ethylene glycol" in text:
        return "ethylene_glycol"
    if any(x in text for x in ["high density polyethylene", "polyethylene, high density", "hdpe"]):
        return "hdpe"
    if "ethylene" in text and "glycol" not in text:
        return "ethylene"
    if any(x in text for x in ["silicon", "silica"]):
        return "silicon"
    if any(x in text for x in ["pulp", "paper", "deinked", "bctmp", "chemi-thermomechanical"]):
        return "pulp_paper"
    if any(x in text for x in ["aluminium", "aluminum", "bauxite", "alumina"]):
        return "aluminium"
    return "unknown"


def _is_same_product_geography_candidate(candidate: dict[str, Any], baseline_records: list[dict[str, Any]]) -> bool:
    if not baseline_records:
        return False
    cand_name = str(candidate.get("name") or "").strip().lower()
    cand_ref = str(candidate.get("reference_product") or "").strip().lower()
    cand_loc = str(candidate.get("location") or "").strip().lower()
    for record in baseline_records:
        base_name = str(record.get("provider_name") or "").strip().lower()
        base_ref = str(record.get("reference_product") or "").strip().lower()
        base_loc = str(record.get("provider_location") or "").strip().lower()
        same_product = cand_ref and base_ref and cand_ref == base_ref
        same_activity = cand_name and base_name and cand_name == base_name
        mechanism = any(x in cand_name + " " + cand_ref for x in ["renewable", "wind", "photovoltaic", "hydro", "membrane", "recycled", "deinked", "scrap", "biomethane", "biogas"])
        if (same_product or same_activity) and cand_loc and base_loc and cand_loc != base_loc and not mechanism:
            return True
    return False


def _record_text(record: dict[str, Any]) -> str:
    return " ".join(
        str(record.get(k) or "").lower()
        for k in [
            "flow_name",
            "flow_class",
            "unit",
            "provider_name",
            "reference_product",
            "provider_location",
            "provider_unit",
        ]
    )
