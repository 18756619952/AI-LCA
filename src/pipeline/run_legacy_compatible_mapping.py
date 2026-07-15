from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.mapping_legacy_core.adapters import (
    LegacyCompatibleClosure,
    LegacyCompatibleFrontend,
    LegacyCompatibleJudge,
    LegacyCompatibleRetrieval,
)
from src.mapping_legacy_core.orchestrator import (
    LegacyCompatibleMappingOrchestrator,
    load_structured_lci_from_bundle,
)

DEFAULT_PROJECT = "llm_lca_bw2_clean"
DEFAULT_DB = "ecoinvent-3.9.1-cutoff"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--database", default=DEFAULT_DB)
    parser.add_argument(
        "--target-location",
        default=None,
        help="Optional preferred ecoinvent geography/location, e.g. US, CN, JP, RER, RoW, GLO. If omitted, defaults to RoW then GLO.",
    )
    parser.add_argument(
        "--location-fallback",
        default="RoW,GLO",
        help="Comma-separated fallback locations used when --target-location is unavailable. Default: RoW,GLO.",
    )
    parser.add_argument("--disable-llm-frontend", action="store_true")
    args = parser.parse_args()

    structured = load_structured_lci_from_bundle(args.bundle)

    orchestrator = LegacyCompatibleMappingOrchestrator(
        frontend=LegacyCompatibleFrontend(use_llm_frontend=not args.disable_llm_frontend),
        retrieval=LegacyCompatibleRetrieval(
            project_name=args.project,
            database_name=args.database,
            target_location=args.target_location,
            location_fallback=args.location_fallback,
        ),
        judge=LegacyCompatibleJudge(),
        closure=LegacyCompatibleClosure(),
    )

    payload = orchestrator.map_structured_lci(structured)

    out = Path(args.output)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out)
    print("request_count:", payload["request_count"])
    payload.setdefault("metadata", {})["geography_policy"] = {
        "target_location": args.target_location,
        "location_fallback": args.location_fallback,
        "default_when_unspecified": "RoW_then_GLO",
    }
    # Re-write after adding run-level geography metadata.
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("mapping_backend:", payload["metadata"]["mapping_backend"])
    print("target_location:", args.target_location or "<unspecified: default RoW,GLO>")
    print("location_fallback:", args.location_fallback)


if __name__ == "__main__":
    main()