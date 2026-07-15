from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.input_processing.schema import LCAResult, StructuredLCI
from src.lca_backend.brightway_backend import BrightwayBackend


@dataclass
class LCAConfig:
    backend: str = "brightway2"
    brightway_project: str = "llm_lca_bw2_clean"
    brightway_foreground_db: str = "llm_lca_foreground"
    brightway_contribution_db: str = "llm_lca_foreground_contribution"
    database_name: str = "ecoinvent-3.9.1-cutoff"
    impact_method: Any = ("IPCC 2021", "climate change", "global warming potential (GWP100)")
    strict_provider_id_match: bool = True


class _ConfigNamespace:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class LCARunner:
    """
    Brightway2 LCA runner wrapper.

    The config exposes strict_provider_id_match=True by default so the LCA
    backend uses mapped_candidate_id as the canonical BW2 dataset code and fails
    loudly if mapping output and provider lookup diverge.
    """

    def __init__(self, config: LCAConfig):
        self.raw_config = config
        self.backend_name = config.backend

        self.config = _ConfigNamespace(
            lca=_ConfigNamespace(
                backend=config.backend,
                brightway_project=config.brightway_project,
                brightway_foreground_db=config.brightway_foreground_db,
                brightway_contribution_db=config.brightway_contribution_db,
                database_name=config.database_name,
                impact_method=config.impact_method,
                strict_provider_id_match=config.strict_provider_id_match,
            )
        )

    def _get_backend(self):
        if self.backend_name == "brightway2":
            return BrightwayBackend(self.config)
        raise ValueError(f"Unsupported LCA backend: {self.backend_name}")

    def run_baseline(self, structured_lci: StructuredLCI) -> LCAResult:
        backend = self._get_backend()
        return backend.run(structured_lci)

    def run_scenario(self, structured_lci: StructuredLCI) -> LCAResult:
        backend = self._get_backend()
        return backend.run(structured_lci)
