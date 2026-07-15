"""LCI-first baseline engine.

The baseline package is the canonical baseline path for generic automated LCA
execution.  It treats YAML/source-alignment files as optional constraints, not
as the core input model.
"""

from .engine import BaselineEngine, BaselineRunConfig

__all__ = ["BaselineEngine", "BaselineRunConfig"]
